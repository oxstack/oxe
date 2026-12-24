//! Best-effort pacing between prefill calls. Never change the prompt grid.
use std::{path::PathBuf, sync::OnceLock, time::Duration};

struct Sensor {
    path: PathBuf,
    trigger: u32,
}

#[cfg(not(target_os = "linux"))]
fn discover() -> Option<Sensor> {
    None
}

#[cfg(target_os = "linux")]
fn discover() -> Option<Sensor> {
    let apple = crate::is_apple_silicon();
    let setting = std::env::var("OXE_THERMAL_PACE").unwrap_or_default();
    let trigger = match setting.trim().to_ascii_lowercase().as_str() {
        "off" => return None,
        "on" => 70_000,
        _ if apple => 78_000,
        _ => return None,
    };
    let path = std::fs::read_dir("/sys/class/thermal")
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            std::fs::read_to_string(p.join("type")).is_ok_and(|v| v.trim() == "macsmc_soc_die")
        })?
        .join("temp");
    Some(Sensor { path, trigger })
}

/// A fresh governor per prefill segment. After the first hot boundary,
/// leave headroom for the next chunk until this segment finishes.
#[derive(Default)]
pub struct PrefillPacer {
    hot: bool,
}

static PACING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub fn pacing_workers() -> usize {
    PACING.load(std::sync::atomic::Ordering::Relaxed)
}
struct Waiting;
impl Drop for Waiting {
    fn drop(&mut self) {
        PACING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}
static PAUSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn thermal_pauses() -> u64 {
    PAUSES.load(std::sync::atomic::Ordering::Relaxed)
}
impl PrefillPacer {
    /// Poll only between chunks and stop on cancellation or sensor loss.
    pub fn before_chunk(&mut self, cancelled: impl Fn() -> bool) {
        if cancelled() {
            return;
        }
        static SENSOR: OnceLock<Option<Sensor>> = OnceLock::new();
        let Some(sensor) = SENSOR.get_or_init(discover) else {
            return;
        };
        self.pace(
            sensor.trigger,
            || {
                std::fs::read_to_string(&sensor.path)
                    .ok()?
                    .trim()
                    .parse()
                    .ok()
            },
            || {
                if cancelled() {
                    return false;
                }
                PACING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let _waiting = Waiting;
                for _ in 0..5 {
                    std::thread::sleep(Duration::from_millis(10));
                    if cancelled() {
                        return false;
                    }
                }
                true
            },
        );
    }

    fn pace(
        &mut self,
        trigger: u32,
        mut read: impl FnMut() -> Option<u32>,
        mut wait: impl FnMut() -> bool,
    ) {
        // Hysteresis avoids re-submitting as soon as the temperature dips.
        // Bound stalls even if a sensor freezes or another process keeps the die hot.
        let mut limit = if self.hot { 70_000 } else { trigger };
        for i in 0..100 {
            if !matches!(read(), Some(t) if (limit..=125_000).contains(&t)) || !wait() {
                break;
            }
            if i == 0 {
                let n = PAUSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n.is_multiple_of(128) {
                    eprintln!("thermal pacing paused prefill at threshold {limit} m°C");
                }
            }
            self.hot = true;
            limit = 65_000;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reserve_headroom_only_after_activation() {
        let mut pacer = PrefillPacer::default();
        for (temp, expected) in [(72000, 0), (78000, 1), (72000, 1), (69999, 0)] {
            let mut temps = [temp, 64000].into_iter();
            let mut waits = 0;
            pacer.pace(
                78000,
                || temps.next(),
                || {
                    waits += 1;
                    true
                },
            );
            assert_eq!(waits, expected);
        }
    }
    #[test]
    fn boundaries() {
        for (temps, expected) in [
            (vec![77999], 0),
            (vec![78000, 77000, 65000, 64999], 3),
            (vec![80000], 1),
            (vec![999999], 0),
            (vec![90000; 120], 100),
        ] {
            let mut values = temps.into_iter();
            let mut waits = 0;
            PrefillPacer::default().pace(
                78000,
                || values.next(),
                || {
                    waits += 1;
                    true
                },
            );
            assert_eq!(waits, expected);
        }
        assert!(thermal_pauses() >= 3);
        let mut reads = 0;
        PrefillPacer::default().pace(
            70000,
            || {
                reads += 1;
                Some(70000)
            },
            || false,
        );
        assert_eq!(reads, 1);
    }
}
