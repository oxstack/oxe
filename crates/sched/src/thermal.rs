//! Best-effort pacing between prefill chunks and decode steps. Preserve the prompt grid.
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        OnceLock,
    },
    time::{Duration, Instant},
};

struct Sensor {
    path: PathBuf,
    target: Option<u32>,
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
    let target = std::env::var("OXE_THERMAL_PI_TARGET_C")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|v| (55..=78).contains(v))
        .map(|v| v * 1000);
    Some(Sensor {
        path,
        trigger,
        target,
    })
}

/// Per-segment feedback state. Legacy prefill pacing latches the hot threshold.
#[derive(Default)]
pub struct PrefillPacer {
    hot: bool,
    last: Option<Instant>,
    integral: f64,
    step: u8,
    pause_ns: u64,
}

static PACING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub fn pacing_workers() -> usize {
    PACING.load(Relaxed)
}
struct Waiting;
impl Drop for Waiting {
    fn drop(&mut self) {
        PACING.fetch_sub(1, Relaxed);
    }
}
static PAUSES: AtomicU64 = AtomicU64::new(0);
static PAUSE_NS: AtomicU64 = AtomicU64::new(0);
static TEAM_STEPS: AtomicU64 = AtomicU64::new(0);

/// Actual time spent waiting, including scheduler oversleep and partial waits.
pub fn thermal_pause_ns() -> u64 {
    PAUSE_NS.load(Relaxed)
}

/// PI transitions in either direction, excluding unchanged samples.
pub fn thermal_team_step_count() -> u64 {
    TEAM_STEPS.load(Relaxed)
}

pub fn thermal_pauses() -> u64 {
    PAUSES.load(Relaxed)
}
static SENSOR: OnceLock<Option<Sensor>> = OnceLock::new();

pub fn pi_enabled() -> bool {
    SENSOR
        .get_or_init(discover)
        .as_ref()
        .is_some_and(|s| s.target.is_some())
}

#[test]
fn thermal_team_hysteresis_before_delay() {
    let mut p = PrefillPacer::default();
    for (error, step, delay) in [
        (-4., 0, false),
        (1., 1, false),
        (2., 2, false),
        (1., 2, true),
        (-1., 2, true),
        (-2., 1, false),
        (-2.5, 1, false),
        (-3., 0, false),
    ] {
        assert_eq!(p.step_team(error), delay);
        assert_eq!(p.step, step);
    }
}

impl PrefillPacer {
    /// Drain only this pacer's waiting time. Concurrent decode waits belong
    /// in the process totals but never in another request's prompt timing.
    pub fn take_pause_ns(&mut self) -> u64 {
        std::mem::take(&mut self.pause_ns)
    }

    fn record_wait(&mut self, start: Instant) {
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.pause_ns = self.pause_ns.saturating_add(ns);
        PAUSE_NS.fetch_add(ns, Relaxed);
    }

    /// Optional decode feedback. Legacy hysteresis applies only to prefill.
    pub fn before_decode(&mut self, cancelled: impl Fn() -> bool) {
        if cancelled() {
            return;
        }
        let Some(sensor) = SENSOR.get_or_init(discover) else {
            return;
        };
        if let Some(target) = sensor.target {
            self.feedback(sensor, target, false, cancelled);
        }
    }

    // Integrate degree-seconds. Limit windup during long chunks and never
    // build up negative credit while cold. Output is idle time per active second.
    fn control(&mut self, error: f64, dt: f64) -> f64 {
        self.integral = (self.integral + error * dt.min(2.)).clamp(0., 40.);
        (0.10 * error + 0.025 * self.integral).clamp(0., 1.)
    }

    // Shed one pair per sample. Restore a pair only after cooling another
    // two degrees. A hot first sample must still traverse the middle team.
    fn step_team(&mut self, error: f64) -> bool {
        self.step = match (self.step, error) {
            (0, e) if e >= -1. => 1,
            (1, e) if e >= 0. => 2,
            (2, e) if e <= -2. => 1,
            (1, e) if e <= -3. => 0,
            (step, _) => return step == 2,
        };
        TEAM_STEPS.fetch_add(1, Relaxed);
        self.integral = 0.;
        false
    }

    fn feedback(
        &mut self,
        sensor: &Sensor,
        target: u32,
        teams: bool,
        cancelled: impl Fn() -> bool,
    ) {
        let now = Instant::now();
        let dt = self
            .last
            .map_or(0., |last| now.duration_since(last).as_secs_f64());
        if self.last.is_some() && dt < 0.05 {
            return;
        }
        let temp = std::fs::read_to_string(&sensor.path)
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|v| (1..=125000).contains(v));
        self.last = Some(now);
        let Some(temp) = temp else {
            self.integral = 0.;
            self.step = 0;
            return;
        };
        let error = (temp as f64 - target as f64) / 1000.;
        if teams && !self.step_team(error) {
            return;
        }
        let ratio = self.control(error, dt);
        let mut remaining = Duration::from_secs_f64(ratio * dt.min(2.));
        let mut waiting = None;
        while !remaining.is_zero() && !cancelled() {
            waiting.get_or_insert_with(|| {
                PAUSES.fetch_add(1, Relaxed);
                PACING.fetch_add(1, Relaxed);
                (Waiting, Instant::now())
            });
            let slice = remaining.min(Duration::from_millis(50));
            std::thread::sleep(slice);
            remaining -= slice;
        }
        if let Some((_guard, start)) = waiting {
            self.record_wait(start);
        }
        self.last = Some(Instant::now());
    }

    /// Return the number of pairs to park for this prompt chunk.
    pub fn team_step(&mut self, teams: bool, cancelled: impl Fn() -> bool) -> u8 {
        if cancelled() {
            return 0;
        }
        if let Some((sensor, target)) = SENSOR
            .get_or_init(discover)
            .as_ref()
            .filter(|_| teams)
            .and_then(|s| Some((s, s.target?)))
        {
            self.feedback(sensor, target, true, cancelled);
            return self.step;
        }
        self.before_chunk(cancelled);
        0
    }

    /// Poll only between chunks and stop on cancellation or sensor loss.
    pub fn before_chunk(&mut self, cancelled: impl Fn() -> bool) {
        if cancelled() {
            return;
        }
        let Some(sensor) = SENSOR.get_or_init(discover) else {
            return;
        };
        if let Some(target) = sensor.target {
            return self.feedback(sensor, target, false, cancelled);
        }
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
                PACING.fetch_add(1, Relaxed);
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
            if !matches!(read(), Some(t) if (limit..=125_000).contains(&t)) {
                break;
            }
            let start = Instant::now();
            let resume = wait();
            self.record_wait(start);
            if i == 0 {
                let n = PAUSES.fetch_add(1, Relaxed);
                if n.is_multiple_of(128) {
                    eprintln!("thermal pacing paused prefill at threshold {limit} m°C");
                }
            }
            if !resume {
                break;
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
    fn partial_wait_is_charged_once_to_its_own_pacer() {
        let mut first = PrefillPacer::default();
        let mut second = PrefillPacer::default();
        first.pace(
            78000,
            || Some(78000),
            || {
                std::thread::sleep(Duration::from_millis(1));
                false
            },
        );
        let ns = first.take_pause_ns();
        assert!(ns >= 1_000_000 && thermal_pause_ns() >= ns);
        assert_eq!(first.take_pause_ns(), 0);
        assert_eq!(second.take_pause_ns(), 0);
        assert!(!first.hot);
    }
    #[test]
    fn cancelled_team_step_preserves_controller() {
        let mut p = PrefillPacer {
            step: 2,
            integral: 4.,
            ..Default::default()
        };
        assert_eq!(p.team_step(true, || true), 0);
        assert_eq!((p.step, p.integral, p.last), (2, 4., None));
    }
    #[test]
    fn pi_saturates_and_recovers() {
        let mut p = PrefillPacer::default();
        assert_eq!(p.control(-10., 10.), 0.);
        assert_eq!(p.control(2., 1.), 0.25);
        assert_eq!(p.control(0., 1.), 0.05);
        assert_eq!(p.control(50., 10.), 1.);
        assert_eq!(p.control(-20., 2.), 0.);
        assert_eq!(p.control(0., 1.), 0.);
    }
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
