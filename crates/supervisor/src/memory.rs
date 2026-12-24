//! Linux host and inherited no-swap cgroup sampling. Never opens models or credentials.
use crate::lifecycle::MemorySample;
use std::{
    fs, io,
    path::{Component, Path, PathBuf},
};

#[derive(Clone)]
pub struct MemorySource {
    proc_root: PathBuf,
    cgroup_root: PathBuf,
}
impl Default for MemorySource {
    fn default() -> Self {
        Self {
            proc_root: "/proc".into(),
            cgroup_root: "/sys/fs/cgroup".into(),
        }
    }
}
impl MemorySource {
    #[cfg(test)]
    pub(crate) fn test_roots(proc_root: PathBuf, cgroup_root: PathBuf) -> Self {
        Self {
            proc_root,
            cgroup_root,
        }
    }
    pub fn sample(&self) -> io::Result<MemorySample> {
        self.sample_process("self")
    }
    pub fn sample_child(&self, pid: u32) -> io::Result<MemorySample> {
        self.sample_process(&pid.to_string())
    }
    pub(crate) fn child_in_scope(&self, pid: u32, unit: &str) -> io::Result<bool> {
        let membership = fs::read_to_string(self.proc_root.join(pid.to_string()).join("cgroup"))?;
        Ok(membership
            .lines()
            .any(|line| line.starts_with("0::/") && line.ends_with(&format!("/{unit}"))))
    }
    fn sample_process(&self, process: &str) -> io::Result<MemorySample> {
        let membership = fs::read_to_string(self.proc_root.join(process).join("cgroup"))?;
        let relative = membership
            .lines()
            .find_map(|line| line.strip_prefix("0::"))
            .ok_or_else(invalid)?;
        let relative = relative.strip_prefix('/').ok_or_else(invalid)?;
        if PathBuf::from(relative)
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err(invalid());
        }
        let group = self.cgroup_root.join(relative);
        let meminfo = fs::read_to_string(self.proc_root.join("meminfo"))?;
        let pressure = fs::read_to_string(self.proc_root.join("pressure/memory"))?;
        let full = pressure
            .lines()
            .find(|l| l.starts_with("full "))
            .and_then(|line| {
                line.split_whitespace()
                    .find_map(|field| field.strip_prefix("avg10="))
            })
            .ok_or_else(invalid)?;
        let psi_full_avg10: f64 = full.parse().map_err(|_| invalid())?;
        if !psi_full_avg10.is_finite() || !(0.0..=100.0).contains(&psi_full_avg10) {
            return Err(invalid());
        }
        let events = fs::read_to_string(group.join("memory.events"))?;
        let oom_events = number(&events, "oom")?
            .checked_add(number(&events, "oom_kill")?)
            .and_then(|v| v.checked_add(number(&events, "oom_group_kill").ok()?))
            .ok_or_else(invalid)?;
        Ok(MemorySample {
            available_bytes: kib(&meminfo, "MemAvailable:")?,
            swap_free_bytes: kib(&meminfo, "SwapFree:")?,
            psi_full_avg10,
            swap_current_bytes: scalar(&fs::read_to_string(group.join("memory.swap.current"))?)?,
            swap_limit_zero: fs::read_to_string(group.join("memory.swap.max"))?.trim() == "0",
            oom_events,
            host_oom_kills: number(
                &fs::read_to_string(self.proc_root.join("vmstat"))?,
                "oom_kill",
            )?,
            pids_max_events: number(&fs::read_to_string(group.join("pids.events"))?, "max")?,
        })
    }
}
/// Best-effort resident set size (bytes) of `pid` from `/proc/<pid>/status` (`VmRSS:`).
pub fn process_rss_bytes(pid: u32) -> Option<u64> {
    let text = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    parse_vm_rss_bytes(&text)
}

pub(crate) fn parse_vm_rss_bytes(status_text: &str) -> Option<u64> {
    kib(status_text, "VmRSS:").ok()
}

fn invalid() -> io::Error {
    io::Error::other("local memory metadata is missing or invalid; use a no-swap cgroup")
}
fn scalar(text: &str) -> io::Result<u64> {
    let text = text.trim();
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid());
    }
    text.parse().map_err(|_| invalid())
}
fn number(text: &str, key: &str) -> io::Result<u64> {
    let mut rows = text.lines().filter_map(|line| {
        let mut fields = line.split_whitespace();
        (fields.next()? == key).then_some(fields)
    });
    let mut row = rows.next().ok_or_else(invalid)?;
    let value = scalar(row.next().ok_or_else(invalid)?)?;
    if row.next().is_some() || rows.next().is_some() {
        return Err(invalid());
    }
    Ok(value)
}
fn kib(text: &str, key: &str) -> io::Result<u64> {
    let mut rows = text.lines().filter_map(|line| {
        let mut fields = line.split_whitespace();
        (fields.next()? == key).then_some(fields)
    });
    let mut row = rows.next().ok_or_else(invalid)?;
    let value = scalar(row.next().ok_or_else(invalid)?)?;
    if row.next() != Some("kB") || row.next().is_some() || rows.next().is_some() {
        return Err(invalid());
    }
    value.checked_mul(1024).ok_or_else(invalid)
}

/// Conservative job admission. Respect every finite cgroup ancestor,
/// including the cgroup mount root in namespaced containers and any parent
/// service slice when the child has no explicit limit.
pub fn image_headroom() -> io::Result<u64> {
    image_headroom_in(Path::new("/proc"), Path::new("/sys/fs/cgroup"))
}

fn apply_cgroup_memory_limit(
    group: &Path,
    allow_missing_max: bool,
    free: &mut u64,
) -> io::Result<()> {
    let limit = match fs::read_to_string(group.join("memory.max")) {
        Ok(limit) => limit,
        Err(e) if allow_missing_max && e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if limit.trim() != "max" {
        let used = scalar(&fs::read_to_string(group.join("memory.current"))?)?;
        *free = (*free).min(
            scalar(&limit)?
                .saturating_sub(used)
                .saturating_sub(256 << 20),
        );
    }
    Ok(())
}

fn image_headroom_in(proc_root: &Path, cgroup_root: &Path) -> io::Result<u64> {
    let mem = fs::read_to_string(proc_root.join("meminfo"))?;
    let mut free = kib(&mem, "MemAvailable:")?.saturating_sub(1 << 30);
    let physical = kib(&mem, "MemTotal:")?;
    free = free.min(if physical < 24 << 30 {
        12 << 30
    } else {
        26 << 30
    });
    let groups = fs::read_to_string(proc_root.join("self/cgroup"))?;
    let Some(relative) = groups.lines().find_map(|s| s.strip_prefix("0::/")) else {
        // A v1 hierarchy has no unified memory.max. Retain the host reserve.
        if groups.lines().any(|line| {
            line.split_once(':').is_some_and(|(id, rest)| {
                id.parse::<u32>().is_ok_and(|n| n > 0) && rest.contains(":/")
            })
        }) {
            return Ok(free);
        }
        return Err(invalid());
    };
    let mut group = cgroup_root.to_path_buf();
    // On bare-metal hosts the mount root has no memory.max; inside a cgroup
    // namespace (`0::/`) it holds the container's limit and must be enforced.
    apply_cgroup_memory_limit(&group, true, &mut free)?;
    for part in PathBuf::from(relative).components() {
        let Component::Normal(p) = part else {
            return Err(invalid());
        };
        group.push(p);
        apply_cgroup_memory_limit(&group, false, &mut free)?;
    }
    Ok(free)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::TestEnv;
    #[test]
    fn image_headroom_falls_back_on_legacy_hierarchy() {
        let env = TestEnv::new();
        env.write("work/proc/self/cgroup", "5:memory:/test\n");
        env.write(
            "work/proc/meminfo",
            "MemTotal: 16000000 kB\nMemAvailable: 8388608 kB\n",
        );
        assert_eq!(
            image_headroom_in(&env.work().join("proc"), &env.work().join("cgroup")).unwrap(),
            7 << 30
        );
    }
    #[test]
    fn image_headroom_respects_cgroup_mount_root_limit() {
        let env = TestEnv::new();
        env.write("work/proc/self/cgroup", "0::/\n");
        env.write(
            "work/proc/meminfo",
            "MemTotal: 32000000 kB\nMemAvailable: 28000000 kB\n",
        );
        env.write("work/cgroup/memory.max", &format!("{}\n", 4u64 << 30));
        env.write("work/cgroup/memory.current", &format!("{}\n", 1u64 << 30));
        let headroom =
            image_headroom_in(&env.work().join("proc"), &env.work().join("cgroup")).unwrap();
        assert_eq!(headroom, (3u64 << 30) - (256u64 << 20));
    }
    #[test]
    fn kernel_samples_are_complete_and_fail_closed_on_malformed_or_missing_data() {
        let env = TestEnv::new();
        env.write("work/proc/self/cgroup", "0::/engine\n");
        env.write(
            "work/proc/meminfo",
            "MemAvailable: 8000000 kB\nSwapFree: 100 kB\n",
        );
        env.write(
            "work/proc/pressure/memory",
            "some avg10=1.0\nfull avg10=21.0\n",
        );
        env.write("work/proc/vmstat", "oom_kill 7\n");
        env.write(
            "work/cgroup/engine/memory.events",
            "oom 1\noom_kill 2\noom_group_kill 3\n",
        );
        env.write("work/cgroup/engine/memory.swap.current", "0\n");
        env.write("work/cgroup/engine/memory.swap.max", "0\n");
        env.write("work/cgroup/engine/pids.events", "max 4\n");
        let source = MemorySource {
            proc_root: env.work().join("proc"),
            cgroup_root: env.work().join("cgroup"),
        };
        let sample = source.sample().unwrap();
        assert_eq!(sample.available_bytes, 8000000 * 1024);
        assert_eq!(sample.oom_events, 6);
        assert!(sample.swap_limit_zero);
        assert_eq!(sample.host_oom_kills, 7);
        assert_eq!(sample.pids_max_events, 4);
        env.write("work/proc/pressure/memory", "full avg10=NaN\n");
        assert!(source.sample().is_err());
        env.write("work/proc/pressure/memory", "full avg10=0\n");
        env.write("work/proc/self/cgroup", "0::/../outside\n");
        assert!(source.sample().is_err());
        env.write("work/proc/self/cgroup", "0::/missing\n");
        assert!(source.sample().is_err());
    }

    #[test]
    fn parses_proc_status_vm_rss_bytes() {
        let status = "Name:\toxe-server\nVmPeak:\t25000000 kB\nVmRSS:\t22548578 kB\nThreads:\t12\n";
        assert_eq!(parse_vm_rss_bytes(status), Some(22_548_578 * 1024));
        assert_eq!(parse_vm_rss_bytes("Name:\tempty\n"), None);
    }
}
