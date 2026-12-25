//! Memory calibration for the current process. Stream disjoint slices of
//! a shared, pre-faulted buffer. Exclude thread creation and warmup.
use crate::config::EngineConfig;
use std::{
    fs,
    hint::black_box,
    io,
    path::{Component, Path},
    sync::{mpsc, Barrier},
    thread,
    time::Instant,
};
const MIB: u64 = 1 << 20;
#[derive(Debug)]
pub struct Sample {
    pub workers: usize,
    pub read_gb_s: f64,
    /// Mean wall time per synchronized barrier, including scheduling.
    pub barrier_ns: f64,
    /// Mean time from last arrival to last return in a separate timed run.
    pub wake_ns: f64,
}
#[derive(Debug)]
pub struct CalibrationReport {
    pub online_cpus: usize,
    pub available_cpus: usize,
    pub ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub cgroup_max: Option<u64>,
    pub cgroup_free: Option<u64>,
    pub cgroup_swap_max: Option<u64>,
    pub stream_bytes: u64,
    pub samples: Vec<Sample>,
    pub config: EngineConfig,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid hardware counters")
}
fn meminfo(text: &str, key: &str) -> io::Result<u64> {
    text.lines()
        .find_map(|s| s.strip_prefix(key))
        .and_then(|s| {
            s.split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        })
        .ok_or_else(invalid)
}
fn online(text: &str) -> io::Result<usize> {
    text.trim()
        .split(',')
        .try_fold(0usize, |count, item| {
            let (lo, hi) = item.split_once('-').unwrap_or((item, item));
            let n = hi.parse::<usize>().ok()?.checked_sub(lo.parse().ok()?)?;
            count.checked_add(n)?.checked_add(1)
        })
        .filter(|&n| n > 0)
        .ok_or_else(invalid)
}
#[derive(Default)]
struct Limits {
    memory: Option<u64>,
    free: Option<u64>,
    swap: Option<u64>,
}
fn limit(path: &Path, name: &str) -> io::Result<Option<u64>> {
    if !path.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "missing cgroup directory",
        ));
    }
    match fs::read_to_string(path.join(name)) {
        Ok(v) if v.trim() == "max" => Ok(None),
        Ok(v) => Ok(Some(v.trim().parse().map_err(|_| invalid())?)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}
fn tighten(value: &mut Option<u64>, n: u64) {
    *value = Some(n.min(value.unwrap_or(u64::MAX)))
}
fn cgroup(
    root: &Path,
    relative: &str,
    limit: impl Fn(&Path, &str) -> io::Result<Option<u64>>,
) -> io::Result<Limits> {
    let mut result = Limits::default();
    let mut dir = root.to_owned();
    for part in Path::new(relative).components() {
        match part {
            Component::Normal(p) => dir.push(p),
            Component::RootDir => {}
            _ => return Err(invalid()),
        }
    }
    loop {
        if let Some(n) = limit(&dir, "memory.max")? {
            tighten(&mut result.memory, n);
            let used = limit(&dir, "memory.current")?.ok_or_else(invalid)?;
            tighten(&mut result.free, n.saturating_sub(used));
        }
        if let Some(n) = limit(&dir, "memory.swap.max")? {
            tighten(&mut result.swap, n)
        }
        if dir == root || !dir.pop() {
            break;
        }
    }
    Ok(result)
}
fn stream(slice: &[u64]) {
    black_box(
        black_box(slice)
            .iter()
            .fold(0u64, |sum, &word| sum.wrapping_add(word)),
    );
}
fn measure(data: &[u64], workers: usize) -> io::Result<Sample> {
    const ROUNDS: usize = 1024;
    let barrier = Barrier::new(workers);
    thread::scope(|scope| {
        // Gate startup so partially spawned teams never block on a barrier.
        let mut gates = Vec::new();
        let mut handles = Vec::new();
        let barrier = &barrier;
        for i in 0..workers {
            let slice = &data[data.len() * i / workers..data.len() * (i + 1) / workers];
            let (tx, rx) = mpsc::channel::<()>();
            gates.push(tx);
            handles.push(thread::Builder::new().spawn_scoped(scope, move || {
                rx.recv().ok()?;
                let mut timestamps = Vec::with_capacity(ROUNDS);
                stream(slice);
                barrier.wait();
                let start = Instant::now();
                for _ in 0..ROUNDS {
                    barrier.wait();
                }
                let latency = start.elapsed().as_secs_f64() * 1e9 / ROUNDS as f64;
                barrier.wait();
                let start = Instant::now();
                let mut passes = 0u64;
                loop {
                    stream(slice);
                    passes += 1;
                    if start.elapsed().as_millis() >= 160 {
                        break;
                    }
                }
                let end = Instant::now();
                barrier.wait();
                for _ in 0..ROUNDS {
                    let arrival = Instant::now();
                    barrier.wait();
                    timestamps.push((arrival, Instant::now()));
                }
                Some((
                    passes * size_of_val(slice) as u64,
                    start,
                    end,
                    latency,
                    timestamps,
                ))
            })?);
        }
        for tx in gates {
            tx.send(()).map_err(|_| invalid())?;
        }
        let mut bytes = 0;
        let mut first = None;
        let mut last = None;
        let mut timings = Vec::with_capacity(workers);
        let mut total = 0.;
        for h in handles {
            let (count, start, end, ns, timestamps) =
                h.join().map_err(|_| invalid())?.ok_or_else(invalid)?;
            bytes += count;
            first = Some(first.unwrap_or(start).min(start));
            last = Some(last.unwrap_or(end).max(end));
            timings.push(timestamps);
            total += ns;
        }
        let secs = last
            .ok_or_else(invalid)?
            .duration_since(first.ok_or_else(invalid)?)
            .as_secs_f64();
        let wake_ns = (0..ROUNDS)
            .map(|i| {
                let arrival = timings.iter().map(|t| t[i].0).max().unwrap();
                let returned = timings.iter().map(|t| t[i].1).max().unwrap();
                returned.duration_since(arrival).as_secs_f64() * 1e9
            })
            .sum::<f64>()
            / ROUNDS as f64;
        Ok(Sample {
            workers,
            wake_ns,
            read_gb_s: bytes as f64 / secs / 1e9,
            barrier_ns: total / workers as f64,
        })
    })
}
pub fn calibrate() -> io::Result<CalibrationReport> {
    if !cfg!(target_os = "linux") {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Linux counters unavailable. On Apple Silicon use calibrate_apple with the system memory and CPU counts.",
        ));
    }
    let online_cpus = online(&fs::read_to_string("/sys/devices/system/cpu/online")?)?;
    let available_cpus = thread::available_parallelism()?.get().min(online_cpus);
    let mem = fs::read_to_string("/proc/meminfo")?;
    let ram_bytes = meminfo(&mem, "MemTotal:")?;
    let available_ram_bytes = meminfo(&mem, "MemAvailable:")?;
    let groups = fs::read_to_string("/proc/self/cgroup")?;
    let limits = match groups.lines().find_map(|s| s.strip_prefix("0::")) {
        Some(path) => cgroup(Path::new("/sys/fs/cgroup"), path, limit)?,
        None => return Err(io::Error::other("requires Linux cgroup v2")),
    };
    probe(
        online_cpus,
        available_cpus,
        ram_bytes,
        available_ram_bytes,
        limits,
        &[1, 2, 4, 6, 7, 8, 10, 12],
    )
}

/// Include the performance cluster and the full team even on asymmetric CPUs.
/// Team sizes are requests, placement remains under the OS scheduler.
pub fn calibrate_apple(
    total: usize,
    performance: usize,
    ram: u64,
    available: u64,
) -> io::Result<CalibrationReport> {
    if !(1..=128).contains(&total) || !(1..=total).contains(&performance) || available > ram {
        return Err(invalid());
    }
    let mut teams = vec![
        1,
        2,
        4,
        6,
        performance,
        performance.div_ceil(2),
        performance + (total - performance) / 2,
        total,
    ];
    teams.sort_unstable();
    teams.dedup();
    probe(total, total, ram, available, Limits::default(), &teams)
}

fn probe(
    online_cpus: usize,
    available_cpus: usize,
    ram_bytes: u64,
    available_ram_bytes: u64,
    limits: Limits,
    teams: &[usize],
) -> io::Result<CalibrationReport> {
    let free = available_ram_bytes.min(limits.free.unwrap_or(u64::MAX));
    let stream_bytes = (256 * MIB).min(free / 8) / 8 * 8;
    if stream_bytes < 64 * MIB {
        return Err(io::Error::other("insufficient memory for bandwidth probe"));
    }
    let mut data = Vec::new();
    let words = (stream_bytes / 8) as usize;
    data.try_reserve_exact(words).map_err(io::Error::other)?;
    data.extend((0..words).map(|i| i as u64 + 1));
    let mut samples = vec![];
    for &n in teams {
        if n <= available_cpus {
            samples.push(measure(&data, n)?);
        }
    }
    let best = samples
        .iter()
        .max_by(|a, b| a.read_gb_s.total_cmp(&b.read_gb_s))
        .ok_or_else(invalid)?;
    let ceiling = free.min(ram_bytes).min(limits.memory.unwrap_or(u64::MAX));
    let config = EngineConfig {
        workers: best.workers.try_into().map_err(|_| invalid())?,
        memory_bytes: (ceiling / 4 * 3).try_into().map_err(|_| invalid())?,
    };
    Ok(CalibrationReport {
        online_cpus,
        available_cpus,
        ram_bytes,
        available_ram_bytes,
        cgroup_max: limits.memory,
        cgroup_free: limits.free,
        cgroup_swap_max: limits.swap,
        stream_bytes,
        samples,
        config,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn topology() {
        assert_eq!(online("0-3,6,8-10").unwrap(), 8);
        assert!(online("4-1").is_err());
        assert!(meminfo("MemTotal: 18446744073709551615 kB", "MemTotal:").is_err());
        assert!(cgroup(Path::new("."), "../bad", limit).is_err());
    }
    #[test]
    fn nested_zero_swap() {
        let limits = cgroup(Path::new("root"), "/service/job", |dir, name| {
            let is_root = dir == Path::new("root");
            let parent = dir.ends_with("service");
            Ok(match (is_root, parent, name) {
                (true, _, "memory.max") => Some(200),
                (true, _, "memory.current") => Some(10),
                (false, true, "memory.max") => Some(100),
                (false, true, "memory.current") => Some(95),
                (false, true, "memory.swap.max") => Some(0),
                (false, false, "memory.max") => Some(20),
                (false, false, "memory.current") => Some(1),
                _ => None,
            })
        })
        .unwrap();
        assert_eq!(
            (limits.memory, limits.free, limits.swap),
            (Some(20), Some(5), Some(0))
        );
    }
    #[test]
    fn root_cgroup_namespace() {
        let limits = cgroup(Path::new("root"), "/", |dir, name| {
            assert_eq!(dir, Path::new("root"));
            Ok(match name {
                "memory.max" => Some(4096),
                "memory.current" => Some(1024),
                "memory.swap.max" => Some(0),
                _ => None,
            })
        })
        .unwrap();
        assert_eq!(
            (limits.memory, limits.free, limits.swap),
            (Some(4096), Some(3072), Some(0))
        );
        assert!(limit(Path::new("/nonexistent-oxe-cgroup-path"), "memory.max").is_err());
    }
    #[test]
    fn live_team() {
        let sample = measure(&vec![1; 1 << 16], 2).unwrap();
        assert!(sample.read_gb_s.is_finite() && sample.read_gb_s > 0. && sample.barrier_ns > 0.);
    }
}

/// Observations only. Integer MB/s keeps serialization and fingerprints stable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AppleMeasurements {
    pub performance_cpus: usize,
    pub logical_cpus: usize,
    pub sme2: bool,
    pub cpu_read_mb_s: u64,
    /// Read plus write traffic, decimal MB/s.
    pub metal_copy_mb_s: u64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PackForecast {
    pub expected_reuse: u64,
    pub saved_ms_per_run: f64,
    pub pack_ms: f64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Accelerator {
    #[default]
    Cpu,
    Metal,
    Adreno,
    Hexagon,
    HexagonV73,
    HexagonV81,
}

/// Schema 1 recorded only the worker count. The CPU probe does not assume
/// accelerator availability or an optimal software prefetch distance.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PlanProfile {
    #[serde(default = "legacy_schema")]
    pub schema: u8,
    #[serde(alias = "workers")]
    pub core_team: usize,
    #[serde(default)]
    pub ycol_3pd: bool,
    #[serde(default)]
    pub prfm_distance_bytes: u32,
    #[serde(default)]
    pub gpu_cpu_split_pct: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apple: Option<AppleMeasurements>,
    #[serde(default)]
    pub accelerator: Accelerator,
    pub roof_gbps: Option<f64>,
    pub available_ram_bytes: Option<u64>,
    pub forecast: Option<PackForecast>,
}
fn legacy_schema() -> u8 {
    1
}
impl PlanProfile {
    pub fn measured(report: &CalibrationReport) -> Self {
        Self {
            schema: 3,
            apple: None,
            accelerator: Accelerator::Cpu,
            roof_gbps: report
                .samples
                .iter()
                .map(|s| s.read_gb_s)
                .filter(|n| n.is_finite() && *n > 0.)
                .max_by(f64::total_cmp),
            available_ram_bytes: Some(
                report
                    .available_ram_bytes
                    .min(report.cgroup_free.unwrap_or(u64::MAX)),
            ),
            // The bandwidth probe alone cannot predict pack amortization.
            forecast: Some(PackForecast::default()),
            core_team: report.config.workers.get(),
            ycol_3pd: false,
            prfm_distance_bytes: 0,
            gpu_cpu_split_pct: 0,
        }
    }
    pub fn split_rows(&self, rows: u64) -> u64 {
        ((u128::from(rows) * u128::from(self.gpu_cpu_split_pct.min(50)) / 100) as u64) / 128 * 128
    }
    pub fn fingerprint(&self) -> String {
        blake3::hash(self.to_string().as_bytes())
            .to_hex()
            .to_string()
    }
}
impl std::fmt::Display for PlanProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&serde_json::to_string(self).map_err(|_| std::fmt::Error)?)
    }
}
impl std::str::FromStr for PlanProfile {
    type Err = io::Error;
    fn from_str(s: &str) -> io::Result<Self> {
        let mut p: Self = serde_json::from_str(s)?;
        if p.forecast.is_none() || p.gpu_cpu_split_pct > 0 {
            let fields: serde_json::Value = serde_json::from_str(s)?;
            // Older plans stored costs at the root and only described the
            // Adreno split. An explicit accelerator always takes precedence.
            if p.gpu_cpu_split_pct > 0 && fields.get("accelerator").is_none() {
                p.accelerator = Accelerator::Adreno;
            }
            if p.forecast.is_none()
                && fields.get("expected_reuse").is_some_and(|v| !v.is_null())
                && fields.get("saved_ms_per_run").is_some_and(|v| !v.is_null())
                && fields.get("pack_ms").is_some_and(|v| !v.is_null())
            {
                p.forecast = Some(serde_json::from_value(fields)?);
            }
        }
        let distance = p.prfm_distance_bytes;
        let valid_schema = match (p.schema, p.apple) {
            (1 | 2, None) => true,
            (3, Some(a)) => {
                (1..=128).contains(&a.logical_cpus)
                    && (1..=a.logical_cpus).contains(&a.performance_cpus)
                    && p.core_team <= a.logical_cpus
                    && a.cpu_read_mb_s > 0
                    && a.metal_copy_mb_s > 0
            }
            (3, None) => p.accelerator != Accelerator::Metal,
            _ => false,
        };
        if !valid_schema
            || p.roof_gbps.is_some_and(|n| n <= 0. || !n.is_finite())
            || p.forecast
                .is_some_and(|f| f.saved_ms_per_run < 0. || f.pack_ms < 0.)
            || !(1..=1024).contains(&p.core_team)
            || p.gpu_cpu_split_pct > 50
            || distance > 65536
            || !(distance.is_power_of_two() || distance.is_multiple_of(64))
        {
            return Err(io::Error::new(io::ErrorKind::InvalidData,
                "invalid plan: schema must be 1..=3 (valid Apple measurements required for Metal schema 3), positive roof and nonnegative pack costs, core_team 1..=1024, gpu_cpu_split_pct 0..=50, prfm_distance_bytes 0..=65536 (power of two or multiple of 64)"));
        }
        Ok(p)
    }
}
/// Bounded, optional FITQ Adreno split. Shared with the calibration round-trip test.
pub fn plan_columns(reader: std::io::Result<impl std::io::Read>, n: usize) -> usize {
    use std::io::Read;
    let read = || -> io::Result<usize> {
        let file = match reader {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            v => v?,
        };
        let mut json = String::new();
        file.take(65537).read_to_string(&mut json)?;
        if json.len() > 65536 {
            return Err(io::Error::other("oversized plan"));
        }
        let plan: PlanProfile = json.parse()?;
        if plan.schema >= 3 && plan.accelerator != Accelerator::Adreno {
            return Ok(0);
        }
        Ok(plan.split_rows(n as u64) as usize)
    };
    read().unwrap_or_else(|e| {
        eprintln!("warning: ignoring plan.json ({e}), using GPU-only head");
        0
    })
}
#[test]
fn plan_schema() {
    let mut p: PlanProfile = r#"{"workers":7}"#.parse().unwrap();
    assert_eq!((p.schema, p.core_team, p.gpu_cpu_split_pct), (1, 7, 0));
    p.schema = 2;
    p.gpu_cpu_split_pct = 50;
    p.ycol_3pd = true;
    p.prfm_distance_bytes = 256;
    assert_eq!(p.split_rows(511), 128);
    for (schema, accelerator, expected) in [
        (2, Accelerator::Cpu, 128),
        (3, Accelerator::Cpu, 0),
        (3, Accelerator::Hexagon, 0),
        (3, Accelerator::Adreno, 128),
    ] {
        let plan = PlanProfile {
            schema,
            accelerator,
            ..p
        }
        .to_string();
        assert_eq!(plan_columns(Ok(plan.as_bytes()), 511), expected);
    }
    assert_eq!(p.to_string().parse::<PlanProfile>().unwrap(), p);
    for (team, distance, valid) in [
        (0, 0, false),
        (1025, 0, false),
        (1024, 65536, true),
        (1, 192, true),
        (1, 32, true),
        (1, 96, false),
        (1, 131072, false),
    ] {
        let candidate = PlanProfile {
            core_team: team,
            prfm_distance_bytes: distance,
            ..p
        };
        assert_eq!(candidate.to_string().parse::<PlanProfile>().is_ok(), valid);
    }
    p.gpu_cpu_split_pct = 51;
    assert!(p.to_string().parse::<PlanProfile>().is_err());
    p.schema = 4;
    p.gpu_cpu_split_pct = 0;
    assert!(p.to_string().parse::<PlanProfile>().is_err());
    let partial_legacy: PlanProfile = r#"{"schema":2,"core_team":8,"expected_reuse":null}"#
        .parse()
        .unwrap();
    assert_eq!(partial_legacy.core_team, 8);
    assert!(partial_legacy.forecast.is_none());
}

#[test]
fn apple_plan_roundtrip() {
    let mut p: PlanProfile = r#"{"schema":2,"core_team":8}"#.parse().unwrap();
    assert!(!p.to_string().contains("apple"));
    p.apple = Some(AppleMeasurements {
        performance_cpus: 8,
        logical_cpus: 12,
        sme2: true,
        cpu_read_mb_s: 120000,
        metal_copy_mb_s: 200000,
    });
    assert!(p.to_string().parse::<PlanProfile>().is_err());
    p.schema = 3;
    assert_eq!(p.to_string().parse::<PlanProfile>().unwrap(), p);
    p.apple.as_mut().unwrap().metal_copy_mb_s = 0;
    assert!(p.to_string().parse::<PlanProfile>().is_err());
    assert!(calibrate_apple(8, 9, 0, 0).is_err());
}
