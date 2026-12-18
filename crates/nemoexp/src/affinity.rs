//! Set affinity only on Nano's dedicated threads. The process and callers
//! keep their masks, so sibling pools can select disjoint clusters.
use crate::Result;
use rustix::thread::{sched_getaffinity, sched_setaffinity, CpuSet};

#[derive(Clone, Copy)]
pub(crate) struct Mask(CpuSet);
impl Mask {
    pub fn io() -> Result<Option<Self>> {
        match std::env::var("OXE_NEMO_IO_CPUS") {
            Ok(v) => Self::parse(&v)
                .map(Some)
                .map_err(|e| format!("OXE_NEMO_IO_CPUS: {e}")),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(e) => Err(format!("OXE_NEMO_IO_CPUS: {e}")),
        }
    }
    // An explicit --oxe-cpus list already defines the worker order. Otherwise
    // reserve the I/O CPUs without narrowing the server thread's own mask.
    pub fn compute_cpus(self, limit: usize) -> Result<Vec<usize>> {
        let allowed = sched_getaffinity(None).map_err(|e| e.to_string())?;
        let cpus: Vec<_> = (0..CpuSet::MAX_CPU)
            .filter(|&i| allowed.is_set(i) && !self.0.is_set(i))
            .take(limit)
            .collect();
        if cpus.is_empty() {
            return Err("OXE_NEMO_IO_CPUS leaves no available compute CPUs".into());
        }
        Ok(cpus)
    }
    pub fn parse(s: &str) -> Result<Self> {
        let mut set = CpuSet::new();
        let id = |v: &str| {
            v.parse::<usize>()
                .ok()
                .filter(|i| *i < CpuSet::MAX_CPU)
                .ok_or("invalid CPU number")
        };
        for part in s.split(',') {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            let (a, b) = (id(a)?, id(b)?);
            if a > b {
                return Err("descending CPU range".into());
            }
            for i in a..=b {
                set.set(i);
            }
        }
        Ok(Self(set))
    }
    #[cfg(test)]
    pub fn count(self) -> usize {
        self.0.count() as usize
    }
    pub fn pin(self) -> Result<()> {
        sched_setaffinity(None, &self.0).map_err(|e| format!("CPU affinity {:?}: {e}", self.0))?;
        if sched_getaffinity(None).map_err(|e| e.to_string())? != self.0 {
            return Err(format!("unavailable CPUs in {:?}", self.0));
        }
        Ok(())
    }
    pub fn bind(self, pool: &rayon::ThreadPool) -> Result<()> {
        pool.broadcast(|_| self.pin()).into_iter().collect()
    }
}

#[test]
fn dedicated_workers() {
    for bad in ["", "0,", "1--2", "3-2", "0-999999999"] {
        assert!(Mask::parse(bad).is_err());
    }
    assert_eq!(Mask::parse("0,2-4,4").unwrap().count(), 4);
    let before = sched_getaffinity(None).unwrap();
    let cpu = (0..CpuSet::MAX_CPU).find(|&i| before.is_set(i)).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let mask = Mask::parse(&cpu.to_string()).unwrap();
    mask.bind(&pool).unwrap();
    assert!(pool
        .broadcast(|_| sched_getaffinity(None).unwrap())
        .iter()
        .all(|m| *m == mask.0));
    assert_eq!(before, sched_getaffinity(None).unwrap());
}

#[test]
fn compute_placement() {
    use crate::spin::{par_for, Pool};
    let before = sched_getaffinity(None).unwrap();
    let Some(io) = (0..CpuSet::MAX_CPU).find(|&i| before.is_set(i)) else {
        return;
    };
    let mask = Mask::parse(&io.to_string()).unwrap();
    if before.count() == 1 {
        assert!(mask.compute_cpus(8).is_err());
        return;
    }
    let cpus = mask.compute_cpus(8).unwrap();
    assert!(!cpus.contains(&io));
    let n = cpus.len();
    let (rayon, cpus) = crate::engine::pool(&cpus).unwrap();
    let initial = rayon.broadcast(|_| sched_getaffinity(None).unwrap());
    let pool = Pool::new(rayon, &cpus, 1000).unwrap();
    let barrier = std::sync::Barrier::new(n);
    let mut masks = vec![CpuSet::new(); n];
    pool.install(|| {
        par_for(&mut masks, 1, 1, |_, dst| {
            barrier.wait();
            dst[0] = sched_getaffinity(None).unwrap();
        });
    });
    for masks in [initial, masks] {
        for &cpu in &cpus {
            assert!(masks.iter().any(|m| m.count() == 1 && m.is_set(cpu)));
        }
    }
    assert_eq!(before, sched_getaffinity(None).unwrap());
}
