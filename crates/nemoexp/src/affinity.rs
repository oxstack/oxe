//! Set affinity only on Nano's dedicated threads. The process and callers
//! keep their masks, so sibling pools can select disjoint clusters.
use crate::Result;
use rustix::thread::{sched_getaffinity, sched_setaffinity, CpuSet};

#[derive(Clone, Copy)]
pub(crate) struct Mask(CpuSet);
impl Mask {
    pub fn decode_cores() -> Result<Option<Vec<usize>>> {
        Ok(Self::configured("OXE_NEMO_DECODE_CORES")?
            .map(|mask| (0..CpuSet::MAX_CPU).filter(|&i| mask.0.is_set(i)).collect()))
    }
    pub fn io() -> Result<Option<Self>> {
        if let Some(mask) = Self::configured("OXE_NEMO_IO_CPUS")? {
            return Ok(Some(mask));
        }
        let allowed = sched::online_allowed_cpus();
        if sched::is_snapdragon() && matches!(allowed.len(), 8 | 10 | 12) && allowed.contains(&0) {
            return Self::parse("0").map(Some);
        }
        Ok(None)
    }
    pub fn prefill_io() -> Result<Option<Self>> {
        Self::configured("OXE_NEMO_PREFILL_IO_CPUS")
    }
    fn configured(key: &str) -> Result<Option<Self>> {
        match std::env::var(key) {
            Ok(v) => Self::parse(&v).map(Some).map_err(|e| format!("{key}: {e}")),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(e) => Err(format!("{key}: {e}")),
        }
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
