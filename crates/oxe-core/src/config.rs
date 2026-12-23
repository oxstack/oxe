//! The calibration file uses a flat TOML subset with decimal integers.
use std::{
    fmt,
    num::{NonZeroU64, NonZeroUsize},
    str::FromStr,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    pub workers: NonZeroUsize,
    pub memory_bytes: NonZeroU64,
}
impl fmt::Display for EngineConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "# Number of CPU workers for memory-intensive operations."
        )?;
        writeln!(f, "workers = {}", self.workers)?;
        writeln!(
            f,
            "\n# Total physical memory budget in bytes, including temporary copies."
        )?;
        writeln!(
            f,
            "# Reserve room for the operating system. Never rely on swap."
        )?;
        writeln!(f, "memory_bytes = {}", self.memory_bytes)
    }
}
impl FromStr for EngineConfig {
    type Err = &'static str;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let mut workers = None;
        let mut memory = None;
        for line in text.lines() {
            let line = line.split('#').next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            let (k, v) = line.split_once('=').ok_or("expected a setting")?;
            let v = v.trim();
            if v.is_empty() || v.starts_with('0') || !v.bytes().all(|x| x.is_ascii_digit()) {
                return Err("expected a positive decimal integer");
            }
            match k.trim() {
                "workers" if workers.is_none() => {
                    workers = Some(v.parse().map_err(|_| "invalid worker count")?)
                }
                "memory_bytes" if memory.is_none() => {
                    memory = Some(v.parse().map_err(|_| "invalid memory limit")?)
                }
                _ => return Err("unknown or duplicate setting"),
            }
        }
        Ok(Self {
            workers: workers.ok_or("missing workers")?,
            memory_bytes: memory.ok_or("missing memory budget")?,
        })
    }
}
#[test]
fn schema() {
    let c: EngineConfig = "workers=6\nmemory_bytes=123".parse().unwrap();
    assert_eq!(c.to_string().parse(), Ok(c));
    for bad in [
        "",
        "workers=0\nmemory_bytes=5",
        "workers=1\nworkers=2\nmemory_bytes=3",
        "unknown=4",
        "workers=1\nmemory_bytes=-1",
    ] {
        assert!(bad.parse::<EngineConfig>().is_err());
    }
}
