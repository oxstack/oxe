//! Startup is the only point at which we size the arena. No procfs or
//! cgroup reads on the token path, and no credit for swap or future reclaim.
use super::MAX_SPEC_PREFETCH_VERIFY;

impl super::Qwen4Experts {
    /// Before blk.40 attachment, leave space for the second drafter, prompt
    /// scratch, the minimum demand arena and the OS. The exact target layout
    /// and remaining expert quota are checked again after graph construction.
    pub fn admit_cascade(weights: &gguf::qwen4::Weights, context: usize) -> bool {
        let Ok(memory) = Memory::read() else {
            return false;
        };
        let arena = weights
            .mtp_tensors
            .iter()
            .try_fold(0u64, |total, (_, tensor)| {
                total.checked_add(tensor.bytes().checked_add(63)? & !63)
            });
        arena.is_some_and(|bytes| bytes > 0 && cascade_fits(memory.headroom(), bytes, context))
    }

    /// Recheck at restore time. A paged checkpoint can exceed the entire
    /// machine's RAM, so reserving the maximum at startup is impractical.
    pub fn admit_restore(parts: &[usize]) -> Result<(), String> {
        check_restore(Memory::read()?.headroom(), parts)
    }

    /// Additional bytes that must remain available after arena admission.
    /// The graph zeroes the GDN prefix at creation, so RSS and memory.current
    /// already include it. The untouched KV tail can fault in later.
    pub fn graph_reserve(ctx: &crate::graph::GraphCtx, has_mtp: bool) -> u64 {
        let recurrent = ctx.recurrent_bytes() as u64;
        let kv = (ctx.state_bytes() as u64).saturating_sub(recurrent);
        // The compact indexer is part of graph state. Only the hot cache and
        // DMA buffers are separate. Budget their full capacity conservatively.
        let pager = ctx.kv_pager_budget().map_or(0, |b| {
            b.hot_cache_bytes.saturating_add(b.dma_and_meta_bytes) as u64
        });
        let verify = if has_mtp { 224u64 << 20 } else { 160u64 << 20 };
        eprintln!("qwen4-r4: recurrent={recurrent} kv={kv} pager={pager} verify={verify}");
        verify.saturating_add(kv).saturating_add(pager)
    }
}

fn cascade_fits(headroom: u64, arena: u64, context: usize) -> bool {
    // Includes DFlash2, the packed head + source rows, graph workspace,
    // at least 32 expert slots/layer and OS reserve. Allow 64 KiB/token
    // for the target and blk.40 KV including indexers, without swap credit.
    let reserve = (10u64 << 30).saturating_add((context as u64).saturating_mul(64 << 10));
    headroom.saturating_sub(reserve) >= arena
}

#[test]
fn cascade_respects_context_and_headroom() {
    let head = 600 << 20;
    assert!(cascade_fits(12 << 30, head, 16384));
    assert!(!cascade_fits(12 << 30, head, 65536));
    assert!(!cascade_fits(10 << 30, head, 1));
    assert!(!cascade_fits(32 << 30, head, usize::MAX));
}

pub(super) struct Memory {
    pub total: u64,
    pub available: u64,
    pub resident: u64,
    pub cgroup_free: u64,
}

impl Memory {
    #[cfg(target_os = "linux")]
    pub fn read() -> Result<Self, String> {
        fn bytes(data: &str, key: &str) -> Result<u64, String> {
            data.lines()
                .find_map(|s| s.strip_prefix(key))
                .and_then(|s| {
                    s.split_whitespace()
                        .next()?
                        .parse::<u64>()
                        .ok()?
                        .checked_mul(1024)
                })
                .ok_or_else(|| format!("missing memory counter {key}"))
        }
        let info = std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
        let status = std::fs::read_to_string("/proc/self/status").map_err(|e| e.to_string())?;
        Ok(Self {
            total: bytes(&info, "MemTotal:")?,
            available: bytes(&info, "MemAvailable:")?,
            resident: bytes(&status, "VmRSS:")?,
            cgroup_free: cgroup_free().ok_or("cannot read cgroup v2 memory headroom")?,
        })
    }

    #[cfg(target_os = "macos")]
    pub fn read() -> Result<Self, String> {
        Ok(Self {
            total: sched::physical_memory().unwrap_or(0),
            available: sched::available_memory().unwrap_or(0),
            resident: sched::process_rss_bytes(std::process::id()).unwrap_or(0),
            cgroup_free: u64::MAX,
        })
    }

    pub fn headroom(&self) -> u64 {
        self.total
            .saturating_sub(self.resident)
            .min(self.available)
            .min(self.cgroup_free)
    }

    pub fn experts(&self, reserve: u64, slot_sum: u64) -> Result<u64, String> {
        // The arena is huge-page rounded. Never round a short budget up
        // to the historical 2 GiB minimum.
        let free = self.headroom().saturating_sub(reserve) & !((2 << 20) - 1);
        if slot_sum == 0 || free / slot_sum < 32 {
            return Err(format!("qwen4: insufficient RAM for 32 demand slots per layer ({free} B after reserves, {slot_sum} B per slot across layers)"));
        }
        Ok(free)
    }
}

// Predicted reads share the demand arena. Protect the first 48 slots
// (main plus a complete 16-slot demand window) before lending any space.
pub(super) fn staging(slots: usize) -> usize {
    slots.saturating_sub(48).min(MAX_SPEC_PREFETCH_VERIFY)
}

#[cfg(target_os = "linux")]
fn cgroup_free() -> Option<u64> {
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let Some(group) = groups.lines().find_map(|l| l.strip_prefix("0::/")) else {
        return Some(u64::MAX);
    };
    let root = std::path::Path::new("/sys/fs/cgroup");
    if !root.join("cgroup.controllers").exists() {
        return Some(u64::MAX);
    }
    hierarchy_free(root, group)
}

#[cfg(target_os = "linux")]
fn hierarchy_free(root: &std::path::Path, group: &str) -> Option<u64> {
    let dir = root.join(group);
    if !dir.starts_with(root) || group.split('/').any(|s| s == "..") {
        return None;
    }
    let mut free = u64::MAX;
    for parent in dir.ancestors().take_while(|p| p.starts_with(root)) {
        // A child may lack a delegated memory controller while a parent
        // enforces a finite limit.
        let max = match std::fs::read_to_string(parent.join("memory.max")) {
            Ok(value) => value,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && parent.is_dir() => continue,
            Err(_) => return None,
        };
        if max.trim() != "max" {
            let used = std::fs::read_to_string(parent.join("memory.current")).ok()?;
            free = free.min(
                max.trim()
                    .parse::<u64>()
                    .ok()?
                    .saturating_sub(used.trim().parse().ok()?),
            );
        }
    }
    Some(free)
}

// Keep room for pager activity, allocator overhead and lookup rebuilds.
fn check_restore(headroom: u64, parts: &[usize]) -> Result<(), String> {
    let needed = parts
        .iter()
        .try_fold(160u64 << 20, |sum, &n| sum.checked_add(n as u64))
        .ok_or("checkpoint scratch size overflow")?;
    if needed > headroom {
        return Err(format!(
            "checkpoint restore needs {needed} bytes including reserve, {headroom} available"
        ));
    }
    Ok(())
}

#[test]
fn restore_accounts_for_simultaneous_buffers() {
    let free = (160 << 20) + 1024;
    assert!(check_restore(free, &[768, 256]).is_ok());
    assert!(check_restore(free, &[768, 256, 1]).is_err());
    assert!(check_restore(u64::MAX, &[usize::MAX, usize::MAX]).is_err());
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    #[test]
    fn tighter_ancestor_wins_without_swap_credit() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let group = "parent/child";
        let leaf = root.join(group);
        std::fs::create_dir_all(&leaf).unwrap();
        let parent = leaf.parent().unwrap();
        std::fs::write(parent.join("memory.max"), "1024").unwrap();
        std::fs::write(parent.join("memory.current"), "1000").unwrap();
        std::fs::write(leaf.join("memory.swap.max"), "0").unwrap();
        assert_eq!(hierarchy_free(root, group), Some(24));
        std::fs::write(leaf.join("memory.max"), "max").unwrap();
        assert_eq!(hierarchy_free(root, group), Some(24));
        std::fs::write(leaf.join("memory.max"), "500").unwrap();
        assert_eq!(hierarchy_free(root, group), None);
        std::fs::write(leaf.join("memory.current"), "501").unwrap();
        assert_eq!(hierarchy_free(root, group), Some(0));
    }
    #[test]
    fn sixteen_gib_q3_arena_tracks_live_headroom() {
        // X Elite, 16 GiB cgroup, 4608-token MTP graph. The old 86-slot
        // benchmark ceiling must not enter production admission.
        let slot = 10_548_674_560 / 256;
        let reserve = 3_240_749_568;
        let mut m = Memory {
            total: 32 << 30,
            available: 23_725_469_696,
            resident: 3_152_461_824,
            cgroup_free: 13_887_758_336,
        };
        assert!(m.experts(reserve, slot).unwrap() >= 256 * slot);
        // A physical 16 GiB host can have less free than the service limit.
        // Check the unweighted quota before the per-layer redistribution.
        m.total = 16 << 30;
        for (mib, quota) in [(7546, 192), (8608, 219), (9158, 233), (9510, 242)] {
            m.available = reserve + (mib << 20);
            let bytes = m.experts(reserve, slot).unwrap();
            assert_eq!(bytes / slot, quota);
            assert!(bytes + reserve <= m.available);
        }
    }

    #[test]
    fn pressure_sheds_staging_first() {
        let gib = 1 << 30;
        let mut m = Memory {
            total: 16 * gib,
            resident: 5 * gib,
            available: 10 * gib,
            cgroup_free: 12 * gib,
        };
        let slot = 64 << 20;
        let reserve = 3 * gib;
        assert_eq!(m.headroom(), 10 * gib);
        for n in [54, 51, 48, 47, 32] {
            m.cgroup_free = reserve + n * slot;
            let slots = (m.experts(reserve, slot).unwrap() / slot) as usize;
            assert_eq!(slots, n as usize);
            assert_eq!(slots - staging(slots), slots.min(48));
        }
        m.cgroup_free -= 1;
        assert!(m.experts(reserve, slot).is_err());
        m.cgroup_free = u64::MAX;
        m.resident = 15 * gib;
        assert!(m.experts(reserve, slot).is_err());
        assert!(m.experts(u64::MAX, slot).is_err());
    }
}
