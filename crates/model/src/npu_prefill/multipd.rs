#[cfg(test)]
use super::Placement;
#[cfg(any(feature = "npu-device", test))]
use super::HOT_TIER_PD_CAP;

#[cfg(any(feature = "npu-device", test))]
pub(super) const HOST_RESERVE: usize = 4 << 30;
#[cfg(any(feature = "npu-device", test))]
const CMA_RESERVE: usize = 64 << 20;

#[cfg(test)]
pub(super) fn dma_budget(meminfo: &str) -> Option<usize> {
    dma_budget_with_system_heap(meminfo, false)
}

#[cfg(test)]
pub(super) fn dma_budget_with_system_heap(
    meminfo: &str,
    has_system_dma_heap: bool,
) -> Option<usize> {
    dma_budget_with_reserve(meminfo, has_system_dma_heap, HOST_RESERVE)
}

#[cfg(any(feature = "npu-device", test))]
pub(super) fn dma_budget_with_reserve(
    meminfo: &str,
    has_system_dma_heap: bool,
    host_reserve: usize,
) -> Option<usize> {
    let bytes = |key: &str| {
        let value = meminfo.lines().find_map(|line| line.strip_prefix(key))?;
        let mut fields = value.split_whitespace();
        let kib = fields.next()?.parse::<usize>().ok()?;
        (fields.next()? == "kB").then_some(kib.saturating_mul(1024))
    };
    let host = bytes("MemAvailable:")?.saturating_sub(host_reserve);
    // oxn_host allocates rpcmem buffers from RPCMEM_HEAP_ID_SYSTEM (/dev/dma_heap/system)
    // backed by scatter-gather IOMMU system RAM rather than contiguous CMA. On kernels with
    // a system DMA heap, CmaFree frequently drops near zero whenever Linux places movable
    // model file page cache in the CMA zone, which must not falsely block NPU prefill.
    if has_system_dma_heap {
        return Some(host);
    }
    match bytes("CmaTotal:") {
        // Some kernels allocate rpcmem from a system DMA heap without a global CMA pool.
        None | Some(0) => Some(host),
        // On CMA-backed kernels without /dev/dma_heap/system, movable page cache inside CMA is
        // reclaimed on demand by dma_alloc_coherent; cap by CmaTotal (minus reserve) and let
        // rpcmem_alloc fall back cleanly to fewer PDs if pinned CMA is exhausted.
        Some(total) => Some(host.min(total.saturating_sub(CMA_RESERVE))),
    }
}

#[cfg(any(feature = "npu-device", test))]
fn headroom(host: usize, max: &str, current: &str) -> Option<usize> {
    if max.trim() == "max" {
        return Some(host);
    }
    Some(
        host.min(
            max.trim()
                .parse::<usize>()
                .ok()?
                .saturating_sub(current.trim().parse().ok()?),
        ),
    )
}

#[cfg(feature = "npu-device")]
pub(super) fn available() -> Option<usize> {
    available_after_weights((0, 0))
}

// MemAvailable includes clean file cache. A cgroup's memory.current already
// includes faulted pages, so only missing pages need space below memory.max.
#[cfg(any(feature = "npu-device", test))]
fn margins(backing: crate::weights::Backing, bytes: usize, resident: usize) -> (usize, usize) {
    match backing {
        crate::weights::Backing::Anon => (0, 0),
        crate::weights::Backing::File => (bytes, bytes.saturating_sub(resident)),
    }
}

#[cfg(feature = "npu-device")]
pub(super) fn weight_margins(ws: &super::WeightStore) -> (usize, usize) {
    use crate::weights::Backing;
    if ws.info.backing.starts_with("anon") || ws.info.backing.ends_with("+mlock") {
        return margins(Backing::Anon, ws.arena.len(), 0);
    }
    // Read-only cache mapping. Fail closed if smaps isn't available.
    let base = ws.arena.base() as usize;
    let resident = std::fs::File::open("/proc/self/smaps")
        .ok()
        .and_then(|file| mapping_rss(std::io::BufReader::new(file), base, ws.arena.len()))
        .unwrap_or(0);
    margins(Backing::File, ws.arena.len(), resident)
}

#[cfg(any(feature = "npu-device", test))]
fn mapping_rss(reader: impl std::io::BufRead, base: usize, bytes: usize) -> Option<usize> {
    let prefix = format!("{base:x}-");
    let mut lines = reader.lines().map_while(Result::ok);
    let header = lines.find(|line| line.starts_with(&prefix))?;
    let end =
        usize::from_str_radix(header.strip_prefix(&prefix)?.split_whitespace().next()?, 16).ok()?;
    if end.checked_sub(base)? < bytes {
        return None;
    }
    for line in lines {
        if let Some(value) = line.strip_prefix("Rss:") {
            return value
                .split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()?
                .checked_mul(1024);
        }
        if line.split_whitespace().next()?.contains('-') {
            return None;
        }
    }
    None
}

#[cfg(test)]
#[test]
fn read_only_mapping_rss_is_scoped() {
    let data = b"1000-3000 r--p
Rss: 4 kB
3000-4000 r--p
Rss: 0 kB
";
    assert_eq!(mapping_rss(&data[..], 0x1000, 8192), Some(4096));
    assert_eq!(mapping_rss(&data[..], 0x1000, 8193), None);
    assert_eq!(mapping_rss(&data[..], 0x3000, 4096), Some(0));
}

#[cfg(test)]
#[test]
fn resident_weights_count_once() {
    use crate::weights::Backing;
    let g = 1usize << 30;
    for limit in [18, 21, 26] {
        for (backing, resident) in [
            (Backing::Anon, 9),
            (Backing::File, 0),
            (Backing::File, 4),
            (Backing::File, 9),
        ] {
            let (host, missing) = margins(backing, 9 * g, resident * g);
            // Host cache and cgroup charges are independent limits.
            let group = headroom(
                usize::MAX,
                &(limit * g).to_string(),
                &(resident * g).to_string(),
            )
            .unwrap();
            let free = (32 * g - host).min(group.checked_sub(missing).unwrap());
            assert_eq!(surplus(free, g), Some((limit - 13) * g));
        }
    }
}

#[cfg(feature = "npu-device")]
pub(super) fn available_after_weights((host, missing): (usize, usize)) -> Option<usize> {
    use std::{fs::read_to_string, path::Path};
    let mut free = super::read_mem_available_bytes()?.checked_sub(host)?;
    let groups = read_to_string("/proc/self/cgroup").ok()?;
    if let Some(path) = groups.lines().find_map(|l| l.strip_prefix("0::/")) {
        let root = Path::new("/sys/fs/cgroup");
        if path.starts_with('/') || path.split('/').any(|part| part == "..") {
            return None;
        }
        let leaf = root.join(path);
        for dir in leaf.ancestors().take_while(|d| d.starts_with(root)) {
            let max = match read_to_string(dir.join("memory.max")) {
                Ok(v) => v,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return None,
            };
            if max.trim() != "max" {
                free = free.min(
                    headroom(
                        usize::MAX,
                        &max,
                        &read_to_string(dir.join("memory.current")).ok()?,
                    )?
                    .checked_sub(missing)?,
                );
            }
        }
    }
    Some(free)
}

#[cfg(any(feature = "npu-device", test))]
pub(super) const DECODE_PRESSURE_RESERVE: usize = 2 << 30;
#[cfg(any(feature = "npu-device", test))]
pub(super) const W4A8_DECODE_PRESSURE_RESERVE: usize = 1 << 30;

#[cfg(any(feature = "npu-device", test))]
pub(super) fn surplus(free: usize, working: usize) -> Option<usize> {
    free.checked_sub(working)?.checked_sub(3 << 30)
}

/// Hysteresis floor for post-prefill decode eviction (`1 GiB` below admission's
/// `3 GiB` reserve) so a freshly admitted multi-PD backend is not immediately
/// evicted by routine KV/checkpoint allocation on 32 GiB hosts while preserving a
/// hard `2 GiB` safety reserve under `MemorySwapMax=0`.
#[cfg(any(feature = "npu-device", test))]
pub(super) fn surplus_decode(free: usize, working: usize) -> Option<usize> {
    free.checked_sub(working)?
        .checked_sub(DECODE_PRESSURE_RESERVE)
}

/// Hysteresis floor for Snapdragon W4A8 post-prefill decode eviction (`1 GiB`
/// below W4A8's `2 GiB` admission reserve, applied after subtracting the full
/// file-backed weight footprint and KV working set) so routine checkpoint/scratch
/// jitter does not falsely evict a 4-PD W4A8 backend while still preserving
/// `~10 GiB` live host `MemAvailable` and `>= 1 GiB + kv` cgroup headroom.
#[cfg(any(feature = "npu-device", test))]
pub(super) fn surplus_decode_w4a8(free: usize, working: usize) -> Option<usize> {
    free.checked_sub(working)?
        .checked_sub(W4A8_DECODE_PRESSURE_RESERVE)
}

/// Only spend the smaller Snapdragon W4A8 admission reserve when the hot
/// tier can avoid the host bank. With cold experts, keep another half
/// of the 1 GiB admission-to-eviction margin for large prompt scratch.
#[cfg(any(feature = "npu-device", test))]
pub(super) fn w4a8_mirror_budget(free: usize, kv: usize, target: usize) -> usize {
    let spare = surplus_decode(free, kv).unwrap_or_default();
    if spare < target {
        spare.saturating_sub((DECODE_PRESSURE_RESERVE - W4A8_DECODE_PRESSURE_RESERVE) / 2)
    } else {
        spare
    }
}

// Admission must leave space for the scratch, checkpoints and KV pages
// touched by the first turn. Reapplying the admission floor after those
// allocations can evict a healthy mirror before the very next edit.
#[cfg(any(feature = "npu-device", test))]
pub(super) fn decode_fits(free: usize, kv: usize, calibrated_mini: bool, w4a8: bool) -> bool {
    match (calibrated_mini, w4a8) {
        (true, true) => surplus_decode_w4a8(free, kv),
        (true, false) => surplus_decode(free, kv),
        (false, _) => surplus(free, kv),
    }
    .is_some()
}

#[test]
fn minicpm5_edits_keep_the_admitted_mirror_but_evict_at_the_floor() {
    let mib = 1 << 20;
    // Reproduce the X Elite 64K replay. After a four-session load, the
    // next restore had just 6867 MiB of DMA budget and picked two sessions.
    let kv = 1792 * mib;
    let mirror = 8094 * mib;
    let free = 11732 * mib - mirror;
    assert!(!decode_fits(free, kv, false, true));
    assert!(decode_fits(free, kv, true, true));
    for kv in [224 * mib, 896 * mib, kv] {
        for (w4a8, floor) in [(false, 2048 * mib), (true, 1024 * mib)] {
            assert!(decode_fits(kv + floor, kv, true, w4a8));
            assert!(!decode_fits(kv + floor - 1, kv, true, w4a8));
            assert!(!decode_fits(kv + floor, kv, false, w4a8));
        }
    }
}

#[test]
fn partial_w4a8_retains_scratch_headroom() {
    let g = 1usize << 30;
    assert_eq!(w4a8_mirror_budget(10 * g, 2 * g, 6 * g), 6 * g);
    assert_eq!(
        w4a8_mirror_budget(10 * g - 1, 2 * g, 6 * g),
        5 * g + g / 2 - 1
    );
    assert_eq!(w4a8_mirror_budget(4 * g, 2 * g, 6 * g), 0);
    assert_eq!(w4a8_mirror_budget(10 * g, 2 * g, 0), 6 * g);
}

#[cfg(test)]
#[test]
fn pressure_admission_and_decode_release() {
    let g = 1usize << 30;
    let host = dma_budget("MemAvailable: 27262976 kB").unwrap() + HOST_RESERVE;
    let free = headroom(host, &(18 * g).to_string(), &(2 * g).to_string()).unwrap();
    assert_eq!(surplus(free, 9 * g), Some(4 * g));
    assert_eq!(
        surplus(headroom(host, "max", "").unwrap(), 9 * g),
        Some(14 * g)
    );
    assert_eq!(headroom(5, "100", "10"), Some(5));
    assert_eq!(headroom(host, "9", "12"), Some(0));
    assert_eq!(headroom(host, "bad", "0"), None);
    assert_eq!(surplus(12 * g, 9 * g), Some(0));
    assert_eq!(surplus(12 * g - 1, 9 * g), None);
    assert_eq!(surplus(host, usize::MAX), None);
    assert_eq!(surplus_decode(11 * g, 9 * g), Some(0));
    assert_eq!(surplus_decode(11 * g - 1, 9 * g), None);
    assert_eq!(surplus_decode(12 * g, 9 * g), Some(g));
    assert_eq!(surplus_decode_w4a8(10 * g, 9 * g), Some(0));
    assert_eq!(surplus_decode_w4a8(10 * g - 1, 9 * g), None);
    assert_eq!(surplus_decode_w4a8(11 * g, 9 * g), Some(g));
    let w4a8_cap = 2000usize << 20;
    let w8_cap = 3200usize << 20;
    let w4a8_tries: Vec<_> = session_attempts_with_pd_cap(Some(9 * g), 4, None, w4a8_cap).collect();
    assert_eq!(w4a8_tries, vec![4, 3, 2, 1]);
    let w8_tries: Vec<_> = session_attempts_with_pd_cap(Some(10 * g), 2, None, w8_cap).collect();
    assert_eq!(w8_tries, vec![2, 1]);
}

#[cfg(feature = "npu-device")]
pub(super) fn live_dma_budget() -> Option<usize> {
    live_dma_budget_with_reserve(HOST_RESERVE)
}

#[cfg(feature = "npu-device")]
pub(super) fn live_dma_budget_with_reserve(host_reserve: usize) -> Option<usize> {
    let has_system_dma_heap = std::path::Path::new("/dev/dma_heap/system").exists();
    dma_budget_with_reserve(
        &std::fs::read_to_string("/proc/meminfo").ok()?,
        has_system_dma_heap,
        host_reserve,
    )
}

#[cfg(any(feature = "npu-device", test))]
pub(super) const W4A8_PD_CAP: usize = 2560 << 20;

// A full W4A8 mirror needs the actual packed bytes, not four maximum
// per-PD virtual address windows. Keep the native-weight budget rule, and
// let the live allocators enforce the window, slots and pressure per mapping.
#[cfg(any(feature = "npu-device", test))]
pub(super) fn session_attempts(
    budget: Option<usize>,
    max_sessions: usize,
    w4a8_mirror_bytes: Option<usize>,
) -> std::iter::Rev<std::ops::RangeInclusive<usize>> {
    session_attempts_with_pd_cap(budget, max_sessions, w4a8_mirror_bytes, HOT_TIER_PD_CAP)
}

#[cfg(any(feature = "npu-device", test))]
pub(super) fn elite_native_attempts(
    budget: Option<usize>,
    full_hot: Option<bool>,
    context: usize,
    triple: bool,
) -> std::iter::Rev<std::ops::RangeInclusive<usize>> {
    // At 64K the third native session duplicated another 2,368 MiB.
    // It did not improve long prefill and left the mapped CPU weights
    // vulnerable to reclaim just before decode. Keep explicit experiments.
    let limit = match full_hot {
        Some(true) => 4,
        None if context > 16_384 && !triple => 2,
        _ => 3,
    };
    session_attempts(budget, limit, None)
}

#[test]
fn elite_native_long_layout_stays_within_two_sessions_and_live_budget() {
    let ample = Some(4 * HOT_TIER_PD_CAP);
    for context in [16_385, 32_768, 65_536] {
        let attempts = |budget| elite_native_attempts(budget, None, context, false);
        assert!(attempts(ample).eq([2, 1]));
        assert!(attempts(Some(2 * HOT_TIER_PD_CAP)).eq([2, 1]));
        assert!(attempts(Some(2 * HOT_TIER_PD_CAP - 1)).eq([1]));
        assert!(attempts(None).eq([1]));
        assert!(elite_native_attempts(ample, Some(true), context, false).eq([4, 3, 2, 1]));
        assert!(elite_native_attempts(ample, Some(false), context, false).eq([3, 2, 1]));
        assert!(elite_native_attempts(ample, None, context, true).eq([3, 2, 1]));
    }
    assert!(elite_native_attempts(ample, None, 16_384, false).eq([3, 2, 1]));
}

#[cfg(any(feature = "npu-device", test))]
pub(super) fn snap_mini_attempts(
    budget: Option<usize>,
    w4a8: bool,
    full_hot: Option<bool>,
    mirror_bytes: Option<usize>,
    context: usize,
) -> std::iter::Rev<std::ops::RangeInclusive<usize>> {
    let (pd_cap, max_sessions) = match (w4a8, full_hot) {
        (true, Some(false)) => (2000 << 20, 3),
        (true, _) => (2000 << 20, 4),
        (false, Some(true)) => (3200 << 20, 4),
        // Long GQA-16 passes spend most of their time in attention. On
        // X Plus, a second partial native mirror cost ~3.5 GiB without
        // improving prefill. W4A8 can instead fit the entire expert bank.
        (false, None) if context > 16_384 => (3200 << 20, 1),
        (false, _) => (3200 << 20, 2),
    };
    session_attempts_with_pd_cap(budget, max_sessions, mirror_bytes, pd_cap)
}

#[test]
fn snap_mini_full_hot_override_respects_budget_and_defaults() {
    let budget = Some(12800 << 20);
    for (w4a8, full_hot, expected) in [
        (true, None, 4),
        (true, Some(false), 3),
        (true, Some(true), 4),
        (false, None, 2),
        (false, Some(false), 2),
        (false, Some(true), 4),
    ] {
        assert_eq!(
            snap_mini_attempts(budget, w4a8, full_hot, None, 16384).next(),
            Some(expected)
        );
    }
    assert_eq!(
        snap_mini_attempts(budget, false, None, None, 65536).next(),
        Some(1)
    );
    assert_eq!(
        snap_mini_attempts(budget, true, None, None, 65536).next(),
        Some(4)
    );
    assert_eq!(
        snap_mini_attempts(Some(6500 << 20), false, Some(true), None, 65536).next(),
        Some(2)
    );
}

#[cfg(any(feature = "npu-device", test))]
pub(super) fn session_attempts_with_pd_cap(
    budget: Option<usize>,
    max_sessions: usize,
    w4a8_mirror_bytes: Option<usize>,
    pd_cap: usize,
) -> std::iter::Rev<std::ops::RangeInclusive<usize>> {
    let budget = budget.unwrap_or_default();
    let full = w4a8_mirror_bytes.map_or(0, |bytes| {
        budget.saturating_sub(bytes) / super::MOE_PER_PD_STAGING_OVERHEAD_BYTES
    });
    let sessions = (budget / pd_cap).max(full).clamp(1, max_sessions);
    (1..=sessions).rev()
}

#[cfg(any(feature = "npu-device", test))]
pub(super) fn prepare<T, R>(
    attempts: impl Iterator<Item = usize>,
    initial: T,
    session_count: impl Fn(&T) -> usize,
    open: impl Fn(usize) -> Result<T, String>,
    build: impl Fn(T) -> Result<R, String>,
) -> Result<R, String> {
    let mut initial = Some(initial);
    for sessions in attempts {
        let backend = match initial.take() {
            Some(backend) if session_count(&backend) == sessions => Ok(backend),
            previous => {
                // Close the old PDs before opening any new ones.
                drop(previous);
                open(sessions)
            }
        };
        match backend.and_then(&build) {
            Ok(ready) => return Ok(ready),
            Err(error) if sessions == 1 => return Err(error),
            Err(error) => {
                eprintln!(
                    "oxe: MiniCPM5 {sessions}-PD setup failed ({error}); trying {} PD(s)",
                    sessions - 1
                );
            }
        }
    }
    unreachable!("at least one PD is attempted");
}

pub(super) fn calibrated_x_plus() -> bool {
    sched::calibrated_x_plus()
}

// On X Plus the primary PD starts failing mappings around 2320 MiB.
// Apply the reserve to the whole PD, including dense weights and staging.
pub(super) const FIRST_PD_CAP: usize = 2176 << 20;

pub(super) fn use_ycol(
    value: Option<&str>,
    calibrated: bool,
    layers: &[Option<super::MoeLayerMeta>],
) -> bool {
    if let Some(v) = value {
        return v == "1";
    }
    if !calibrated {
        return false;
    }
    let native = |kind| matches!(kind, oxn::MOE_KIND_Q4K_8X8 | oxn::MOE_KIND_Q6K_8X8);
    let mut bank = layers.iter().flatten();
    let Some(first) = bank.next() else {
        return false;
    };
    let supported = |m: &super::MoeLayerMeta| {
        (native(m.gate_kind) && native(m.down_kind))
            || (m.gate_kind == oxn::MOE_KIND_W4A8 && m.down_kind == oxn::MOE_KIND_W4A8)
    };
    supported(first)
        && bank.all(|m| {
            supported(m)
                && (m.gate_kind == oxn::MOE_KIND_W4A8) == (first.gate_kind == oxn::MOE_KIND_W4A8)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu_prefill::{
        allocate_hot_pool, contiguous_session_for_block, pack_hot_slabs_multi_slice,
    };

    #[test]
    fn auto_ycol_requires_calibrated_bank() {
        let native = super::super::MoeLayerMeta {
            gate_kind: oxn::MOE_KIND_Q4K_8X8,
            down_kind: oxn::MOE_KIND_Q6K_8X8,
            exp_w_bytes: 2 << 20,
            shexp_in_slot0: true,
            ycol: false,
        };
        let w4 = super::super::MoeLayerMeta {
            gate_kind: oxn::MOE_KIND_W4A8,
            down_kind: oxn::MOE_KIND_W4A8,
            ..native
        };
        for m in [native, w4] {
            let layers = [None, Some(m)];
            assert!(use_ycol(None, true, &layers));
            assert!(!use_ycol(None, false, &layers));
            assert!(!use_ycol(Some("0"), true, &layers));
            assert!(use_ycol(Some("1"), false, &layers));
        }
        assert!(!use_ycol(None, true, &[Some(native), Some(w4)]));
    }

    #[test]
    fn fourth_moe_session_preserves_dense_blob_size() {
        use super::super::dense_blob_limit;
        assert_eq!(dense_blob_limit(3, true), 128 << 20);
        assert_eq!(dense_blob_limit(4, true), 128 << 20);
        assert_eq!(dense_blob_limit(4, false), 64 << 20);
    }

    #[test]
    fn partial_pd_spends_only_actual_dma() {
        use std::sync::atomic::Ordering;
        let usage = super::super::PdUsage::new(2);
        usage.reserved[0].store(100, Ordering::Release);
        let start = usage.total_reserved_bytes();
        // First PD uses 20 of its 50 byte share. The second gets 80 even
        // if the charge is already reflected in the live reading.
        usage.reserved[0].store(120, Ordering::Release);
        for live in [80, 100] {
            assert_eq!(usage.mirror_remaining(start, 100, live), 80);
        }
        assert_eq!(usage.mirror_remaining(start, 100, 70), 70);
        usage.reserved[1].store(80, Ordering::Release);
        assert_eq!(usage.mirror_remaining(start, 100, 100), 0);
    }

    #[test]
    fn reserved_bytes_track_all_sessions_and_release() {
        use std::sync::atomic::Ordering;
        let usage = super::super::PdUsage::new(3);
        for (pd, mib) in usage.reserved.iter().zip([3200, 3000, 2800]) {
            pd.store(mib << 20, Ordering::Release);
        }
        assert_eq!(usage.total_reserved_bytes(), 9000 << 20);
        usage.reserved[1].store(0, Ordering::Release);
        assert_eq!(usage.total_reserved_bytes(), 6000 << 20);
    }

    #[test]
    fn clamps_host_and_cma_budgets_before_falling_back() {
        let budget = |host_gib, cma_total_gib, cma_free_gib| {
            dma_budget(&format!(
                "MemAvailable: {} kB\nCmaTotal: {} kB\nCmaFree: {} kB\n",
                host_gib << 20,
                cma_total_gib << 20,
                cma_free_gib << 20,
            ))
        };
        let sys_heap_budget = |host_gib, cma_total_gib, cma_free_gib| {
            dma_budget_with_system_heap(
                &format!(
                    "MemAvailable: {} kB\nCmaTotal: {} kB\nCmaFree: {} kB\n",
                    host_gib << 20,
                    cma_total_gib << 20,
                    cma_free_gib << 20,
                ),
                true,
            )
        };
        assert_eq!(
            session_attempts(budget(16, 0, 0), 4, None).collect::<Vec<_>>(),
            [3, 2, 1]
        );
        assert_eq!(
            session_attempts(budget(12, 0, 0), 4, None).collect::<Vec<_>>(),
            [2, 1]
        );
        assert_eq!(
            session_attempts(budget(32, 7, 0), 4, None).collect::<Vec<_>>(),
            [2, 1]
        );
        assert_eq!(
            session_attempts(budget(32, 1, 0), 4, None).collect::<Vec<_>>(),
            [1]
        );
        assert_eq!(
            session_attempts(budget(3, 12, 12), 4, None).collect::<Vec<_>>(),
            [1]
        );
        assert_eq!(session_attempts(None, 4, None).collect::<Vec<_>>(), [1]);
        // System DMA heap ignores low CmaFree (movable page cache in CMA) and budgets by MemAvailable.
        assert_eq!(
            session_attempts(sys_heap_budget(21, 2, 0), 4, None).collect::<Vec<_>>(),
            [4, 3, 2, 1]
        );
        assert_eq!(sys_heap_budget(21, 2, 0), Some(17 << 30));
    }

    #[test]
    fn releases_failed_pd_configuration_before_single_pd_fallback() {
        use std::cell::Cell;

        struct Backend<'a> {
            count: usize,
            live: &'a Cell<usize>,
        }
        impl Drop for Backend<'_> {
            fn drop(&mut self) {
                self.live.set(0);
            }
        }
        let live = Cell::new(0);
        let open = |count| {
            assert_eq!(live.get(), 0);
            live.set(count);
            Ok(Backend { count, live: &live })
        };
        let attempts = std::cell::RefCell::new(Vec::new());
        let backend = prepare(
            session_attempts(Some(3 * HOT_TIER_PD_CAP), 4, None),
            open(1).unwrap(),
            |b| b.count,
            open,
            |b| {
                attempts.borrow_mut().push(b.count);
                if b.count == 1 {
                    Ok(b)
                } else {
                    Err("allocation refused".into())
                }
            },
        )
        .unwrap();
        assert_eq!(*attempts.borrow(), [3, 2, 1]);
        assert_eq!(live.get(), 1);
        drop(backend);
        assert_eq!(live.get(), 0);
    }

    #[test]
    fn w4a8_uses_packed_bytes_and_staging_for_session_admission() {
        let mirror = (7 << 30) + (128 << 20);
        let stage = super::super::MOE_PER_PD_STAGING_OVERHEAD_BYTES;
        let full = mirror + 4 * stage;
        assert!(full < 4 * HOT_TIER_PD_CAP);
        let attempts =
            |free, max| session_attempts(Some(free), max, Some(mirror)).collect::<Vec<_>>();
        assert_eq!(attempts(full, 4), [4, 3, 2, 1]);
        assert_eq!(attempts(full - 1, 4), [3, 2, 1]);
        assert_eq!(attempts(full, 3), [3, 2, 1]);
        assert_eq!(attempts(mirror - 1, 4), [2, 1]);
    }

    #[test]
    fn fourth_session_requires_a_full_tier_and_leaves_command_headroom() {
        assert_eq!(
            session_attempts(Some(4 * HOT_TIER_PD_CAP - 1), 4, None).next(),
            Some(3)
        );
        assert_eq!(
            session_attempts(Some(4 * HOT_TIER_PD_CAP), 4, None).next(),
            Some(4)
        );
        assert_eq!(
            session_attempts_with_pd_cap(Some(4 * W4A8_PD_CAP - 1), 4, None, W4A8_PD_CAP).next(),
            Some(3)
        );
        assert_eq!(
            session_attempts_with_pd_cap(Some(12999 << 20), 4, None, W4A8_PD_CAP)
                .collect::<Vec<_>>(),
            [4, 3, 2, 1]
        );
        let mut layers = [0; 4];
        for layer in 1..28 {
            layers[contiguous_session_for_block(layer, 28, 4)] += 1;
        }
        assert_eq!(layers, [6, 7, 7, 7]);
        for count in layers {
            let sizes = vec![2 << 20; count];
            let slots = oxn::MAX_SLOTS - 1 - 8;
            let pool = allocate_hot_pool(
                4,
                false,
                &sizes,
                161,
                slots,
                HOT_TIER_PD_CAP - (512 << 20),
                Ok,
            );
            assert!(pool.len() <= slots);
            assert_eq!(
                pool[0],
                if calibrated_x_plus() {
                    128 << 20
                } else {
                    oxn::MAX_SLOT_BYTES
                }
            );
            assert_eq!(pack_hot_slabs_multi_slice(&sizes, 161, &pool).0, 161);
            // Compact mode retains 128 MiB cap for fragmented/constrained PDs.
            let compact_pool = allocate_hot_pool(
                4,
                true,
                &sizes,
                161,
                slots,
                HOT_TIER_PD_CAP - (512 << 20),
                Ok,
            );
            assert!(compact_pool.len() <= slots);
            assert_eq!(compact_pool[0], 128 << 20);
            assert_eq!(
                pack_hot_slabs_multi_slice(&sizes, 161, &compact_pool).0,
                161
            );
        }
    }

    #[test]
    fn failed_mapping_preserves_previous_slabs_and_retries_smaller() {
        let mut attempts = Vec::new();
        let pool = allocate_hot_pool(4, true, &[2 << 20], 161, 5, 384 << 20, |bytes| {
            attempts.push(bytes >> 20);
            if attempts.len() == 2 {
                Err("fragmented".to_string())
            } else {
                Ok(bytes)
            }
        });
        assert_eq!(attempts, [128, 128, 64, 64, 64, 2]);
        assert_eq!(pool.len(), 5);
        assert_eq!(pack_hot_slabs_multi_slice(&[2 << 20], 161, &pool).0, 161);
    }

    #[test]
    fn first_pd_small_mappings_cover_the_uniform_bank() {
        let sizes = [1_597_440; 7];
        let budget = FIRST_PD_CAP - (448 << 20);
        let slots = oxn::MAX_SLOTS - 1 - 10;
        let pool = allocate_hot_pool(3, true, &sizes, 161, slots, budget, |bytes| {
            assert!(bytes <= 128 << 20);
            Ok(bytes)
        });
        assert!(pool.len() <= slots);
        assert!(pool.iter().sum::<usize>() <= budget);
        assert_eq!(pack_hot_slabs_multi_slice(&sizes, 161, &pool).0, 161);
    }

    #[test]
    fn three_session_w4a8_fits_a_smaller_first_window() {
        let mut layers = [0; 3];
        for layer in 1..28 {
            layers[Placement::MiniThree([8, 18]).session(layer, 3)] += 1;
        }
        assert_eq!(layers, [7, 10, 10]);
        for (count, mib) in layers.into_iter().zip([1792, 2560, 2560]) {
            let sizes = vec![1_597_440; count];
            let slots = oxn::MAX_SLOTS - 1 - 8;
            let pool = allocate_hot_pool(3, false, &sizes, 161, slots, mib << 20, Ok);
            assert_eq!(pool.iter().sum::<usize>(), count * 161 * sizes[0]);
            assert_eq!(pack_hot_slabs_multi_slice(&sizes, 161, &pool).0, 161);
            assert!(pool.len() <= slots);
        }
    }

    #[test]
    fn exact_three_pd_budget_needs_no_rounding_reserve() {
        for bytes in [1536 << 10, 1984 << 10] {
            let layers = [bytes; 9];
            let need = bytes * 9 * 161;
            let slots = oxn::MAX_SLOTS - 1 - 8;
            let pool = allocate_hot_pool(3, false, &layers, 161, slots, need, |size| {
                (size <= 256 << 20)
                    .then_some(size)
                    .ok_or_else(|| "cap".into())
            });
            assert_eq!(pool.iter().sum::<usize>(), need);
            assert!(pool.len() <= slots);
            assert_eq!(pack_hot_slabs_multi_slice(&layers, 161, &pool).0, 161);
            let short = allocate_hot_pool(3, false, &layers, 161, slots, need - 1, Ok);
            assert_eq!(short.iter().sum::<usize>(), need - bytes);
            assert_eq!(pack_hot_slabs_multi_slice(&layers, 161, &short).0, 160);
        }
    }

    #[test]
    fn native_minicpm5_geometry_fits_three_pd_windows() {
        let gate = oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, 512, 2048);
        let down = oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, 2048, 512);
        let expert_bytes = (2 * gate + down).next_multiple_of(4096);

        let mut layers = [0; 3];
        for layer in 1..28 {
            layers[contiguous_session_for_block(layer, 28, 3)] += 1;
        }
        assert_eq!(layers, [9, 9, 9]);
        let mut two_pd_layers = [0; 2];
        for layer in 1..28 {
            two_pd_layers[contiguous_session_for_block(layer, 28, 2)] += 1;
        }
        assert!(two_pd_layers
            .iter()
            .all(|&n| n * 161 * expert_bytes > HOT_TIER_PD_CAP));

        for n in layers {
            let mut attempts = Vec::new();
            let allocate = |limit: usize, budget, attempts: &mut Vec<usize>| {
                allocate_hot_pool(
                    3,
                    false,
                    &vec![expert_bytes; n],
                    161,
                    oxn::MAX_SLOTS - 1 - 8,
                    budget,
                    |size| {
                        attempts.push(size);
                        (size <= limit << 20)
                            .then_some(size)
                            .ok_or_else(|| "mock cap".into())
                    },
                )
            };
            let budget = HOT_TIER_PD_CAP - (512 << 20);
            let sizes = [512, 384, 256, 128, 64, 32];
            for (index, limit) in sizes.into_iter().enumerate() {
                attempts.clear();
                let pool = allocate(limit, budget, &mut attempts);
                let expected = sizes.map(|cap| (cap << 20) / expert_bytes * expert_bytes);
                assert_eq!(&attempts[..=index], &expected[..=index]);
                assert!(pool.iter().sum::<usize>() <= budget);
                assert!(pool.len() + 8 < oxn::MAX_SLOTS);
                let hot = pack_hot_slabs_multi_slice(&vec![expert_bytes; n], 161, &pool).0;
                assert_eq!(hot == 161, limit >= 128);
                if limit >= 256 {
                    assert!(pool.len() + 8 <= 24);
                }
            }
            let small = allocate(512, 1024 << 20, &mut attempts);
            assert!(small.iter().sum::<usize>() <= 1024 << 20);
            assert!((1..161)
                .contains(&pack_hot_slabs_multi_slice(&vec![expert_bytes; n], 161, &small).0));
            let slabs = allocate(512, budget, &mut attempts);
            assert!(slabs.len() + 8 <= 16);
            let (resident, slices) =
                pack_hot_slabs_multi_slice(&vec![expert_bytes; n], 161, &slabs);
            assert_eq!(resident, 161);
            assert_eq!(slices.len(), n);
            for layer in slices {
                assert_eq!(layer.iter().map(|&(_, _, count)| count).sum::<usize>(), 161);
                for (slab, offset, count) in layer {
                    assert_eq!(offset % 4096, 0);
                    assert!(offset + count * expert_bytes <= slabs[slab]);
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn native_mixed_quant_prefill_has_bitwise_parity_across_sessions() {
        use super::super::{
            Config, NpuAttnMode, TestNpuAttnGuard, TEST_NPU_ATTN_HYBRID_CPU_PERMILLE,
            TEST_W4A8_MOE_MODE,
        };
        use crate::engine::{Engine, EngineConfig};
        use crate::weights::{Backing, LoadOptions, Verify};

        let dir = std::env::temp_dir().join(format!("oxe-native-multipd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5.gguf");
        crate::testkit::mini_minicpm5_mixed_model(&path);
        let opts = LoadOptions {
            cache_dir: Some(dir.clone()),
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            ..Default::default()
        };
        let loaded = crate::load::open(&path, 2, 512, &opts).unwrap();
        let gguf = gguf::Gguf::open(&path).unwrap();
        let cpus = sched::online_allowed_cpus();
        let pool = sched::Pool::new(&cpus[..2], std::time::Duration::from_micros(50)).unwrap();
        let tokens: Vec<u32> = (0..256).map(|i| (i * 17 + 3) % 64).collect();

        let run = |sessions, rows, triple, hybrid: bool| {
            let _mode =
                hybrid.then(|| TestNpuAttnGuard::new(NpuAttnMode::Hybrid, Some(250), Some(500)));
            TEST_NPU_ATTN_HYBRID_CPU_PERMILLE.with(|c| c.set(hybrid.then_some(250)));
            let mut engine = Engine::new(
                &loaded.plan,
                &loaded.ws,
                EngineConfig {
                    n_ctx: 512,
                    logits: true,
                    trace: false,
                    profile: false,
                },
            )
            .unwrap();
            engine.set_dual_microbatch(Some(true));
            TEST_W4A8_MOE_MODE.with(|mode| mode.set(Some(oxn::wfmt::W4a8MoeMode::Off)));
            let stats = engine.enable_npu_prefill(
                &gguf,
                &loaded.ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(
                    8 << 20,
                    sessions,
                    oxn::CAPS_ALL,
                )),
                Config {
                    pack_threads: 2,
                    ..Default::default()
                },
                pool.cpus(),
            );
            TEST_W4A8_MOE_MODE.with(|mode| mode.set(None));
            TEST_NPU_ATTN_HYBRID_CPU_PERMILLE.with(|c| c.set(None));
            let stats = stats.unwrap();
            assert_eq!(stats.pd_sessions, sessions);
            assert_eq!(stats.moe_w4a8_layers, 0);
            assert_eq!(stats.moe_hot_slots_per_layer, loaded.plan.desc.n_expert + 1);

            engine.set_test_triple_moe(triple);
            let _vk = hybrid.then(|| engine.test_force_vk_dual());
            let token = engine.prefill(&pool, &tokens[..rows], rows).unwrap();
            let logits = engine
                .logits()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>();
            if hybrid {
                assert!(engine.npu_prefill_stats().unwrap().attn_calls > 0);
            }
            drop(_vk);
            let stats = engine.release_npu_prefill().unwrap();
            assert!(stats.moe_experts > 0);
            assert!(stats.first_error.is_none());
            (token, logits)
        };
        // Keep the attention and dense projection schedules identical within
        // each comparison. At 128 rows DualPipe is inactive even when forced.
        let reference = run(1, 128, false, false);
        assert_eq!(run(2, 128, false, false), reference);
        assert_eq!(run(3, 128, false, false), reference);
        let dual = run(3, 256, false, false);
        assert_eq!(run(3, 256, true, false), dual);
        // Same head and token split, CPU middle slice at GPU join vs first MoE launch.
        assert_eq!(run(3, 256, false, true), run(3, 256, true, true));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
