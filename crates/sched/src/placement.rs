//! Hybrid-aware CPU placement selector (engine N2, issue #913).
//!
//! The server uses the capacity selector and applies the optional IRQ
//! policy only to automatic homogeneous Oryon pools.
//!
//! Rules (the reasons are in the doc):
//!
//! - An explicit user CPU list is never reordered, extended or re-classified: it keeps the caller's
//!   order and defines its own size (`threads` is ignored for it). CPUs in it that the platform does
//!   not report online, or that are outside the process affinity mask, are dropped with a note —
//!   today's `clamp_to_allowed` behaviour — and a list with nothing left is an error.
//! - With no explicit list, capacity decides only when *every* candidate reports one: the
//!   highest-capacity class is selected, at most `threads` of it, ties in ascending CPU id.
//!   Equal known capacities therefore keep the current ascending-id order.
//! - Missing capacity (absent, empty, unparsable or `0`) degrades the whole machine to the
//!   equal-capacity order with a note. Capacity is never inferred from CPU numbering.
//! - Conflicting data for one CPU id (two entries that disagree) makes that id a non-candidate with
//!   a note.
//! - The selector never returns a CPU outside `online ∩ allowed`; `allowed = None` means the mask
//!   could not be read and every online CPU counts as allowed (the existing `clamp_to_allowed`
//!   fallback). No CPU is ever added to fill `threads`.
//!
//! Only std is used (`std::fs` for the read-only sysfs reader); the caller injects the data, so the
//! selector itself is pure and testable without a real `/sys` or a real affinity mask.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// One CPU's platform data, injected by the caller: sysfs `online` / `cpu_capacity` /
/// sysfs cache topology (see [`read_cpu_dir`]), an override, or a test fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuData {
    pub id: usize,
    /// `false` only when the platform reports the CPU offline (`cpuN/online` is `0`).
    pub online: bool,
    /// Relative capacity (sysfs `cpu_capacity`), or `None` when it is unknown.
    pub capacity: Option<u32>,
    /// Canonical L2 cluster id (lowest CPU id sharing the L2 cache), or `None`
    /// when cache topology is unavailable.
    pub l2_cluster: Option<usize>,
}

/// A documented, stable degradation of the selection. Rendered by `Display` so callers can print
/// exactly one line each; the fixture goldens compare that text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlacementNote {
    /// Two or more entries disagreed about one CPU id; that id is not a candidate.
    DataInconsistent(Vec<usize>),
    /// Auto selection: CPUs the platform reports offline.
    CandidatesOffline(Vec<usize>),
    /// Auto selection: online CPUs outside the process affinity mask.
    CandidatesNotAllowed(Vec<usize>),
    /// An explicit list named CPUs the platform does not report online.
    RequestedOffline(Vec<usize>),
    /// An explicit list named online CPUs outside the process affinity mask.
    RequestedNotAllowed(Vec<usize>),
    /// At least one candidate has no capacity: the equal-capacity (ascending id) order was used.
    CapacityMissing(Vec<usize>),
}

impl std::fmt::Display for PlacementNote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlacementNote::DataInconsistent(ids) => write!(
                f,
                "platform data for {ids:?} is inconsistent; those cpus are not candidates"
            ),
            PlacementNote::CandidatesOffline(ids) => {
                write!(f, "cpus {ids:?} are offline and were not candidates")
            }
            PlacementNote::CandidatesNotAllowed(ids) => write!(
                f,
                "cpus {ids:?} are outside the process affinity mask and were not candidates"
            ),
            PlacementNote::RequestedOffline(ids) => {
                write!(f, "cpus {ids:?} in the requested list are not online")
            }
            PlacementNote::RequestedNotAllowed(ids) => write!(
                f,
                "cpus {ids:?} in the requested list are outside the process affinity mask"
            ),
            PlacementNote::CapacityMissing(ids) => write!(
                f,
                "cpu capacity is unknown for {ids:?}; using the equal-capacity (ascending id) order"
            ),
        }
    }
}

/// Why no usable list could be returned. Conservative by design: the caller keeps its current
/// explicit default instead of guessing, and the notes gathered before the failure are dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlacementError {
    /// No CPU is both online and inside the process affinity mask.
    NoUsableCpu,
    /// Auto selection with a thread budget of zero.
    NoThreads,
    /// Every CPU in the explicit list is unavailable; `dropped` is the list as given.
    RequestedUnavailable { dropped: Vec<usize> },
}

impl std::fmt::Display for PlacementError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlacementError::NoUsableCpu => {
                write!(
                    f,
                    "no cpu is both online and inside the process affinity mask"
                )
            }
            PlacementError::NoThreads => write!(f, "threads must be at least 1"),
            PlacementError::RequestedUnavailable { dropped } => write!(
                f,
                "none of the requested cpus {dropped:?} is available to this process"
            ),
        }
    }
}

/// The chosen CPU list, in the order the pools will use it, plus the degradations that applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub cpus: Vec<usize>,
    pub notes: Vec<PlacementNote>,
}

/// Whether L2 cluster-strided round-robin CPU ordering is enabled (`OXE_CLUSTER_STRIDE=0` disables;
/// default ON `1`).
pub fn cluster_stride_enabled() -> bool {
    match std::env::var("OXE_CLUSTER_STRIDE") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// Parse a Linux sysfs `shared_cpu_list` string (e.g. `"0-3"`, `"4-7"`, `"0,2,4,6"`, `"0-1,8-9"`)
/// into a sorted, deduplicated list of CPU ids. Returns `None` on empty or malformed input.
pub fn parse_shared_cpu_list(s: &str) -> Option<Vec<usize>> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut set = BTreeSet::new();
    for part in trimmed.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return None;
        }
        if let Some((a, b)) = part.split_once('-') {
            let start = a.trim().parse::<usize>().ok()?;
            let end = b.trim().parse::<usize>().ok()?;
            if start > end {
                return None;
            }
            for id in start..=end {
                set.insert(id);
            }
        } else {
            let id = part.parse::<usize>().ok()?;
            set.insert(id);
        }
    }
    if set.is_empty() {
        None
    } else {
        Some(set.into_iter().collect())
    }
}

/// Reorder `cpus` round-robin across L2 clusters so partial teams (e.g. 8 threads on a 12-core
/// 3x4 Oryon-1 X Elite) spread across every L2 cache and LPDDR5X memory fabric port instead of
/// packing into the first two clusters:
///
/// - 12-core X Elite (3x4 clusters `{0..3}, {4..7}, {8..11}`):
///   `[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]`
/// - 8-core X Plus (2x4 clusters `{0..3}, {4..7}`):
///   `[0, 4, 1, 5, 2, 6, 3, 7]`
///
/// Cleanly falls back to the input order when cluster topology is missing for any CPU or fewer
/// than two distinct clusters exist.
pub fn stride_by_cluster(
    cpus: &[usize],
    cluster_of: impl Fn(usize) -> Option<usize>,
) -> Vec<usize> {
    if cpus.len() < 2 {
        return cpus.to_vec();
    }
    let mut clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &id in cpus {
        let Some(cid) = cluster_of(id) else {
            return cpus.to_vec();
        };
        clusters.entry(cid).or_default().push(id);
    }
    if clusters.len() < 2 {
        return cpus.to_vec();
    }
    for members in clusters.values_mut() {
        members.sort_unstable();
        members.dedup();
    }
    let max_len = clusters.values().map(Vec::len).max().unwrap_or(0);
    let mut out = Vec::with_capacity(cpus.len());
    for round in 0..max_len {
        for members in clusters.values() {
            if let Some(&id) = members.get(round) {
                out.push(id);
            }
        }
    }
    out
}

/// Read the canonical L2 cluster id (lowest CPU id sharing the L2 cache) for `id`
/// under a sysfs CPU root (such as `/sys/devices/system/cpu`).
pub fn read_l2_cluster_from_sysfs(sysfs_cpu_root: &Path, id: usize) -> Option<usize> {
    read_l2_cluster_dir(id, &sysfs_cpu_root.join(format!("cpu{id}")))
}

fn read_l2_cluster_dir(id: usize, cpu_dir: &Path) -> Option<usize> {
    let cache = cpu_dir.join("cache");
    let cluster = |dir: &Path| {
        let raw = std::fs::read_to_string(dir.join("shared_cpu_list")).ok()?;
        let list = parse_shared_cpu_list(&raw)?;
        list.contains(&id).then(|| list[0])
    };
    let is_l2 = |dir: &Path| {
        std::fs::read_to_string(dir.join("level")).is_ok_and(|s| s.trim() == "2")
            && std::fs::read_to_string(dir.join("type"))
                .is_ok_and(|s| matches!(s.trim(), "Data" | "Unified"))
    };
    let index2 = cache.join("index2");
    if is_l2(&index2) {
        if let Some(id) = cluster(&index2) {
            return Some(id);
        }
    }
    for entry in std::fs::read_dir(cache).ok()?.flatten() {
        let dir = entry.path();
        if is_l2(&dir) {
            if let Some(id) = cluster(&dir) {
                return Some(id);
            }
        }
    }
    // Keep supporting layout-only fixtures and sysfs exports without cache metadata.
    match std::fs::read_to_string(index2.join("level")) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => cluster(&index2),
        _ => None,
    }
}

/// Order `cpus` round-robin across L2 clusters read from `sysfs_cpu_root`, or keep the input
/// order when `enabled` is false, sysfs is unavailable, or only 1 cluster exists.
pub fn cluster_strided_cpus_from(
    sysfs_cpu_root: &Path,
    cpus: &[usize],
    enabled: bool,
) -> Vec<usize> {
    if !enabled || cpus.len() < 2 {
        return cpus.to_vec();
    }
    stride_by_cluster(cpus, |id| read_l2_cluster_from_sysfs(sysfs_cpu_root, id))
}

/// Order `cpus` round-robin across host L2 clusters from `/sys/devices/system/cpu` (default ON;
/// disable with `OXE_CLUSTER_STRIDE=0`). Cleanly falls back to the input order on missing sysfs
/// or single-cluster topologies.
pub fn cluster_strided_cpus(cpus: &[usize]) -> Vec<usize> {
    cluster_strided_cpus_from(
        Path::new("/sys/devices/system/cpu"),
        cpus,
        cluster_stride_enabled(),
    )
}

/// Static chunks should finish together. On heterogeneous Apple Linux
/// hosts select the highest capacity CPUs within the calling affinity.
pub fn compute_cpus() -> Vec<usize> {
    let allowed = crate::online_allowed_cpus();
    #[cfg(target_os = "linux")]
    if crate::is_apple_silicon() {
        if let Ok(data) = read_cpu_tree(Path::new("/sys/devices/system/cpu")) {
            if let Ok(pool) = select_with_stride(
                &data,
                None,
                Some(&allowed),
                allowed.len(),
                cluster_stride_enabled(),
            ) {
                return pool.cpus;
            }
        }
    }
    cluster_strided_cpus(&allowed)
}

/// Choose the CPUs for one pool from injected platform data.
///
/// `requested` is an explicit user list (`--oxe-cpus`) in the user's order, or `None` for auto
/// selection. `allowed` is the process affinity mask as a CPU list, or `None` when it could not be
/// read. `threads` is the caller's current thread count; auto selection never exceeds it and never
/// pads up to it. When L2 cluster topology (`l2_cluster`) is present across >= 2 clusters and
/// `OXE_CLUSTER_STRIDE` is not `0`, auto-selected CPUs are emitted round-robin across clusters.
pub fn select(
    data: &[CpuData],
    requested: Option<&[usize]>,
    allowed: Option<&[usize]>,
    threads: usize,
) -> Result<Placement, PlacementError> {
    select_with_stride(data, requested, allowed, threads, cluster_stride_enabled())
}

/// Pure form of [`select`] with explicit `cluster_stride` toggle (unit-testable without env vars).
pub fn select_with_stride(
    data: &[CpuData],
    requested: Option<&[usize]>,
    allowed: Option<&[usize]>,
    threads: usize,
    cluster_stride: bool,
) -> Result<Placement, PlacementError> {
    // Merge duplicate ids. Two entries that disagree make the id a non-candidate: the sysfs tree
    // reader cannot produce this, but a caller that merges an override can.
    let mut ids: Vec<usize> = data.iter().map(|d| d.id).collect();
    ids.sort_unstable();
    ids.dedup();
    let mut merged: Vec<(usize, bool, Option<u32>, Option<usize>)> = Vec::with_capacity(ids.len());
    let mut inconsistent: Vec<usize> = Vec::new();
    for id in ids {
        let first = *data.iter().find(|d| d.id == id).expect("id came from data");
        let agree = data.iter().all(|d| {
            d.id != id
                || (d.online == first.online
                    && d.capacity == first.capacity
                    && d.l2_cluster == first.l2_cluster)
        });
        if agree {
            merged.push((id, first.online, first.capacity, first.l2_cluster));
        } else {
            inconsistent.push(id);
            merged.push((id, false, None, None));
        }
    }

    let allowed_set: Option<BTreeSet<usize>> = allowed.map(|a| a.iter().copied().collect());
    let is_allowed = |id: usize| allowed_set.as_ref().is_none_or(|s| s.contains(&id));
    let is_inconsistent = |id: usize| inconsistent.contains(&id);
    let is_online = |id: usize| merged.iter().any(|&(i, on, _, _)| i == id && on);
    let capacity = |id: usize| {
        merged
            .iter()
            .find(|&&(i, _, _, _)| i == id)
            .and_then(|&(_, _, c, _)| c)
    };
    let l2_cluster = |id: usize| {
        merged
            .iter()
            .find(|&&(i, _, _, _)| i == id)
            .and_then(|&(_, _, _, cl)| cl)
    };
    let usable = |id: usize| is_online(id) && is_allowed(id) && !is_inconsistent(id);

    let mut notes = Vec::new();
    if !inconsistent.is_empty() {
        notes.push(PlacementNote::DataInconsistent(inconsistent.clone()));
    }

    if let Some(req) = requested {
        let kept: Vec<usize> = req.iter().copied().filter(|&id| usable(id)).collect();
        if kept.is_empty() {
            return Err(PlacementError::RequestedUnavailable {
                dropped: req.to_vec(),
            });
        }
        let offline: Vec<usize> = req
            .iter()
            .copied()
            .filter(|&id| !usable(id) && !is_inconsistent(id) && !is_online(id))
            .collect();
        let not_allowed: Vec<usize> = req
            .iter()
            .copied()
            .filter(|&id| !usable(id) && !is_inconsistent(id) && is_online(id))
            .collect();
        if !offline.is_empty() {
            notes.push(PlacementNote::RequestedOffline(offline));
        }
        if !not_allowed.is_empty() {
            notes.push(PlacementNote::RequestedNotAllowed(not_allowed));
        }
        return Ok(Placement { cpus: kept, notes });
    }

    if threads == 0 {
        return Err(PlacementError::NoThreads);
    }

    let offline: Vec<usize> = merged
        .iter()
        .filter(|&&(id, on, _, _)| !on && !is_inconsistent(id))
        .map(|&(id, _, _, _)| id)
        .collect();
    let not_allowed: Vec<usize> = merged
        .iter()
        .filter(|&&(id, on, _, _)| on && !is_allowed(id) && !is_inconsistent(id))
        .map(|&(id, _, _, _)| id)
        .collect();
    if !offline.is_empty() {
        notes.push(PlacementNote::CandidatesOffline(offline));
    }
    if !not_allowed.is_empty() {
        notes.push(PlacementNote::CandidatesNotAllowed(not_allowed));
    }

    let candidates: Vec<usize> = merged
        .iter()
        .filter(|&&(id, on, _, _)| on && is_allowed(id) && !is_inconsistent(id))
        .map(|&(id, _, _, _)| id)
        .collect();
    if candidates.is_empty() {
        return Err(PlacementError::NoUsableCpu);
    }

    let unknown: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&id| capacity(id).is_none())
        .collect();
    let pool: Vec<usize> = if unknown.is_empty() {
        let fastest = candidates
            .iter()
            .map(|&id| capacity(id).expect("no unknown candidate here"))
            .max()
            .expect("candidates is not empty");
        candidates
            .iter()
            .copied()
            .filter(|&id| capacity(id) == Some(fastest))
            .collect()
    } else {
        notes.push(PlacementNote::CapacityMissing(unknown));
        candidates
    };
    let ordered = if cluster_stride {
        stride_by_cluster(&pool, l2_cluster)
    } else {
        pool
    };
    let cpus: Vec<usize> = ordered.into_iter().take(threads).collect();
    Ok(Placement { cpus, notes })
}

/// Read one CPU's platform data from a sysfs-like directory: `/sys/devices/system/cpu/cpuN`, or a
/// fixture tree under `tests/fixtures/cpu/` in tests. Read-only.
///
/// - `online`: the trimmed value, `false` only for `0`; a missing or unreadable file counts as
///   online (some platforms have no per-CPU switch).
/// - `cpu_capacity`: the trimmed integer; a missing, empty, unparsable or `0` value is unknown
///   (`None`), never an error — the conservative direction is "no capacity data".
/// - `cache/index*/shared_cpu_list`: Linux cpulist of CPUs sharing the data or unified L2.
///   Missing or malformed topology yields `l2_cluster = None`.
pub fn read_cpu_dir(id: usize, dir: &Path) -> CpuData {
    let online = match std::fs::read_to_string(dir.join("online")) {
        Ok(s) => s.trim() != "0",
        Err(_) => true,
    };
    let capacity = std::fs::read_to_string(dir.join("cpu_capacity"))
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&c| c > 0);
    let l2_cluster = read_l2_cluster_dir(id, dir);
    CpuData {
        id,
        online,
        capacity,
        l2_cluster,
    }
}

/// Scan `root` for `cpuN` directories and read each with [`read_cpu_dir`], ascending by id.
/// Anything that is not `cpu<digits>` is ignored, so a fixture directory may hold a golden file
/// next to the tree.
pub fn read_cpu_tree(root: &Path) -> std::io::Result<Vec<CpuData>> {
    let mut out = Vec::new();
    #[cfg(target_os = "macos")]
    if root == Path::new("/sys/devices/system/cpu") {
        let (p, e) = crate::darwin::topology();
        return Ok((0..p + e)
            .map(|id| CpuData {
                id,
                online: true,
                capacity: Some(if id < p { 2 } else { 1 }),
                l2_cluster: None,
            })
            .collect());
    }
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if let Some(rest) = name.strip_prefix("cpu") {
            if let Ok(id) = rest.parse::<usize>() {
                if entry.file_type()?.is_dir() {
                    out.push(read_cpu_dir(id, &entry.path()));
                }
            }
        }
    }
    out.sort_by_key(|d| d.id);
    Ok(out)
}

/// Only change placement on full homogeneous Linux masks. A thread count
/// still permits placement, while explicit CPU lists bypass this selector.
pub fn quiet_decode_team(width: usize) -> Option<Vec<usize>> {
    quiet_team_for_host(Some(width))
}

/// The quiet launch profile uses every eligible core except CPU 0.
/// Admission and server startup must resolve the same mask.
pub fn quiet_profile_team() -> Option<Vec<usize>> {
    quiet_team_for_host(None)
}

fn quiet_team_for_host(width: Option<usize>) -> Option<Vec<usize>> {
    if !cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        return None;
    }
    let allowed = crate::online_allowed_cpus();
    let data = read_cpu_tree(Path::new("/sys/devices/system/cpu")).ok()?;
    let placed = select_with_stride(
        &data,
        None,
        Some(&allowed),
        allowed.len(),
        cluster_stride_enabled(),
    )
    .ok()?;
    if data.iter().filter(|c| c.online).count() != allowed.len()
        || placed.cpus.len() != allowed.len()
    {
        return None;
    }
    quiet_team(
        placed.cpus,
        width,
        std::env::var("OXE_CPU_AVOID_IRQ0").ok().as_deref(),
        std::env::var("OXE_ALLOW_CPU0").ok().as_deref(),
    )
}

fn quiet_team(
    mut cpus: Vec<usize>,
    width: Option<usize>,
    avoid: Option<&str>,
    allow: Option<&str>,
) -> Option<Vec<usize>> {
    if !matches!(cpus.len(), 8 | 10 | 12)
        || !cpus.contains(&0)
        || width.is_some_and(|n| n > cpus.len())
        || matches!(avoid, Some("off" | "0"))
        || allow == Some("1")
    {
        return None;
    }
    cpus.retain(|&cpu| cpu != 0);
    if let Some(n) = width {
        cpus.truncate(n);
    }
    Some(cpus)
}

/// Linux IRQ totals since boot, keyed by the actual (possibly sparse) CPU IDs.
/// Ignore summary lines without a complete per-CPU count vector.
fn irq_totals(input: &str) -> Option<BTreeMap<usize, u64>> {
    let mut lines = input.lines();
    let ids = lines
        .next()?
        .split_whitespace()
        .map(|s| s.strip_prefix("CPU")?.parse().ok())
        .collect::<Option<Vec<usize>>>()?;
    let mut totals: BTreeMap<_, _> = ids.iter().map(|&id| (id, 0u64)).collect();
    if ids.is_empty() || ids.len() != totals.len() {
        return None;
    }
    let mut found = false;
    for line in lines {
        let Some((_, counts)) = line.split_once(':') else {
            continue;
        };
        let Ok(row) = counts
            .split_whitespace()
            .take(ids.len())
            .map(str::parse::<u64>)
            .collect::<Result<Vec<_>, _>>()
        else {
            continue;
        };
        if row.len() != ids.len() {
            continue;
        }
        for (&id, v) in ids.iter().zip(row) {
            totals.insert(id, totals[&id].saturating_add(v));
        }
        found = true;
    }
    found.then_some(totals)
}

/// Called only for an automatic homogeneous Oryon pool. Keep the order of
/// cluster slots by exchanging the leader with a peer in its cluster where possible.
pub fn quiet_decode_pool(
    data: &[CpuData],
    allowed: &[usize],
    interrupts: &str,
) -> Option<Vec<usize>> {
    if allowed.len() < 8 || !allowed.contains(&0) {
        return None;
    }
    let cluster = |id| data.iter().find(|c| c.id == id && c.online)?.l2_cluster;
    let mut groups = BTreeMap::<_, usize>::new();
    for &id in allowed {
        *groups.entry(cluster(id)?).or_insert(0) += 1;
    }
    // Ten-core parts can expose two equal clusters or a 4+3+3 split.
    let balanced = if allowed.len() == 10 {
        matches!(groups.len(), 2 | 3)
            && groups
                .values()
                .all(|&n| (n * groups.len()).abs_diff(10) < groups.len())
    } else {
        groups.len() >= 2 && groups.values().all(|&n| n == 4)
    };
    if !balanced {
        return None;
    }
    let mut cpus = stride_by_cluster(allowed, cluster);
    cpus.retain(|&c| c != 0);
    if let Some(totals) = irq_totals(interrupts).filter(|t| cpus.iter().all(|c| t.contains_key(c)))
    {
        let leader = *cpus.iter().min_by_key(|c| totals[c])?;
        let first = cpus.iter().position(|&c| cluster(c) == cluster(leader))?;
        let pos = cpus.iter().position(|&c| c == leader)?;
        cpus.swap(first, pos);
        cpus.rotate_left(first);
    }
    Some(cpus)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_clustered(clusters: &[&[usize]]) -> Vec<CpuData> {
        let mut out = Vec::new();
        for group in clusters {
            let cid = *group.iter().min().unwrap();
            for &id in *group {
                out.push(CpuData {
                    id,
                    online: true,
                    capacity: Some(1024),
                    l2_cluster: Some(cid),
                });
            }
        }
        out.sort_by_key(|d| d.id);
        out
    }

    #[test]
    fn parse_shared_cpu_list_handles_ranges_lists_and_invalid_inputs() {
        assert_eq!(parse_shared_cpu_list("0-3\n"), Some(vec![0, 1, 2, 3]));
        assert_eq!(parse_shared_cpu_list("4-7"), Some(vec![4, 5, 6, 7]));
        assert_eq!(parse_shared_cpu_list("8-11"), Some(vec![8, 9, 10, 11]));
        assert_eq!(parse_shared_cpu_list("0,2,4,6"), Some(vec![0, 2, 4, 6]));
        assert_eq!(
            parse_shared_cpu_list(" 0-1, 8-9 \n"),
            Some(vec![0, 1, 8, 9])
        );
        assert_eq!(parse_shared_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_shared_cpu_list(""), None);
        assert_eq!(parse_shared_cpu_list("   "), None);
        assert_eq!(parse_shared_cpu_list("3-1"), None);
        assert_eq!(parse_shared_cpu_list("0-3,"), None);
        assert_eq!(parse_shared_cpu_list("abc"), None);
    }

    #[test]
    fn oryon_12c_three_cluster_striding_full_and_partial_teams() {
        let data = mk_clustered(&[&[0, 1, 2, 3], &[4, 5, 6, 7], &[8, 9, 10, 11]]);

        // Full 12-core X Elite round-robin across 3x4 L2 clusters
        assert_eq!(
            select_with_stride(&data, None, None, 12, true)
                .unwrap()
                .cpus,
            vec![0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
        );
        // Partial N = 4, 6, 8 teams span all 3 L2 clusters / memory fabric ports
        assert_eq!(
            select_with_stride(&data, None, None, 4, true).unwrap().cpus,
            vec![0, 4, 8, 1]
        );
        assert_eq!(
            select_with_stride(&data, None, None, 6, true).unwrap().cpus,
            vec![0, 4, 8, 1, 5, 9]
        );
        assert_eq!(
            select_with_stride(&data, None, None, 8, true).unwrap().cpus,
            vec![0, 4, 8, 1, 5, 9, 2, 6]
        );

        // Escape hatch OXE_CLUSTER_STRIDE=0 restores linear ordering
        assert_eq!(
            select_with_stride(&data, None, None, 8, false)
                .unwrap()
                .cpus,
            vec![0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(
            select_with_stride(&data, None, None, 12, false)
                .unwrap()
                .cpus,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        );

        // Explicit user list is never reordered even with cluster topology
        assert_eq!(
            select_with_stride(&data, Some(&[0, 1, 2, 3]), None, 8, true)
                .unwrap()
                .cpus,
            vec![0, 1, 2, 3]
        );
    }

    #[test]
    fn oryon_8c_two_cluster_striding_full_and_partial_teams() {
        let data = mk_clustered(&[&[0, 1, 2, 3], &[4, 5, 6, 7]]);

        assert_eq!(
            select_with_stride(&data, None, None, 8, true).unwrap().cpus,
            vec![0, 4, 1, 5, 2, 6, 3, 7]
        );
        assert_eq!(
            select_with_stride(&data, None, None, 4, true).unwrap().cpus,
            vec![0, 4, 1, 5]
        );
        assert_eq!(
            select_with_stride(&data, None, None, 6, true).unwrap().cpus,
            vec![0, 4, 1, 5, 2, 6]
        );
    }

    #[test]
    fn single_cluster_and_missing_sysfs_fallback_to_linear_order() {
        // Single cluster: fallback cleanly to linear order
        let single = mk_clustered(&[&[0, 1, 2, 3, 4, 5, 6, 7]]);
        assert_eq!(
            select_with_stride(&single, None, None, 6, true)
                .unwrap()
                .cpus,
            vec![0, 1, 2, 3, 4, 5]
        );

        // Missing sysfs directory: fallback cleanly to linear order
        let missing = std::env::temp_dir().join("oxe-sched-nonexistent-sysfs-dir");
        let cpus: Vec<usize> = (0..12).collect();
        assert_eq!(cluster_strided_cpus_from(&missing, &cpus, true), cpus);
    }

    #[test]
    fn synthetic_sysfs_tree_reads_l2_shared_cpu_list_and_strides() {
        let root = std::env::temp_dir().join(format!(
            "oxe-sched-l2-sysfs-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let specs = [(0..4, "0-3\n"), (4..8, "4-7\n"), (8..12, "8-11\n")];
        for (range, list) in specs {
            for id in range {
                let cdir = root.join(format!("cpu{id}"));
                let cache = cdir.join("cache");
                std::fs::create_dir_all(cache.join("index2")).unwrap();
                std::fs::create_dir_all(cache.join("index3")).unwrap();
                std::fs::write(cdir.join("cpu_capacity"), "1024\n").unwrap();
                std::fs::write(cache.join("index2/level"), "3\n").unwrap();
                std::fs::write(cache.join("index2/type"), "Unified\n").unwrap();
                std::fs::write(cache.join("index2/shared_cpu_list"), "0-11\n").unwrap();
                std::fs::write(cache.join("index3/level"), "2\n").unwrap();
                std::fs::write(cache.join("index3/type"), "Unified\n").unwrap();
                std::fs::write(cache.join("index3/shared_cpu_list"), list).unwrap();
            }
        }
        let data = read_cpu_tree(&root).unwrap();
        assert_eq!(data.len(), 12);
        assert_eq!(data[0].l2_cluster, Some(0));
        assert_eq!(data[5].l2_cluster, Some(4));
        assert_eq!(data[11].l2_cluster, Some(8));

        assert_eq!(
            select_with_stride(&data, None, None, 8, true).unwrap().cpus,
            vec![0, 4, 8, 1, 5, 9, 2, 6]
        );
        let all12: Vec<usize> = (0..12).collect();
        assert_eq!(
            cluster_strided_cpus_from(&root, &all12, true),
            vec![0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
        );
        assert_eq!(cluster_strided_cpus_from(&root, &all12, false), all12);

        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn quiet_cluster_teams() {
        for (n, width) in [(8, 6), (8, 7), (10, 9), (12, 8), (12, 9), (12, 11)] {
            let order: Vec<_> = (0..4).flat_map(|i| (i..n).step_by(4)).collect();
            let data: Vec<_> = (0..n)
                .map(|id| CpuData {
                    id,
                    online: true,
                    capacity: Some(1024),
                    l2_cluster: Some(id / 4 * 4),
                })
                .collect();
            let placed = select_with_stride(&data, None, None, n, true).unwrap();
            let profile = quiet_team(placed.cpus.clone(), None, None, None).unwrap();
            assert_eq!(profile, order[1..]);
            let team = quiet_team(placed.cpus, Some(width), None, None).unwrap();
            assert_eq!(team, order[1..=width]);
            assert_eq!(
                quiet_team(order.clone(), Some(n), None, None).unwrap(),
                order[1..]
            );
            let width = Some(width);
            assert!(quiet_team(order.clone(), width, Some("0"), None).is_none());
            assert!(quiet_team(order.clone(), width, Some("off"), None).is_none());
            assert!(quiet_team(order, width, None, Some("1")).is_none());
        }
    }

    #[test]
    fn irq_leader_and_sparse_columns() {
        let counts = irq_totals("CPU1 CPU4\n 9: 20 7 timer\nIPI0: 1 2\nErr: 4\n bad: 3 x").unwrap();
        assert_eq!((counts[&1], counts[&4]), (21, 9));
        assert!(irq_totals("CPU0 CPU0\n1: 2 3").is_none());
        assert!(irq_totals("CPU0 CPU4\nErr: 1").is_none());
        let data: Vec<_> = (0..12)
            .map(|id| CpuData {
                id,
                online: true,
                capacity: Some(1),
                l2_cluster: Some(id / 4),
            })
            .collect();
        let all: Vec<_> = (0..12).collect();
        assert_eq!(
            quiet_decode_pool(&data, &all[..8], "").unwrap(),
            [4, 1, 5, 2, 6, 3, 7]
        );
        assert_eq!(
            quiet_decode_pool(&data, &all, "").unwrap(),
            [4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
        );
        assert!(quiet_decode_pool(&data, &all[..10], "").is_none());
        let mut balanced = data.clone();
        for cpu in &mut balanced {
            cpu.l2_cluster = Some(cpu.id / 5);
        }
        assert!(quiet_decode_pool(&balanced, &all[..10], "").is_some());
        let irq = "CPU0 CPU1 CPU2 CPU3 CPU4 CPU5 CPU6 CPU7\n 7: 0 5 2 7 8 4 4 9";
        assert_eq!(
            quiet_decode_pool(&data, &all[..8], irq).unwrap(),
            [2, 5, 1, 6, 3, 7, 4]
        );
    }
}

/// Limit measured FITQ dispatch choices to this Oryon device-tree ID.
pub fn calibrated_x_elite() -> bool {
    static MATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MATCH.get_or_init(|| {
        cfg!(all(target_arch = "aarch64", target_os = "linux"))
            && super::read_device_tree_compatible(&mut [0; 512])
                .is_some_and(|dt| dt.split(|&b| b == 0).any(|id| id == b"qcom,x1e80100"))
    })
}

/// Keep the caller on the same core in both pools. CPU 0 is last.
/// Only the full X Elite team measured faster including that core.
pub fn fitq_pools(
    data: &[CpuData],
    allowed: &[usize],
    decode: Option<usize>,
    batch: Option<usize>,
) -> Result<(Vec<usize>, Vec<usize>), PlacementError> {
    fitq_pool_layout(data, allowed, decode, batch, calibrated_x_elite())
}

fn fitq_pool_layout(
    data: &[CpuData],
    allowed: &[usize],
    decode: Option<usize>,
    batch: Option<usize>,
    elite: bool,
) -> Result<(Vec<usize>, Vec<usize>), PlacementError> {
    let available = data.iter().filter(|c| c.online && allowed.contains(&c.id));
    let peak = available.clone().filter_map(|c| c.capacity).max();
    let eligible: Vec<_> = available
        .filter(|c| c.capacity == peak)
        .map(|c| c.id)
        .collect();
    let mut cores = select(data, None, Some(&eligible), 64)?.cpus;
    cores.sort_by_key(|&id| id == 0);
    let default = if elite && cores.len() == 12 && cores.contains(&0) {
        12
    } else {
        cores.iter().filter(|&&id| id != 0).count().clamp(1, 11)
    };
    let mut dec = cores.clone();
    dec.truncate(decode.unwrap_or(default).max(1));
    cores.truncate(batch.unwrap_or(64).max(1));
    Ok((dec, cores))
}

#[test]
fn fitq_capacity_pools() {
    for (n, first, width) in [(8, 0, 7), (12, 0, 11), (18, 6, 11)] {
        let ids: Vec<_> = (0..n).collect();
        let data: Vec<_> = ids
            .iter()
            .map(|&id| CpuData {
                id,
                online: true,
                capacity: Some(if id < first { 750 } else { 1024 }),
                l2_cluster: Some(id / 4),
            })
            .collect();
        let (d, p) = fitq_pool_layout(&data, &ids, None, None, false).unwrap();
        if n == 12 {
            let (full, batch) = fitq_pool_layout(&data, &ids, None, None, true).unwrap();
            assert_eq!(full, batch);
            assert_eq!(full.len(), 12);
            assert_eq!(full.last(), Some(&0));
            let (short, batch) = fitq_pool_layout(&data, &ids, Some(8), Some(10), true).unwrap();
            assert_eq!(short, full[..8]);
            assert_eq!(batch, full[..10]);
            let (masked, _) = fitq_pool_layout(&data, &ids[..11], None, None, true).unwrap();
            assert_eq!(masked.len(), 10);
            assert!(!masked.contains(&0));
        }
        assert_eq!((d.len(), p.len()), (width, n - first));
        assert!(!d.contains(&0));
        assert_eq!(d, p[..width]);
        assert!(p.iter().all(|&id| id >= first));
    }
}

#[test]
fn fitq_peak_respects_affinity_and_offline_cpus() {
    let data = [512, 750, 1024, 1024]
        .into_iter()
        .enumerate()
        .map(|(id, capacity)| CpuData {
            id,
            online: id != 2,
            capacity: Some(capacity),
            l2_cluster: None,
        })
        .collect::<Vec<_>>();
    for allowed in [&[0, 1][..], &[0, 1, 2]] {
        assert_eq!(
            fitq_pools(&data, allowed, None, None).unwrap(),
            (vec![1], vec![1])
        );
    }
}
