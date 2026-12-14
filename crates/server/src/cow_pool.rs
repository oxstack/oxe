//! Worker-owned Linux COW images. A pristine SlotKv pins the sealed memfd even
//! after fork_prefill closes its fd. Never return a used mapping to this LRU.
use crate::workspace_sam::WorkspaceSamScope;
use model::engine::{Engine, SlotKv};
use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

// Keep the original idle mapping budget independent of live batch width.
pub(crate) const POOL_FOLLOWERS: usize = 7;
pub(crate) const MIN_TOKENS: usize = 512;
#[cfg(target_os = "linux")]
const MAX_IMAGES: usize = 64;
pub(crate) const RESERVE: usize = 512 << 20;

pub(crate) const LONG_CTX: usize = 131_072;

/// Keep space for the desktop, driver allocations and transient page cache.
pub(crate) fn reserve(ctx: usize) -> usize {
    if ctx >= LONG_CTX {
        5 << 30
    } else {
        RESERVE
    }
}

pub(crate) fn require(free: Option<usize>, charges: &[usize]) -> Result<usize, String> {
    let available = free.ok_or("long context: cannot read physical/cgroup memory headroom")?;
    let required = charges
        .iter()
        .try_fold(0usize, |sum, &n| sum.checked_add(n))
        .ok_or("long context: memory budget overflow")?;
    if required > available {
        return Err(format!("long context requires {required} bytes including reserve, only {available} available. Reduce context, batch lanes or session RAM"));
    }
    Ok(required)
}

fn budget(mib: Option<&str>, total: usize) -> usize {
    match mib {
        Some(v) => v
            .trim()
            .parse::<usize>()
            .ok()
            .and_then(|m| m.checked_mul(1 << 20))
            .unwrap_or(0),
        None if total >= 28 << 30 => 512 << 20,
        None => 256 << 20,
    }
}

// Account for every finite ancestor, including the service's enclosing slice.
// Failure to read a required counter disables allocation.
#[cfg(target_os = "macos")]
pub(crate) fn headroom() -> Option<usize> {
    sched::available_memory().ok()?.try_into().ok()
}
#[cfg(target_os = "linux")]
pub(crate) fn headroom() -> Option<usize> {
    let mut free = usize::try_from(crate::prefix_store::proc_mem_available()?).ok()?;
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let group = groups.lines().find_map(|l| l.strip_prefix("0::/"))?;
    let root = std::path::Path::new("/sys/fs/cgroup");
    let dir = root.join(group);
    for parent in dir.ancestors().take_while(|p| p.starts_with(root)) {
        if parent == root && !parent.join("memory.max").exists() {
            break;
        }
        let max = std::fs::read_to_string(parent.join("memory.max")).ok()?;
        if max.trim() != "max" {
            let used = std::fs::read_to_string(parent.join("memory.current")).ok()?;
            free = free.min(
                max.trim()
                    .parse::<usize>()
                    .ok()?
                    .saturating_sub(used.trim().parse().ok()?),
            );
        }
    }
    Some(free)
}

pub(crate) fn resident(eng: &Engine<'_>, n: usize) -> usize {
    let mem = eng.ctx_mem();
    let d = &eng.plan.desc;
    // SAFETY: sysconf has no pointer arguments or caller preconditions.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .unwrap_or(65536)
        .max(4096);
    let rows =
        eng.n_att()
            .saturating_mul(d.n_head_kv)
            .saturating_mul(if eng.kv_type().packed_v() {
                2
            } else {
                d.head_dim.saturating_add(1)
            });
    // Both ends of each strided row can be partial pages. Recurrent
    // state is two contiguous ranges. Include alignment between arenas.
    mem.kv_per_pos
        .saturating_mul(n)
        .saturating_add(rows.saturating_mul(2 * page))
        .min(mem.kv)
        .saturating_add(mem.recurrent)
        .saturating_add(8 * page)
}

pub(crate) struct Request<'a> {
    pub scope: &'a WorkspaceSamScope,
    pub tokens: &'a [u32],
    pub ubatch: usize,
    pub strict_tail: bool,
    pub splits: &'a [usize],
}

impl Request<'_> {
    fn calls(&self) -> impl Iterator<Item = (usize, bool)> + '_ {
        crate::batch::prefill_plan(
            0,
            self.splits,
            self.tokens.len(),
            self.ubatch
                .max(1)
                .saturating_mul(crate::generate::CANCEL_UBATCHES.max(1)),
        )
    }
}

fn hash(tokens: &[u32]) -> u64 {
    let mut h = DefaultHasher::new();
    tokens.hash(&mut h);
    h.finish()
}

struct Image {
    scope: WorkspaceSamScope,
    tokens: Box<[u32]>,
    hash: u64,
    ubatch: usize,
    strict_tail: bool,
    ends: Box<[usize]>,
    logits: Arc<[f32]>,
    views: Vec<SlotKv>,
    #[cfg(target_os = "linux")]
    charge: usize,
}

impl Image {
    fn same_scope(&self, req: &Request<'_>) -> bool {
        self.scope.key == req.scope.key
            && Arc::ptr_eq(&self.scope.store, &req.scope.store)
            && self.ubatch == req.ubatch
            && self.strict_tail == req.strict_tail
    }

    // LCP rounded down to a shared call boundary. The caller checks
    // scope and excludes recurrent engines before using a partial image.
    fn quiet_prefix(&self, req: &Request<'_>) -> usize {
        let mut prefix = 0;
        for (&end, (peer_end, last)) in self.ends.iter().zip(req.calls()) {
            if last || end != peer_end || self.tokens[prefix..end] != req.tokens[prefix..end] {
                break;
            }
            prefix = end;
        }
        prefix
    }

    fn matches(&self, req: &Request<'_>) -> bool {
        let Some(prefix) = req.tokens.get(..self.tokens.len()) else {
            return false;
        };
        self.same_scope(req)
            && self.hash == hash(prefix)
            && self.tokens.as_ref() == prefix
            // A completed output call can supply a quiet prefix on the
            // identical grid: only the final FFN row and head are skipped,
            // after all KV and recurrent writes. Never do the reverse.
            && (prefix.len()<req.tokens.len() || !self.logits.is_empty())
            && req.calls().map(|c|c.0).take(self.ends.len()).eq(self.ends.iter().copied())
    }
}

// Only rewind a pristine private mapping. This also clears stale V rows.
fn rewind(eng: &mut Engine<'_>, view: &mut SlotKv, prefix: usize) {
    eng.with_slot_kv(view, |e| {
        let mut snap = e.save_recurrent();
        snap.pos = prefix;
        e.restore_recurrent(&snap);
    });
}

pub(crate) struct Pool {
    pub(crate) limit: usize,
    images: VecDeque<Image>,
}

impl Pool {
    pub(crate) fn new() -> Self {
        #[cfg(target_os = "macos")]
        let total = 0; // sealed prefix images are Linux-only
        #[cfg(target_os = "linux")]
        let total = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    l.strip_prefix("MemTotal:")?
                        .split_whitespace()
                        .next()?
                        .parse::<usize>()
                        .ok()
                })
            })
            .unwrap_or(0)
            .saturating_mul(1024);
        Self {
            limit: budget(
                std::env::var("OXE_COW_PREFIX_POOL_MB").ok().as_deref(),
                total,
            ),
            images: VecDeque::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.images.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    pub(crate) fn trim_for(&mut self, growth: usize) {
        if !headroom().is_some_and(|free| free >= growth.saturating_add(RESERVE)) {
            self.clear();
        }
    }

    #[cfg(target_os = "linux")]
    fn reserve(&mut self, charge: usize, growth: usize, ctx: usize) -> bool {
        if charge > self.limit {
            return false;
        }
        let mut used = self
            .images
            .iter()
            .fold(0usize, |sum, e| sum.saturating_add(e.charge));
        let need = charge.saturating_add(growth).saturating_add(reserve(ctx));
        loop {
            if self.images.len() < MAX_IMAGES
                && used <= self.limit - charge
                && headroom().is_some_and(|free| free >= need)
            {
                return true;
            }
            let Some(old) = self.images.pop_front() else {
                return false;
            };
            used = used.saturating_sub(old.charge);
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn capture(
        &mut self,
        eng: &mut Engine<'_>,
        req: &Request<'_>,
        logits: Option<&[f32]>,
        growth: usize,
    ) {
        let n = eng.pos();
        if n < MIN_TOKENS
            || n > req.tokens.len()
            || logits.is_some() != (n == req.tokens.len())
            || self
                .images
                .iter()
                .any(|e| e.tokens.len() == n && e.matches(req))
        {
            return;
        }
        let calls = req.calls().take_while(|c| c.0 <= n).enumerate();
        let Some((last, (end, output))) = calls.last() else {
            return;
        };
        if (end, output) != (n, logits.is_some()) {
            return;
        }
        let charge = resident(eng, n)
            .saturating_add(n.saturating_mul(4))
            .saturating_add((last + 1).saturating_mul(std::mem::size_of::<usize>()))
            .saturating_add(std::mem::size_of_val(logits.unwrap_or_default()))
            .saturating_add(16384);
        if !self.reserve(charge, growth, eng.n_ctx) {
            return;
        }
        let Ok((views, _)) = eng.fork_prefill(POOL_FOLLOWERS) else {
            return;
        };
        let tokens = &req.tokens[..n];
        self.images.push_back(Image {
            scope: req.scope.clone(),
            tokens: tokens.into(),
            hash: hash(tokens),
            ubatch: req.ubatch,
            strict_tail: req.strict_tail,
            ends: req.calls().take(last + 1).map(|c| c.0).collect(),
            logits: logits.unwrap_or_default().into(),
            views,
            charge,
        });
    }

    // Give queued peers unused mappings from this capture, leaving at
    // least one pristine view for later arrivals.
    pub(crate) fn followers(
        &mut self,
        req: &Request<'_>,
        n: usize,
        count: usize,
    ) -> Option<Vec<SlotKv>> {
        let entry = self.images.back_mut()?;
        if entry.tokens.len() != n || entry.views.len() <= count || !entry.matches(req) {
            return None;
        }
        Some(entry.views.split_off(entry.views.len() - count))
    }

    // Renew one pristine private mapping into a new set of eight. The
    // pool retains at most seven followers plus the original mapping.
    // with_slot_kv restores the live recurrent ring index even on unwind.
    fn refill(image: &mut Image, eng: &mut Engine<'_>, growth: usize) {
        #[cfg(target_os = "linux")]
        if image.views.len() == 1
            && headroom().is_some_and(|free| {
                free >= reserve(eng.n_ctx)
                    .saturating_add(image.charge)
                    .saturating_add(growth)
            })
        {
            if let Ok((views, _)) =
                eng.with_slot_kv(&mut image.views[0], |e| e.fork_prefill(POOL_FOLLOWERS))
            {
                image.views.extend(views);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (image, eng, growth);
    }

    pub(crate) fn replenish(&mut self, eng: &mut Engine<'_>) {
        for image in &mut self.images {
            Self::refill(image, eng, 0);
        }
    }

    // A late arrival can share the primary's *complete* sealed image even
    // when its user turn differs. Rewind only an unused private view, never
    // the running lane. Recurrent state cannot be truncated this way.
    pub(crate) fn join_live(
        &mut self,
        eng: &mut Engine<'_>,
        req: &Request<'_>,
        growth: usize,
    ) -> Option<(SlotKv, Arc<[f32]>)> {
        if eng.plan.desc.n_recurrent() != 0 {
            return None;
        }
        let image = self.images.iter_mut().rev().find(|im| {
            im.same_scope(req)
                && im
                    .views
                    .last()
                    .is_some_and(|v| eng.shared_prefix_rows(v) >= im.tokens.len())
        })?;
        if image.matches(req) {
            // Consume the last pristine mapping too. Refilling would give
            // that lane a different image just before the B=8 scan.
            if headroom()? < reserve(eng.n_ctx).saturating_add(growth) {
                return None;
            }
            let view = image.views.pop()?;
            let logits = Arc::clone(&image.logits);
            if image.views.is_empty() {
                self.images.retain(|im| !im.views.is_empty());
            }
            return Some((view, logits));
        }
        let prefix = image.quiet_prefix(req);
        // Zeroing the private V suffix can fault in strided pages too.
        if prefix < MIN_TOKENS
            || headroom()?
                < reserve(eng.n_ctx)
                    .saturating_add(growth)
                    .saturating_add(resident(eng, image.tokens.len() - prefix))
        {
            return None;
        }
        let mut view = image.views.pop()?;
        if image.views.is_empty() {
            self.images.retain(|im| !im.views.is_empty());
        }
        rewind(eng, &mut view, prefix);
        Some((view, Arc::from([])))
    }

    pub(crate) fn checkout(
        &mut self,
        eng: &mut Engine<'_>,
        req: &Request<'_>,
        growth: usize,
    ) -> Option<(SlotKv, Arc<[f32]>)> {
        let mut best = None;
        let mut longest = 0;
        for (index, image) in self.images.iter().enumerate().rev() {
            if image.tokens.len() < longest || !image.same_scope(req) {
                continue;
            }
            // Prefer a saved boundary on ties. A full prompt can be the
            // only image left after eviction or an extra-slot capture.
            let prefix = if image.matches(req) {
                image.tokens.len()
            } else if eng.plan.desc.n_recurrent() == 0 && image.tokens.len() > longest {
                image.quiet_prefix(req)
            } else {
                continue;
            };
            if prefix >= MIN_TOKENS && (prefix > longest || prefix == image.tokens.len()) {
                best = Some(index);
                longest = prefix;
                if longest == req.tokens.len() {
                    break;
                }
            }
        }
        let index = best?;
        let discarded = self.images[index].tokens.len() - longest;
        let growth = if discarded > 0 {
            growth.saturating_add(resident(eng, discarded))
        } else {
            growth
        };
        if headroom()? < reserve(eng.n_ctx).saturating_add(growth) {
            self.clear();
            return None;
        }
        let mut image = self.images.remove(index)?;
        // Sustained traffic can consume all spare views before the driver
        // goes idle. Only renew the matching image in that case.
        Self::refill(&mut image, eng, growth);
        let mut view = image.views.pop()?;
        let logits = if discarded > 0 {
            rewind(eng, &mut view, longest);
            Arc::from([])
        } else {
            Arc::clone(&image.logits)
        };
        if !image.views.is_empty() {
            self.images.push_back(image);
        }
        Some((view, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_kv_long_admission_boundaries() {
        use model::engine::{ctx_mem_with, KvType, PfAttn};
        let path = std::env::temp_dir().join(format!("oxe-long-admit-{}.gguf", std::process::id()));
        model::testkit::mini_minicpm5_model(&path);
        let g = gguf::Gguf::open(&path).unwrap();
        let mut d = model::desc::ModelDesc::from_header(&g.header).unwrap();
        d.n_head = 32;
        std::fs::remove_file(path).unwrap();
        for ctx in [131072, 262144] {
            for (kv, row) in [
                (KvType::F16, 28672),
                (KvType::KV8, 15232),
                (KvType::K8V4, 11648),
            ] {
                let m = ctx_mem_with(&d, ctx, kv, 28, 4, 4, PfAttn::Tiled);
                assert_eq!(m.kv_per_pos, row);
                let tail = 256 * row;
                let charges = [14 << 30, m.total(8, 12), tail, reserve(ctx)];
                let sum = charges.iter().sum::<usize>();
                assert_eq!(require(Some(sum), &charges), Ok(sum));
                assert!(require(Some(sum - 1), &charges).is_err());
                assert!(require(None, &charges).is_err());
                assert!(require(Some(sum), &[sum, tail]).is_err());
            }
        }
        d.n_head = 48;
        d.n_head_kv = 8;
        for ctx in [131072, 262144] {
            let m = ctx_mem_with(&d, ctx, KvType::K8V4, 44, 4, 4, PfAttn::Tiled);
            assert_eq!(m.kv, 73216 * ctx);
            let charges = [4 << 30, m.total(8, 12), reserve(ctx)];
            assert!(require(Some(32 << 30), &charges).is_ok());
            if ctx == 262144 {
                assert!(require(Some(32 << 30), &[charges.iter().sum(), m.kv]).is_err());
            }
        }
        assert!(require(Some(usize::MAX), &[usize::MAX, 1]).is_err());
    }

    #[test]
    fn cow_pool_budget() {
        assert_eq!(budget(None, 16 << 30), 256 << 20);
        assert_eq!(budget(None, 31 << 30), 512 << 20);
        for v in ["0", "-1", "18446744073709551615"] {
            assert_eq!(budget(Some(v), 0), 0);
        }
    }
}
