//! Immutable copies of evicted sidecar records. Never an IO destination.
//! One writer (the pool owner), no allocations during lookup.
use super::EXPERTS;
use lz4_flex::block::{compress_into_with_table, decompress_into, CompressTable};

const BLOCK: usize = 32 * 1024;
// The small encoder table is 4096 u16s. Allow for the directory, allocation
// rounding and page boundaries as well. No separate decode buffer.
const OVERHEAD: usize = 32 * 1024;
const HUGE: usize = 2 << 20;

// Like server::cow_pool, respect finite parent slices. A missing
// controller or unreadable counter disables the optional vault.
#[cfg(target_os = "macos")]
pub(super) fn cgroup_free() -> Option<u64> {
    None
}
#[cfg(target_os = "linux")]
pub(super) fn cgroup_free() -> Option<u64> {
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let group = groups.lines().find_map(|l| l.strip_prefix("0::/"))?;
    let root = std::path::Path::new("/sys/fs/cgroup");
    let dir = root.join(group);
    let mut free = u64::MAX;
    for parent in dir.ancestors().take_while(|p| p.starts_with(root)) {
        if parent == root && !parent.join("memory.max").exists() {
            break;
        }
        let max = std::fs::read_to_string(parent.join("memory.max")).ok()?;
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

pub(super) fn layer_budget(free: usize, cache: usize, layers: usize) -> usize {
    // Arena::new rounds up to 2 MiB. Only spend the remainder of a uniform
    // quota after the original floor and the service cap have been applied.
    free.saturating_sub(cache).saturating_sub(HUGE) / layers
}

pub(super) struct Vault {
    data: Vec<u8>,
    used: usize,
    index: [(usize, usize); EXPERTS],
    table: CompressTable,
    auto: bool,
    sealed: bool,
}

impl Vault {
    pub(super) fn new(budget: usize, auto: bool) -> Option<Box<Self>> {
        let len = budget.checked_sub(OVERHEAD)?;
        if len < 2 * BLOCK {
            return None;
        }
        let mut data = Vec::new();
        data.try_reserve_exact(len).ok()?;

        Some(Box::new(Self {
            data,
            used: 0,
            index: [(0, 0); EXPERTS],
            table: CompressTable::small(),
            auto,
            sealed: false,
        }))
    }

    pub(super) fn contains(&self, e: usize) -> bool {
        self.index[e].1 != 0
    }

    pub(super) fn accepting(&self, e: usize) -> bool {
        !self.sealed && !self.contains(e)
    }

    // Append only after a complete encode. A failed attempt cannot damage
    // any previously indexed slab. Stop probing high-entropy layers early.
    pub(super) fn save(&mut self, e: usize, src: &[u8]) {
        if !self.accepting(e) {
            return;
        }
        let mut end = self.used;
        for block in src.chunks(BLOCK) {
            // First-touch only the next block of the pre-reserved buffer.
            let need = end + 2 + lz4_flex::block::get_maximum_output_size(block.len());
            if need > self.data.len() {
                self.data.resize(need.min(self.data.capacity()), 0);
            }
            let Some(out) = self.data.get_mut(end + 2..) else {
                self.sealed = true;
                return;
            };
            let Ok(n) = compress_into_with_table(block, out, &mut self.table) else {
                self.sealed = true;
                return;
            };
            if self.auto && n >= block.len() {
                self.sealed = true;
                return;
            }
            // LZ4 worst-case length of a 32 KiB block fits u16.
            self.data[end..end + 2].copy_from_slice(&(n as u16).to_le_bytes());
            end += 2 + n;
        }
        if end - self.used < src.len() {
            self.index[e] = (self.used, end);
            self.used = end;
        }
    }

    pub(super) fn restore(&self, e: usize, dst: &mut [u8]) -> bool {
        let (start, end) = self.index[e];
        let mut bytes = &self.data[start..end];
        for block in dst.chunks_mut(BLOCK) {
            let Some((&[a, b], rest)) = bytes.split_first_chunk::<2>() else {
                return false;
            };
            let n = u16::from_le_bytes([a, b]) as usize;
            let Some((encoded, rest)) = rest.split_at_checked(n) else {
                return false;
            };
            if decompress_into(encoded, block).ok() != Some(block.len()) {
                return false;
            }
            bytes = rest;
        }
        bytes.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_experts::{
        ExpertLayout, IoQueue, LayerGeom, LayerPool, ReqClass, READY, TOP_K, W,
    };
    use std::sync::atomic::Ordering::Release;

    #[test]
    fn bounded_and_lossless() {
        for slack in [0, HUGE, 4 << 20, 70 << 20] {
            let free = (16usize << 30) + slack;
            let b = layer_budget(free, 16 << 30, 40);
            assert!(b == 0 || b * 40 + HUGE <= slack);
        }
        assert!(Vault::new(OVERHEAD, true).is_none());
        let mut v = Vault::new(OVERHEAD + BLOCK * 2, true).unwrap();
        let src: Vec<u8> = (0..1_892_352).map(|i| (i % 251) as u8).collect();
        v.save(0, &src);
        for e in 1..EXPERTS {
            v.save(e, &src);
        }
        assert!(v.sealed && v.used <= v.data.len());
        let mut dst = vec![0; src.len()];
        assert!(v.restore(0, &mut dst));
        assert_eq!(src, dst);
        assert!(!v.restore(255, &mut dst));
        v.index[0].1 -= 1;
        assert!(!v.restore(0, &mut dst));
    }

    // A complete 16-row, top-8 scan sampled without replacement from a
    // Zipf(1) distribution. Use the actual LayerPool and collect its IO batch.
    const SLOT: usize = 192 * 1024;
    const BUDGET: usize = 136 * 1024;
    fn slab(e: usize) -> Vec<u8> {
        let mut b = vec![0; SLOT];
        for (i, x) in b[..64].iter_mut().enumerate() {
            *x = (e * 17 + i * 31) as u8;
        }
        b
    }

    fn moe(b: &[u8], t: usize) -> f32 {
        let dot = |w: &[u8]| {
            w.iter()
                .enumerate()
                .map(|(i, &x)| (x as i8 as f32) * ((i + t + 1) as f32 / 4096.))
                .sum::<f32>()
        };
        let g = dot(&b[..16]);
        (g / (1. + (-g).exp())) * dot(&b[16..32]) * dot(&b[32..64])
    }

    #[expect(clippy::assertions_on_constants, clippy::chunks_exact_to_as_chunks)]
    fn replay(pin: bool, compress: bool) -> (usize, usize, Vec<u32>) {
        let n = 232;
        assert!(40 * BUDGET + HUGE < 40 * SLOT);
        let mut backing = vec![0; n * SLOT];
        let mut p = LayerPool::new(SLOT, n, backing.as_mut_ptr());
        let io = IoQueue::new();
        let g = LayerGeom {
            gate_w: W::Iq3S,
            down_w: W::Iq3S,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 16,
            down_bytes: 32,
            record: 64,
            slot: SLOT,
            base_off: 0,
        };
        let weights: Vec<_> = (0..EXPERTS).map(slab).collect();
        for (e, b) in weights.iter().take(n).enumerate() {
            p.map[e] = e as i32;
            p.owner[e] = e as i32;
            p.state[e].store(READY, Release);
            backing[e * SLOT..][..SLOT].copy_from_slice(b);
        }
        if compress {
            p.vault = Vault::new(BUDGET, true);
        }
        let mut seed = 7u32;
        let mut reads = 0;
        let mut bytes = 0;
        let mut out = Vec::new();
        let mut reqs = Vec::new();
        for stamp in 1..=64 {
            let mut ids: Vec<_> = (0..EXPERTS)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let u = (seed as f64 + 1.) / 4294967297.;
                    (-u.ln() * (i + 1) as f64, i)
                })
                .collect();
            ids.sort_by(|a, b| a.0.total_cmp(&b.0));
            ids.truncate(16 * TOP_K);
            if pin {
                p.protect_verify(stamp, ids.iter().map(|x| x.1));
            }
            for &(_, e) in &ids {
                p.lookup_into(
                    e,
                    stamp,
                    stamp,
                    ReqClass::Demand,
                    false,
                    true,
                    -1,
                    &g,
                    &io,
                    Some(&mut reqs),
                );
            }
            if stamp > 16 {
                reads += reqs.len();
                bytes += reqs.iter().map(|r| r.len as usize).sum::<usize>();
            }
            for r in reqs.drain(..) {
                let e = r.off as usize / SLOT;
                let s = p.map[e] as usize;
                assert_eq!(r.buf, p.slot_ptr(s));
                backing[s * SLOT..][..SLOT].copy_from_slice(&weights[e]);
                p.state[s].store(READY, Release);
            }
            for (t, row) in ids.chunks_exact(TOP_K).enumerate() {
                let mut sum = 0.;
                for (k, &(_, e)) in row.iter().enumerate() {
                    let b = &backing[p.map[e] as usize * SLOT..][..SLOT];
                    assert_eq!(b, weights[e]);
                    sum += moe(b, t) / (k + 1) as f32;
                }
                out.push(sum.to_bits());
            }
        }
        (reads, bytes, out)
    }

    #[test]
    fn zipf_verify() {
        let baseline = replay(false, false);
        let pinned = replay(true, false);
        let vaulted = replay(true, true);
        for r in [&baseline, &pinned, &vaulted] {
            eprintln!("reads={} bytes={}", r.0, r.1);
            assert_eq!(baseline.2, r.2);
        }
        assert!(pinned.0 < baseline.0);
        assert!(vaulted.0 * 10 < baseline.0);
    }
}
