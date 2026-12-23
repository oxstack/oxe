//! Chained prompt keys. Digest equality is a filter, not authorization to share KV.
use std::sync::{mpsc, Arc, OnceLock};
pub const BLOCK: usize = 64;
pub type Digest = [u8; 32];

/// Each full zero block reuses the encoded zero payload. Never elide a
/// transition: even a run of padding changes every subsequent prefix key.
#[derive(Debug)]
pub struct Digests {
    blocks: Vec<Digest>,
    len: usize,
}
impl Digests {
    pub fn compute(tokens: &[u32]) -> Self {
        let mut prev = *blake3::hash(b"oxe/prompt/le32/64/v1").as_bytes();
        let mut blocks = Vec::with_capacity(tokens.len().div_ceil(BLOCK));
        let mut input = [0u8; 33 + 4 * BLOCK];
        let mut zero = false;
        for chunk in tokens.chunks(BLOCK) {
            input[..32].copy_from_slice(&prev);
            input[32] = chunk.len() as u8;
            let null = chunk.iter().all(|&t| t == 0);
            if !(null && zero) {
                for (dst, t) in input[33..].as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                    dst.copy_from_slice(&t.to_le_bytes());
                }
            }
            zero = null;
            prev = *blake3::hash(&input[..33 + 4 * chunk.len()]).as_bytes();
            blocks.push(prev);
        }
        Self {
            blocks,
            len: tokens.len(),
        }
    }
    pub fn at(&self, n: usize) -> Option<Digest> {
        if n == 0 || n > self.len || (n != self.len && !n.is_multiple_of(BLOCK)) {
            return None;
        }
        self.blocks.get((n - 1) / BLOCK).copied()
    }
    /// Binary search over chained full blocks, excluding the partial tail.
    pub fn common(&self, other: &Self) -> usize {
        let mut lo = 0;
        let mut hi = self.len.min(other.len) / BLOCK;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if self.blocks[mid - 1] == other.blocks[mid - 1] {
                lo = mid
            } else {
                hi = mid - 1
            }
        }
        lo * BLOCK
    }
}
pub type Ticket = Arc<OnceLock<Digests>>;
type Job = (Arc<[u32]>, Ticket);
pub struct PrefixHasher(mpsc::SyncSender<Job>);
impl PrefixHasher {
    pub fn new() -> std::io::Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<Job>(8);
        std::thread::Builder::new()
            .name("prefix-hash".into())
            .spawn(move || {
                for (tokens, out) in rx {
                    if Arc::strong_count(&out) > 1 {
                        let _ = out.set(Digests::compute(&tokens));
                    }
                }
            })?;
        Ok(Self(tx))
    }
    /// Submit on ingress. Saturation declines the optimization without waiting.
    pub fn submit(&self, tokens: Arc<[u32]>) -> Option<Ticket> {
        let result = Ticket::default();
        self.0.try_send((tokens, result.clone())).ok()?;
        Some(result)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lengths_and_runs() {
        let d = Digests::compute(&[0; 193]);
        for n in [64, 128, 192, 193] {
            assert_eq!(d.at(n), Digests::compute(&vec![0; n]).at(n));
        }
        assert_ne!(d.at(193), Digests::compute(&[0; 256]).at(256));
        assert_ne!(d.at(64), d.at(128));
        assert_eq!(d.at(63), None);
    }
    #[test]
    fn divergence() {
        let mut t = vec![7; 513];
        let base = Digests::compute(&t);
        for i in 0..t.len() {
            t[i] = 8;
            assert_eq!(base.common(&Digests::compute(&t)), i / BLOCK * BLOCK);
            t[i] = 7;
        }
    }
    #[test]
    fn lookup_75k() {
        use std::{hint::black_box, time::Instant};
        let worker = PrefixHasher::new().unwrap();
        let tokens: Arc<[u32]> = (0..75000).collect();
        let start = Instant::now();
        let ticket = worker.submit(tokens.clone()).unwrap();
        while ticket.get().is_none() {
            assert!(start.elapsed().as_secs() < 10);
            std::thread::yield_now();
        }
        let background = start.elapsed();
        let other = Digests::compute(&tokens);
        let mut samples = Vec::new();
        for _ in 0..10000 {
            let now = Instant::now();
            let d = black_box(&ticket).get().unwrap();
            let n = d.common(black_box(&other));
            black_box(d.at(n));
            samples.push(now.elapsed());
            assert_eq!(n, 74944);
        }
        samples.sort();
        eprintln!(
            "75k background {background:?}, ready lookup p50 {:?}, p99 {:?}",
            samples[5000], samples[9900]
        );
        assert!(samples[9900].as_micros() < 500);
    }
}
