//! Exact output projection. The smallest addressable unit of the production
//! GEMV is an interleaved panel (4 or 8 rows). Coalesce overlapping panels.
use super::*;

pub(super) fn panels(
    ids: &[u32],
    group: usize,
    rows: Range<usize>,
) -> impl Iterator<Item = Range<usize>> + '_ {
    let mut ids = ids[ids.partition_point(|&i| (i as usize) < rows.start)..]
        .iter()
        .map(|&i| i as usize)
        .take_while(move |&i| i < rows.end)
        .peekable();
    std::iter::from_fn(move || {
        let start = ids.next()? / group * group;
        let mut end = start + group;
        while let Some(&i) = ids.peek() {
            if i >= end + group {
                break;
            }
            end = (i / group + 1) * group;
            ids.next();
        }
        Some(start..end)
    })
}

impl Engine<'_> {
    /// Scope a projection to one synchronous forward. Empty lane lists
    /// represent forced spans, whose output is never read.
    pub fn with_head_rows<T>(&mut self, lanes: &[Vec<u32>], f: impl FnOnce(&Self) -> T) -> T {
        assert!(self.cfg.logits && lanes.len() <= self.verify_lanes() && lanes.len() <= 16);
        for ids in lanes {
            assert!(
                ids.len() <= 2048
                    && ids.windows(2).all(|p| p[0] < p[1])
                    && ids
                        .last()
                        .is_none_or(|&i| (i as usize) < self.plan.desc.n_vocab)
            );
        }
        self.head_rows = lanes.to_vec();
        let result = f(self);
        self.head_rows.clear();
        result
    }
}

#[test]
fn restricted_head_panels() {
    let ids = [0, 1, 3, 15, 17, 18, 32, 61, 62, 63];
    for g in [1, 4, 8] {
        let ranges: Vec<_> = (0..4)
            .flat_map(|i| panels(&ids, g, i * 16..i * 16 + 16))
            .collect();
        for i in 0..64 {
            let needed = ids.iter().any(|&id| id as usize / g == i / g);
            assert_eq!(
                ranges.iter().filter(|r| r.contains(&i)).count(),
                usize::from(needed)
            );
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
fn compare(q: QType, k: usize, rows: usize, bench: bool) {
    use kernels_sys::{gemv, quantize_act, repack};
    let stride = k / q.qk() * q.block_bytes();
    let mut w = vec![0u8; rows * stride];
    let chunk = rows.min(1024);
    let mut raw = vec![0u8; chunk * stride];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = ((i * 37 + i / 17) % 251) as u8;
    }
    for b in raw.chunks_exact_mut(q.block_bytes()) {
        let offset = if q == QType::Q6K { 208 } else { 0 };
        b[offset..offset + 2].copy_from_slice(&0x2400u16.to_le_bytes());
        if q == QType::Q4K {
            b[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
        }
    }
    raw.copy_within(0..stride, stride);
    for bytes in w.chunks_mut(chunk * stride) {
        repack(q, &raw[..bytes.len()], bytes, bytes.len() / stride, k);
    }
    let x: Vec<_> = (0..k).map(|i| (i % 71) as f32 - 35.).collect();
    let mut a = vec![0; q.act().bytes(k)];
    quantize_act(q.act(), &x, &mut a);
    let mut full = vec![0.; rows];
    let mut sparse = vec![0.; rows];
    let measure = |run: &mut dyn FnMut()| {
        if bench {
            run();
        }
        let mut samples: Vec<_> = (0..if bench { 5 } else { 1 })
            .map(|_| {
                let start = std::time::Instant::now();
                run();
                start.elapsed()
            })
            .collect();
        samples.sort_unstable();
        samples[samples.len() / 2]
    };
    let elapsed = measure(&mut || gemv(q, k, &mut full, &w, &a));
    assert_eq!(full[0].to_bits(), full[1].to_bits());
    assert!(full.iter().all(|v| v.is_finite()));
    for n in [2, 16, 64, 256, 1024] {
        let ids: Vec<_> = (0..n).map(|i| (i * (rows - 1) / (n - 1)) as u32).collect();
        let mut bytes = 0;
        let dt = measure(&mut || {
            bytes = 0;
            for r in panels(&ids, q.nr(), 0..rows) {
                bytes += r.len() * stride;
                gemv(
                    q,
                    k,
                    &mut sparse[r.clone()],
                    &w[r.start * stride..r.end * stride],
                    &a,
                );
            }
        });
        for &id in &ids {
            assert_eq!(full[id as usize].to_bits(), sparse[id as usize].to_bits());
        }
        if bench {
            eprintln!(
                "{q:?} rows={rows} n={n} full_ns={} restricted_ns={} saved={}",
                elapsed.as_nanos(),
                dt.as_nanos(),
                w.len() - bytes
            );
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
#[test]
fn restricted_head_gemv_bits() {
    for q in [QType::Q4K, QType::Q6K, QType::Q8_0] {
        compare(q, 2048, 1024, false);
    }
}
#[cfg(all(test, target_arch = "aarch64"))]
#[test]
#[ignore = "large synthetic production GEMV"]
fn restricted_head_bench() {
    for n in [130560, 248320] {
        compare(QType::Q6K, 2048, n, true);
    }
}
