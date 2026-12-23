//! Packed Apple SME2 projections. All entry points check streaming vector
//! length before accessing a panel. Ordinary code stays at the M1 baseline.

unsafe extern "C" {
    fn oxe_sme_exact(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        k: usize,
        n: usize,
        m: usize,
        tmp: *mut f32,
    ) -> i32;
    fn oxe_sme_bfloat(
        a: *const u32,
        b: *const u32,
        c: *mut f32,
        k: usize,
        n: usize,
        m: usize,
    ) -> i32;
}

fn supported() -> bool {
    crate::sme_enabled()
}

/// Keep the HTTP qualification path independent of Metal prefill and the
/// experimental SMOPA backend. This switch only affects ordered FP32 routers.
pub fn routers_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| supported() && std::env::var("OXE_SME2_ROUTERS").as_deref() == Ok("1"))
}

/// Persistent FP32 router panels in the same reduction order as GGML NEON.
pub struct Router {
    panels: Vec<f32>,
    k: usize,
}

fn slot(i: usize, k: usize) -> usize {
    (i % 4) * (k / 4) + i / 4
}

impl Router {
    pub fn pack(w: &[f32], k: usize) -> Option<Self> {
        if k == 0
            || k > 8192
            || !k.is_multiple_of(16)
            || w.is_empty()
            || !w.len().is_multiple_of(k * 16)
            || w.len() > 1024 * 1024
            || !supported()
        {
            return None;
        }
        let mut panels = Vec::new();
        panels.try_reserve_exact(w.len()).ok()?;
        panels.resize(w.len(), 0.);
        for (src, dst) in w.chunks_exact(16 * k).zip(panels.chunks_exact_mut(16 * k)) {
            for (r, row) in src.chunks_exact(k).enumerate() {
                for (i, &x) in row.iter().enumerate() {
                    dst[slot(i, k) * 16 + r] = x;
                }
            }
        }
        Some(Self { panels, k })
    }

    /// Reuse a bounded activation panel and output buffer on each engine worker.
    pub fn with_output<'a>(
        &self,
        start: usize,
        rows: usize,
        x: impl ExactSizeIterator<Item = &'a [f32]>,
        mut write: impl FnMut(usize, &[f32]),
    ) -> bool {
        let m = x.len();
        if !(1..=16).contains(&m) || !(1..=256).contains(&rows) {
            return false;
        }
        let mut xs = [&[][..]; 16];
        for (dst, src) in xs.iter_mut().zip(x) {
            *dst = src;
        }
        thread_local! {
            static WORK: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        WORK.with_borrow_mut(|buf| {
            let needed = 16 * self.k + 256;
            buf.resize(needed + m * rows, 0.);
            let (a, out) = buf.split_at_mut(needed);
            if !self.project(start, rows, &xs[..m], out, a) {
                return false;
            }
            for (lane, row) in out.chunks_exact(rows).enumerate() {
                write(lane, row);
            }
            true
        })
    }

    fn project(
        &self,
        start: usize,
        rows: usize,
        x: &[&[f32]],
        out: &mut [f32],
        a: &mut [f32],
    ) -> bool {
        let k = self.k;
        let m = x.len();
        if !(1..=16).contains(&m)
            || rows == 0
            || !start.is_multiple_of(16)
            || !rows.is_multiple_of(16)
            || start > self.panels.len() / k
            || rows > self.panels.len() / k - start
            || out.len() < m * rows
            || a.len() < 16 * k + 256
        {
            return false;
        }
        let (a, tmp) = a.split_at_mut(16 * k);
        for (lane, x) in x.iter().enumerate() {
            if x.len() != k {
                return false;
            }
            if m == 1 {
                break;
            }
            for (i, &v) in x.iter().enumerate() {
                a[slot(i, k) * 16 + lane] = v;
            }
        }
        // SAFETY: complete panels, bounded K and nonzero tile counts above.
        // Only the m active output rows and one scratch tile are written.
        unsafe {
            oxe_sme_exact(
                if m == 1 { x[0].as_ptr() } else { a.as_ptr() },
                self.panels[start * k..].as_ptr(),
                out.as_mut_ptr(),
                k,
                rows / 16,
                m,
                tmp.as_mut_ptr(),
            ) != 0
        }
    }
}

/// Draft-only paired BF16 panels. FP32 inputs are rounded before BFMOPA,
/// so this representation must never be used for verified target logits.
pub struct Bfloat {
    panels: Vec<u32>,
    k: usize,
}

impl Bfloat {
    pub fn pack(w: &[u16], k: usize) -> Option<Self> {
        if k == 0
            || k > 16384
            || !k.is_multiple_of(2)
            || w.is_empty()
            || !w.len().is_multiple_of(k * 16)
            || w.len() / k > 16384
            || w.len() > 64 * 1024 * 1024
            || !supported()
        {
            return None;
        }
        let mut panels = Vec::new();
        panels.try_reserve_exact(w.len() / 2).ok()?;
        panels.resize(w.len() / 2, 0);
        for (src, dst) in w.chunks_exact(16 * k).zip(panels.chunks_exact_mut(8 * k)) {
            for (r, row) in src.chunks_exact(k).enumerate() {
                for (i, pair) in row.as_chunks::<2>().0.iter().enumerate() {
                    dst[i * 16 + r] = u32::from(pair[0]) | (u32::from(pair[1]) << 16);
                }
            }
        }
        Some(Self { panels, k })
    }

    /// Compute only this worker's rows. For a partial panel, copy the
    /// requested columns from a complete tile. Never write a peer's rows.
    pub fn apply(
        &self,
        rows: std::ops::Range<usize>,
        x: &[f32],
        mut write: impl FnMut(usize, &[f32]),
    ) {
        let k = self.k;
        let m = x.len() / k;
        assert!(x.len().is_multiple_of(k) && (1..=16).contains(&m));
        assert!(rows.start < rows.end && rows.end <= self.panels.len() * 2 / k);
        let start = rows.start / 16 * 16;
        let width = rows.end.next_multiple_of(16) - start;
        let offset = rows.start - start;
        let mut out = vec![0.; width * m];
        if !self.project(start, width, x, &mut out) {
            // Width mismatch at execution time. Recover a single row at a
            // time for the original NEON BF16 x F32 dot product.
            let mut w = vec![0u16; k];
            for r in rows.clone() {
                for (i, pair) in w.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let bits = self.panels[r / 16 * 8 * k + i * 16 + r % 16];
                    pair[0] = bits as u16;
                    pair[1] = (bits >> 16) as u16;
                }
                for (t, a) in x.chunks_exact(k).enumerate() {
                    out[t * width + r - start] = crate::ops::dot_bf16_f32(&w, a);
                }
            }
        }
        for (t, y) in out.chunks_exact(width).enumerate() {
            write(t, &y[offset..offset + rows.len()]);
        }
    }

    fn project(&self, start: usize, rows: usize, x: &[f32], out: &mut [f32]) -> bool {
        let k = self.k;
        let m = x.len() / k;
        if !(1..=16).contains(&m)
            || !x.len().is_multiple_of(k)
            || rows == 0
            || !start.is_multiple_of(16)
            || !rows.is_multiple_of(16)
            || start > self.panels.len() * 2 / k
            || rows > self.panels.len() * 2 / k - start
            || out.len() < m * rows
        {
            return false;
        }
        let mut a = vec![0; 8 * k];
        for (lane, x) in x.chunks_exact(k).enumerate() {
            for (i, pair) in x.as_chunks::<2>().0.iter().enumerate() {
                let round = |x: f32| {
                    let b = x.to_bits();
                    b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16
                };
                a[i * 16 + lane] = round(pair[0]) | (round(pair[1]) << 16);
            }
        }
        // SAFETY: 16 packed activation lanes, whole 16-column tiles, m output rows.
        unsafe {
            oxe_sme_bfloat(
                a.as_ptr(),
                self.panels[start * k / 2..].as_ptr(),
                out.as_mut_ptr(),
                k / 2,
                rows / 16,
                m,
            ) != 0
        }
    }
}

// Private Qwen4 graph bridge. Its loader and fused op both check the concrete
// shape. The model owns each handle until all graphs have been destroyed.
#[no_mangle]
unsafe extern "C" fn oxe_router_pack(w: *const f32) -> *mut Router {
    if w.is_null() || !w.is_aligned() || !routers_enabled() {
        return std::ptr::null_mut();
    }
    // SAFETY: graph loader supplied one contiguous FP32 [256,2048] tensor.
    Router::pack(unsafe { std::slice::from_raw_parts(w, 256 * 2048) }, 2048)
        .map_or(std::ptr::null_mut(), |p| Box::into_raw(Box::new(p)))
}

#[no_mangle]
unsafe extern "C" fn oxe_router_free(handle: *mut Router) {
    // SAFETY: C++ unique_ptr invokes this exactly once for a non-null handle.
    drop(unsafe { Box::from_raw(handle) });
}

#[no_mangle]
unsafe extern "C" fn oxe_router_run(
    handle: *const Router,
    x: *const f32,
    y: *mut f32,
    m: usize,
    lo: usize,
    hi: usize,
) -> bool {
    if lo >= hi
        || hi > 256
        || !lo.is_multiple_of(16)
        || !hi.is_multiple_of(16)
        || handle.is_null()
        || !(1..=25).contains(&m)
        || x.is_null()
        || y.is_null()
        || !x.is_aligned()
        || !y.is_aligned()
    {
        return false;
    }
    // SAFETY: the model retains the panel and m complete input rows until
    // the barrier. Never form a mutable slice spanning another worker's logits.
    let panel = unsafe { &*handle };
    let x = unsafe { std::slice::from_raw_parts(x, m * 2048) };
    x.chunks(16 * 2048).enumerate().all(|(batch, inputs)| {
        panel.with_output(
            lo,
            hi - lo,
            inputs
                .as_chunks::<2048>()
                .0
                .iter()
                .map(<[f32; 2048]>::as_slice),
            |lane, row| {
                let offset = (batch * 16 + lane) * 256 + lo;
                // SAFETY: fuse_split assigns disjoint [lo, hi) intervals, each
                // within one of the m writable rows. Scratch is thread-local.
                unsafe {
                    y.add(offset)
                        .copy_from_nonoverlapping(row.as_ptr(), row.len())
                };
            },
        )
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn router_matches_neon() {
        if !supported() {
            return;
        }
        for k in [16, 2048, 2560] {
            let mut s = 73u32;
            let mut data = |n| {
                (0..n)
                    .map(|_| {
                        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                        (s as i32 as f32) * 1.3e-9
                    })
                    .collect::<Vec<_>>()
            };
            let w = data(48 * k);
            let p = Router::pack(&w, k).unwrap();
            let x = data(16 * k);
            let xs = x.chunks_exact(k).collect::<Vec<_>>();
            let mut a = vec![0.; 16 * k + 256];
            let mut y = vec![0.; 16 * 32];
            for m in 1..=16 {
                assert!(p.project(16, 32, &xs[..m], &mut y, &mut a));
                for (lane, row) in xs[..m].iter().enumerate() {
                    for (j, r) in w[16 * k..].chunks_exact(k).enumerate() {
                        assert_eq!(
                            y[lane * 32 + j].to_bits(),
                            crate::ops::dot_f32(row, r).to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn qwen_router_tail_matches_neon() {
        if !supported() {
            return;
        }
        let mut seed = 57u32;
        let mut data = |n| {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed as i32 as f32 * 1.3e-9
                })
                .collect::<Vec<_>>()
        };
        let w = data(256 * 2048);
        let panel = Router::pack(&w, 2048).unwrap();
        let x = data(25 * 2048);
        let mut y = vec![f32::INFINITY; 25 * 256 + 1];
        for m in 1..=25 {
            y.fill(f32::INFINITY);
            for i in 0..5 {
                let lo = i * 16 / 5 * 16;
                let hi = (i + 1) * 16 / 5 * 16;
                // SAFETY: both buffers span all m rows and the panels are disjoint.
                assert!(unsafe { oxe_router_run(&panel, x.as_ptr(), y.as_mut_ptr(), m, lo, hi) });
                if hi < 256 {
                    assert_eq!(y[hi], f32::INFINITY);
                }
            }
            assert_eq!(y[m * 256], f32::INFINITY);
            for (lane, input) in x.as_chunks::<2048>().0.iter().take(m).enumerate() {
                for (r, weight) in w.as_chunks::<2048>().0.iter().enumerate() {
                    assert_eq!(
                        y[lane * 256 + r].to_bits(),
                        crate::ops::dot_f32(input, weight).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn paired_bfloat_is_draft_only() {
        if !supported() {
            return;
        }
        let w = vec![0x3f80u16; 32 * 32];
        let p = Bfloat::pack(&w, 32).unwrap();
        let mut out = vec![0.; 32 * 16];
        for m in 1..=16 {
            let x: Vec<_> = (0..m * 32).map(|i| (i % 7) as f32).collect();
            assert!(p.project(0, 32, &x, &mut out));
            for (lane, row) in x.as_chunks::<32>().0.iter().enumerate() {
                let dot = crate::ops::dot_bf16_f32(&w[..32], row);
                assert!(out[lane * 32..lane * 32 + 32].iter().all(|&v| v == dot));
            }
        }
        let x = vec![1.001; 32];
        assert!(p.project(0, 16, &x, &mut out));
        assert_ne!(out[0], crate::ops::dot_bf16_f32(&w[..32], &x));
    }
    #[test]
    fn bfloat_odd_worker_split() {
        if !supported() {
            return;
        }
        let weights: Vec<_> = (0..48 * 32)
            .map(|i| (((i % 11) as f32).to_bits() >> 16) as u16)
            .collect();
        let panel = Bfloat::pack(&weights, 32).unwrap();
        let x: Vec<_> = (0..16 * 32).map(|i| (i % 5) as f32).collect();
        let mut seen = 0;
        panel.apply(9..39, &x, |t, out| {
            assert_eq!(out.len(), 30);
            assert_eq!(seen, t);
            seen += 1;
            for (j, &value) in out.iter().enumerate() {
                let off = (9 + j) * 32;
                assert_eq!(
                    value,
                    crate::ops::dot_bf16_f32(&weights[off..off + 32], &x[t * 32..t * 32 + 32])
                );
            }
        });
        assert_eq!(seen, 16);
    }

    #[test]
    fn rejects_partial_panels() {
        assert!(Router::pack(&[1.; 16], 0).is_none());
        assert!(Router::pack(&[1.; 255], 16).is_none());
        assert!(Bfloat::pack(&[1; 16], usize::MAX).is_none());
    }
}
