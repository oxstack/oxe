//! One bounded queue per resident engine. The existing worker that owns
//! a tile submits it while its peers continue their normal CPU schedule.
use crate::weights::{Layout, WeightRef};
use kernels_sys::{QType, Q8K_BLOCK_BYTES};
use oxe_gpu::{Mixed, BLOCK_LIMIT, LANE_LIMIT, ROW_LIMIT};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Site {
    Expert,
    Head,
    Dense,
}

trait DotQueue: Send {
    fn dots(
        &mut self,
        q4: bool,
        rows: usize,
        nb: usize,
        weights: &[u8],
        acts: &[&[u8]],
    ) -> Result<&[i32], String>;
}

impl DotQueue for Mixed {
    fn dots(
        &mut self,
        q4: bool,
        rows: usize,
        nb: usize,
        weights: &[u8],
        acts: &[&[u8]],
    ) -> Result<&[i32], String> {
        Mixed::dots(self, q4, rows, nb, weights, acts)
    }
}

struct Device {
    queue: Box<dyn DotQueue>,
    checked: [u16; 6],
    audit: bool,
}

impl Device {
    fn open() -> Option<Self> {
        crate::triple::headroom()?;
        #[cfg(feature = "npu-device")]
        let dma = oxn::shared_memory::SharedAllocator::open(oxe_gpu::X_BYTES)
            .and_then(|pool| pool.allocate(oxe_gpu::X_BYTES))
            .ok();
        #[cfg(not(feature = "npu-device"))]
        let dma = None;
        let mut imported = dma.is_some();
        let queue = Mixed::open(dma)
            .or_else(|e| {
                if !imported {
                    return Err(e);
                }
                imported = false;
                Mixed::open(None)
            })
            .map_err(|e| eprintln!("hyperdrive disabled: {e}"))
            .ok()?;
        eprintln!("hyperdrive mixed activation_dma={imported}");
        Some(Self {
            queue: Box::new(queue),
            checked: [0; 6],
            audit: std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1"),
        })
    }
}

pub(crate) struct Target {
    pub enabled: bool,
    device: OnceLock<Mutex<Option<Device>>>,
}

fn tile(rows: usize, lanes: usize, k: usize) -> usize {
    if !(8..=LANE_LIMIT).contains(&lanes)
        || !(256..=BLOCK_LIMIT * 256).contains(&k)
        || !k.is_multiple_of(256)
        || !rows.is_multiple_of(8)
    {
        return 0;
    }
    rows.min(ROW_LIMIT)
}

impl Target {
    pub fn new() -> Self {
        Self {
            enabled: crate::triple::target_enabled() && kernels_sys::split_quant_supported(),
            device: OnceLock::new(),
        }
    }

    /// Returns the prefix produced, zero on any failure. Callers retain
    /// ownership of all output rows until the ordinary phase barrier.
    /// SAFETY: w belongs to the live arena, each activation has k/256
    /// Q8_K blocks, outputs are disjoint and writable for the row range.
    pub unsafe fn run(
        &self,
        site: Site,
        w: &WeightRef,
        expert: usize,
        range: std::ops::Range<usize>,
        acts: &[*const u8],
        outs: &[*mut f32],
    ) -> usize {
        let rows = tile(range.len(), acts.len(), w.k);
        if !self.enabled
            || rows == 0
            || !range.start.is_multiple_of(8)
            || range.end > w.rows
            || expert >= w.n_expert
            || outs.len() != acts.len()
        {
            return 0;
        }
        let q4 = match w.layout {
            Layout::Packed(QType::Q4K) if !matches!(site, Site::Dense) => true,
            Layout::Packed(QType::Q6K) => false,
            _ => return 0,
        };
        let nb = w.k / 256;
        let stride = nb * if q4 { 144 } else { 210 };
        if w.rows.checked_mul(stride) != Some(w.expert_bytes()) {
            return 0;
        }
        self.dispatch(
            site,
            q4,
            rows,
            nb,
            w.rows_ptr(expert, range.start),
            acts,
            outs,
        )
    }

    // Caller has checked the packed group boundaries and lane count.
    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch(
        &self,
        site: Site,
        q4: bool,
        rows: usize,
        nb: usize,
        wp: *const u8,
        acts: &[*const u8],
        outs: &[*mut f32],
    ) -> usize {
        let stride = nb * if q4 { 144 } else { 210 };
        let Ok(mut slot) = self
            .device
            .get_or_init(|| Mutex::new(Device::open()))
            .try_lock()
        else {
            return 0;
        };
        let Some(dev) = slot.as_mut() else {
            return 0;
        };
        // SAFETY: bounded aligned groups in a checked packed arena, immutable
        // activations remain owned by this worker until dispatch completes.
        let weights = std::slice::from_raw_parts(wp, rows * stride);
        let mut xs: [&[u8]; LANE_LIMIT] = [&[]; LANE_LIMIT];
        for (x, &p) in xs.iter_mut().zip(acts) {
            *x = std::slice::from_raw_parts(p, nb * Q8K_BLOCK_BYTES);
        }
        let xs = &xs[..acts.len()];
        let dots = match dev.queue.dots(q4, rows, nb, weights, xs) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("hyperdrive dispatch failed: {e}");
                *slot = None;
                return 0;
            }
        };
        let mut result = vec![0.; rows * acts.len()];
        if !finish(q4, rows, nb, weights, xs, dots, &mut result) {
            return 0;
        }
        let index = site as usize * 2 + q4 as usize;
        let bit = 1u16 << (acts.len() - 1);
        if dev.checked[index] & bit == 0 || dev.audit {
            let mut reference = vec![0.; result.len()];
            let mut dst = [std::ptr::null_mut(); LANE_LIMIT];
            for (d, r) in dst.iter_mut().zip(reference.chunks_exact_mut(rows)) {
                *d = r.as_mut_ptr();
            }
            let dst = &dst[..acts.len()];
            // SAFETY: same checked row range, private reference scratch.
            let ok = if q4 {
                kernels_sys::gemv_q4k_lanes_raw(nb * 256, dst, wp, acts, rows)
            } else {
                kernels_sys::gemv_q6k_lanes_raw(nb * 256, dst, wp, acts, rows)
            };
            if !ok || !exact(&result, &reference) {
                eprintln!("hyperdrive parity failure {site:?}");
                *slot = None;
                return 0;
            }
            if dev.checked[index] & bit == 0 {
                eprintln!(
                    "hyperdrive verified {site:?} {:?} rows={rows} lanes={}",
                    if q4 { QType::Q4K } else { QType::Q6K },
                    acts.len()
                );
                dev.checked[index] |= bit;
            }
        }
        for (&out, src) in outs.iter().zip(result.chunks_exact(rows)) {
            std::ptr::copy_nonoverlapping(src.as_ptr(), out, rows);
        }
        rows
    }
}

/// Qwen4 owns a disjoint row tile and can also submit short decode lanes.
pub struct QwenTarget(Target);

impl QwenTarget {
    pub fn open() -> Option<Self> {
        let target = Target::new();
        if !target.enabled {
            return None;
        }
        // Open before publishing to workers. A racing tile must never
        // block behind driver initialization on the HMX overlap path.
        let device = Device::open()?;
        target.device.get_or_init(|| Mutex::new(Some(device)));
        Some(Self(target))
    }

    /// Returns false if the caller must recompute the entire tile on CPU.
    /// # Safety
    /// `weights` covers rows packed 8x8 K=2048 weights of the indicated type.
    /// Each input has eight Q8_K blocks. Outputs are exclusive, disjoint
    /// arrays of at least rows floats until the call and any retry finish.
    pub unsafe fn project(
        &self,
        head: bool,
        ty: QType,
        rows: usize,
        weights: *const u8,
        acts: &[*const u8],
        outs: &[*mut f32],
    ) -> bool {
        if !self.0.enabled
            || rows == 0
            || rows > ROW_LIMIT
            || !rows.is_multiple_of(8)
            || acts.is_empty()
            || acts.len() != outs.len()
            || weights.is_null()
            || acts.iter().any(|p| p.is_null())
            || outs.iter().any(|p| p.is_null())
        {
            return false;
        }
        let q4 = match ty {
            QType::Q4K => true,
            QType::Q6K => false,
            _ => return false,
        };
        let site = if head { Site::Head } else { Site::Expert };
        acts.chunks(LANE_LIMIT)
            .zip(outs.chunks(LANE_LIMIT))
            .all(|(x, y)| {
                // SAFETY: checked complete groups, disjoint lanes per caller.
                unsafe { self.0.dispatch(site, q4, rows, 8, weights, x, y) == rows }
            })
    }
}

fn exact(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

// Keep ARM's order (oxe_vl_q{4,6}k.inc). Q4_K has eight fused
// scale terms and a non-fused subtract. Q6_K has one non-fused add.
fn finish(
    q4: bool,
    rows: usize,
    nb: usize,
    w: &[u8],
    xs: &[&[u8]],
    dots: &[i32],
    out: &mut [f32],
) -> bool {
    let width = if q4 { 9 } else { 1 };
    let group = if q4 { 1152 } else { 1680 };
    // Decode each packed group's scales once across all activation lanes.
    // Keep the original order of FP32 operations within each output.
    for base in (0..rows).step_by(8) {
        let mut scales = [[0.; 8]; BLOCK_LIMIT];
        let mut mins = [[0.; 8]; BLOCK_LIMIT];
        for b in 0..nb {
            let off = (base / 8 * nb + b) * group;
            let half = |o: usize| oxn::tiles::half_to_f32(u16::from_le_bytes([w[o], w[o + 1]]));
            for r in 0..8 {
                scales[b][r] = half(off + 2 * r);
                if q4 {
                    mins[b][r] = half(off + 16 + 2 * r);
                }
            }
        }
        for (lane, x) in xs.iter().enumerate() {
            let start = lane * rows + base;
            let mut sums = [0f32; 8];
            for b in 0..nb {
                let a = b * Q8K_BLOCK_BYTES;
                let dx = f32::from_le_bytes(x[a..a + 4].try_into().unwrap());
                for r in 0..8 {
                    let scale = scales[b][r] * dx;
                    let d = &dots[((start + r) * nb + b) * width..];
                    if q4 {
                        for &v in &d[..8] {
                            sums[r] = scale.mul_add(v as f32, sums[r]);
                        }
                        sums[r] -= d[8] as f32 * (mins[b][r] * dx);
                    } else {
                        sums[r] += d[0] as f32 * scale;
                    }
                }
            }
            if !sums.iter().all(|v| v.is_finite()) {
                return false;
            }
            out[start..start + 8].copy_from_slice(&sums);
        }
    }
    true
}

// Unweave complete groups only. Q6_K never reads the Q8_K bsums.
fn unpack_dense(src: &[u8], dst: &mut [u8], nb: usize) {
    for (lane, row) in dst.chunks_exact_mut(nb * 292).enumerate() {
        for (b, block) in row.as_chunks_mut::<292>().0.iter_mut().enumerate() {
            let input = &src[(lane / 4 * nb + b) * 4 * 292..];
            let r = lane % 4;
            block[..4].copy_from_slice(&input[4 * r..4 * r + 4]);
            for (j, group) in block[4..260].as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let off = 16 + 32 * j + 8 * r;
                group.copy_from_slice(&input[off..off + 8]);
            }
        }
    }
}

impl Target {
    /// SAFETY: full/4 interleaved Q8_K groups, output columns owned by caller.
    pub unsafe fn dense(
        &self,
        w: &WeightRef,
        full: usize,
        cols: usize,
        act: *const u8,
        out: *mut f32,
        os: usize,
    ) -> usize {
        let lanes = full.min(LANE_LIMIT);
        if w.layout != Layout::Packed(QType::Q6K)
            || tile(cols, lanes, w.k) == 0
            || cols > ROW_LIMIT
            || act.is_null()
        {
            return 0;
        }
        let rb = w.k / 256 * 292;
        let mut input = vec![0; rb * lanes];
        unpack_dense(
            std::slice::from_raw_parts(act, input.len()),
            &mut input,
            w.k / 256,
        );
        let mut acts = [std::ptr::null(); LANE_LIMIT];
        let mut outs = [std::ptr::null_mut(); LANE_LIMIT];
        for (i, row) in input.chunks_exact(rb).enumerate() {
            acts[i] = row.as_ptr();
            outs[i] = out.add(i * os);
        }
        if self.run(Site::Dense, w, 0, 0..cols, &acts[..lanes], &outs[..lanes]) == cols {
            lanes
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "requires live mixed-dot Vulkan and twelve ARM cores"]
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn live_mixed_tiles() {
        use std::time::Instant;
        const N: usize = 384;
        const PART: usize = N / 12;
        const REPS: usize = 64;
        let mut gpu = Mixed::open(None).unwrap();
        let mut seed = 123456789u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        };
        for (q, bytes) in [(QType::Q4K, 144), (QType::Q6K, 210)] {
            let q4 = q == QType::Q4K;
            for nb in [4, 8] {
                let mut w = vec![0; N * nb * bytes];
                w.fill_with(&mut random);
                for block in w.chunks_exact_mut(8 * bytes) {
                    for i in 0..if q4 { 16 } else { 8 } {
                        block[2 * i + 1] = 0x20 + random() % 20;
                    }
                }
                let mut input = vec![0; 16 * nb * 292];
                for row in input.chunks_exact_mut(nb * 292) {
                    let x: Vec<_> = (0..256 * nb)
                        .map(|_| (random() as i8 as f32) / 17.)
                        .collect();
                    kernels_sys::quantize_act(q.act(), &x, row);
                }
                for m in [1, 8, 16] {
                    let xs: Vec<_> = input.chunks_exact(nb * 292).take(m).collect();
                    let mut got = vec![0.; N * m];
                    let mut run = || {
                        let dots = gpu.dots(q4, N, nb, &w, &xs).unwrap();
                        assert!(finish(q4, N, nb, &w, &xs, dots, &mut got));
                    };
                    run();
                    let start = Instant::now();
                    for _ in 0..REPS {
                        run();
                    }
                    let device = start.elapsed();
                    let mut cpu = vec![0.; N * m];
                    let gate = &std::sync::Barrier::new(13);
                    let elapsed = std::thread::scope(|scope| {
                        for (weights, out) in w
                            .chunks_exact(PART * nb * bytes)
                            .zip(cpu.chunks_exact_mut(m * PART))
                        {
                            let xs = &xs;
                            scope.spawn(move || {
                                let acts: Vec<_> = xs.iter().map(|a| a.as_ptr()).collect();
                                let ptrs: Vec<_> =
                                    out.chunks_exact_mut(PART).map(|a| a.as_mut_ptr()).collect();
                                let gemv = || {
                                    // SAFETY: complete packed groups, full Q8_K inputs and
                                    // PART writable disjoint floats per lane and worker.
                                    unsafe {
                                        kernels_sys::gemv_lanes_raw(
                                            q,
                                            256 * nb,
                                            &ptrs,
                                            weights.as_ptr(),
                                            &acts,
                                            PART,
                                        )
                                    }
                                };
                                let mut ok = gemv();
                                gate.wait();
                                gate.wait();
                                for _ in 0..REPS {
                                    ok &= gemv();
                                }
                                gate.wait();
                                assert!(ok);
                            });
                        }
                        gate.wait();
                        let start = Instant::now();
                        gate.wait();
                        gate.wait();
                        start.elapsed()
                    });
                    for (i, part) in cpu.chunks_exact(PART).enumerate() {
                        let offset = i % m * N + i / m * PART;
                        assert!(
                            exact(part, &got[offset..offset + PART]),
                            "{q:?} nb={nb} m={m} part={i}"
                        );
                    }
                    let us = |d: std::time::Duration| d.as_secs_f64() * 1e6 / REPS as f64;
                    eprintln!(
                        "{q:?} k={} m={m} cpu_us={:.2} gpu_us={:.2}",
                        nb * 256,
                        us(elapsed),
                        us(device)
                    );
                }
            }
        }
    }

    // The same scalar decoder is checked against the device's SPIR-V.
    include!("../../gpu/src/oracle.rs");

    struct Mock {
        live: Arc<()>,
        data: Vec<i32>,
        fail: bool,
    }
    impl DotQueue for Mock {
        fn dots(
            &mut self,
            q4: bool,
            rows: usize,
            nb: usize,
            w: &[u8],
            acts: &[&[u8]],
        ) -> Result<&[i32], String> {
            assert_eq!(Arc::strong_count(&self.live), 2);
            if self.fail {
                return Err("device lost".into());
            }
            self.data.clear();
            let group = if q4 { 1152 } else { 1680 };
            for x in acts {
                for r in 0..rows {
                    for b in 0..nb {
                        let block = &w[(r / 8 * nb + b) * group..];
                        self.data.extend(oracle(q4, block, &x[b * 292..], r % 8));
                    }
                }
            }
            Ok(&self.data)
        }
    }

    fn target(live: &Arc<()>, fail: bool) -> Target {
        let queue = Box::new(Mock {
            live: live.clone(),
            data: vec![],
            fail,
        });
        Target {
            enabled: true,
            device: OnceLock::from(Mutex::new(Some(Device {
                queue,
                checked: [u16::MAX; 6],
                audit: cfg!(target_arch = "aarch64"),
            }))),
        }
    }

    fn exercise(t: &Target, q4: bool, lanes: usize, expected: usize) {
        check_split(t, None, q4, lanes, expected);
    }

    fn check_split(
        t: &Target,
        qwen: Option<(&QwenTarget, bool)>,
        q4: bool,
        lanes: usize,
        expected: usize,
    ) {
        let rows = 520;
        let nb = if qwen.is_some() { 8 } else { 2 };
        let size = if q4 { 1152 } else { 1680 };
        let mut bytes = vec![0; rows / 8 * nb * size];
        for group in bytes.chunks_exact_mut(size) {
            for i in 0..8 {
                group[2 * i..2 * i + 2].copy_from_slice(&oxn::tiles::f32_to_half(1.).to_le_bytes());
                group[16 + 2 * i..18 + 2 * i]
                    .copy_from_slice(&oxn::tiles::f32_to_half(0.5).to_le_bytes());
            }
            if q4 {
                for meta in group[32..128].as_chunks_mut::<12>().0 {
                    meta[..8].fill(1);
                    meta[8..].fill(0x11);
                }
                group[128..].fill(0x11);
            } else {
                group[16..144].fill(1);
                group[144..1168].fill(0x11);
                group[1168..].fill(0xaa); // Raw 33, signed +1
            }
        }
        let w = WeightRef {
            ptr: bytes.as_ptr() as usize,
            layout: Layout::Packed(if q4 { QType::Q4K } else { QType::Q6K }),
            k: nb * 256,
            rows,
            n_expert: 1,
            projection: None,
            bytes: bytes.len(),
        };
        let mut input = vec![0; lanes * nb * 292];
        for (i, x) in input.chunks_exact_mut(nb * 292).enumerate() {
            for (b, block) in x.as_chunks_mut::<292>().0.iter_mut().enumerate() {
                block[..4].copy_from_slice(&((b + 1) as f32).to_ne_bytes());
                block[4..260].fill((i + 1) as u8);
                for pair in block[260..].as_chunks_mut::<2>().0 {
                    *pair = (((i + 1) * 16) as i16).to_le_bytes();
                }
            }
        }
        let acts: Vec<_> = input.chunks_exact(nb * 292).map(|a| a.as_ptr()).collect();
        let mut out = vec![-1.; lanes * rows];
        let ptrs: Vec<_> = out.chunks_exact_mut(rows).map(|r| r.as_mut_ptr()).collect();
        // SAFETY: live packed test storage, one output slice per lane.
        let prefix = if let Some((target, head)) = qwen {
            // SAFETY: eight blocks per row, eight guard rows per lane.
            usize::from(unsafe {
                target.project(head, w.qtype(), ROW_LIMIT, bytes.as_ptr(), &acts, &ptrs)
            }) * ROW_LIMIT
        } else {
            unsafe { t.run(Site::Head, &w, 0, 0..rows, &acts, &ptrs) }
        };
        assert_eq!(prefix, expected);
        for (i, y) in out.chunks_exact(rows).enumerate() {
            let reference =
                (i + 1) as f32 * 256. * (nb * (nb + 1) / 2) as f32 * if q4 { 0.5 } else { 1. };
            assert!(y[..prefix].iter().all(|&v| v == reference));
            assert!(y[prefix..].iter().all(|&v| v == -1.));
        }
    }

    #[test]
    fn qwen_overflow_and_vocab_split() {
        for head in [false, true] {
            for q4 in [false, true] {
                let live = Arc::new(());
                let gpu = QwenTarget(target(&live, false));
                for m in [1, 8, 16, 64] {
                    check_split(&gpu.0, Some((&gpu, head)), q4, m, ROW_LIMIT);
                }
                let guard = gpu.0.device.get().unwrap().lock().unwrap();
                check_split(&gpu.0, Some((&gpu, head)), q4, 8, 0);
                drop(guard);
                drop(gpu);
                let lost = QwenTarget(target(&live, true));
                check_split(&lost.0, Some((&lost, head)), q4, 16, 0);
                assert_eq!(Arc::strong_count(&live), 1);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn mixed_block_reduction_matches_arm_bits() {
        check_sites(target(&Arc::new(()), false));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "requires live mixed-dot Vulkan"]
    fn live_mixed_sites() {
        check_sites(Target {
            enabled: true,
            device: OnceLock::from(Mutex::new(Some(Device {
                queue: Box::new(Mixed::open(None).unwrap()),
                checked: [0; 6],
                audit: true,
            }))),
        });
    }

    #[cfg(target_arch = "aarch64")]
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn check_sites(t: Target) {
        let mut seed = 123456789u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        };
        for (q, bytes) in [(QType::Q4K, 144), (QType::Q6K, 210)] {
            let mut w = vec![0; 2 * 16 * 8 * bytes];
            w.fill_with(&mut random);
            for block in w.chunks_exact_mut(8 * bytes) {
                for i in 0..if q == QType::Q4K { 16 } else { 8 } {
                    block[2 * i + 1] = 0x20 + random() % 20;
                }
            }
            let weight = WeightRef {
                ptr: w.as_ptr() as usize,
                layout: Layout::Packed(q),
                k: 2048,
                rows: 16,
                n_expert: 2,
                projection: None,
                bytes: w.len(),
            };
            let mut input = vec![0; 16 * 8 * 292];
            for row in input.chunks_exact_mut(8 * 292) {
                let x: Vec<_> = (0..2048).map(|_| (random() as i8 as f32) / 17.).collect();
                kernels_sys::quantize_act(q.act(), &x, row);
            }
            let mut acts: Vec<_> = input.chunks_exact(8 * 292).map(|r| r.as_ptr()).collect();
            let mut out = [[0.; 16]; 16];
            let ptrs = out.each_mut().map(|r| r.as_mut_ptr());
            // Audit both contiguous head lanes and routed lanes of expert 1,
            // plus short Qwen lane counts (1..=7) against the linked ARM kernels.
            for (site, expert) in [(Site::Head, 0), (Site::Expert, 1)] {
                if expert == 1 {
                    acts.reverse();
                }
                // SAFETY: live packed groups and disjoint output rows.
                for lanes in 1..=7 {
                    assert_eq!(
                        unsafe {
                            t.dispatch(
                                site,
                                q == QType::Q4K,
                                16,
                                8,
                                weight.rows_ptr(expert, 0),
                                &acts[..lanes],
                                &ptrs[..lanes],
                            )
                        },
                        16
                    );
                }
                for lanes in 8..=16 {
                    assert_eq!(
                        unsafe {
                            t.run(site, &weight, expert, 0..16, &acts[..lanes], &ptrs[..lanes])
                        },
                        16
                    );
                }
            }
        }
    }

    #[test]
    fn differential_split_and_release() {
        let live = Arc::new(());
        {
            let t = target(&live, false);
            for m in 7..=17 {
                for q4 in [true, false] {
                    exercise(&t, q4, m, if (8..=16).contains(&m) { 512 } else { 0 });
                }
            }
            let guard = t.device.get().unwrap().lock().unwrap();
            std::thread::scope(|s| {
                s.spawn(|| exercise(&t, false, 8, 0));
            });
            drop(guard);
            exercise(&t, false, 8, 512);
        }
        assert_eq!(Arc::strong_count(&live), 1);
    }

    #[test]
    fn absent_lost_or_disabled_never_publishes() {
        let live = Arc::new(());
        let mut t = target(&live, true);
        exercise(&t, false, 8, 0);
        assert_eq!(Arc::strong_count(&live), 1);
        exercise(&t, true, 16, 0);
        t.enabled = false;
        t.device = OnceLock::new();
        exercise(&t, false, 8, 0);
        assert!(t.device.get().is_none());
        assert!(!exact(&[0.], &[-0.]));
        assert!(!exact(&[1.], &[f32::from_bits(1f32.to_bits() + 1)]));
        assert_eq!(tile(usize::MAX, 16, 256), 0);
        assert_eq!(tile(512, 8, usize::MAX), 0);
    }

    #[test]
    fn dense_interleave_preserves_lane_order() {
        let mut src = vec![0; 8 * 292];
        for i in 0..8 {
            let start = i / 4 * 1168;
            let r = i % 4;
            src[start + r * 4..start + r * 4 + 4].copy_from_slice(&(i as f32).to_ne_bytes());
            for j in 0..32 {
                let o = start + 16 + j * 32 + r * 8;
                src[o..o + 8].fill((i + j) as u8);
            }
        }
        let mut dst = vec![0; src.len()];
        unpack_dense(&src, &mut dst, 1);
        for (i, x) in dst.as_chunks::<292>().0.iter().enumerate() {
            assert_eq!(x[..4], (i as f32).to_ne_bytes());
            for j in 0..256 {
                assert_eq!(x[4 + j], (i + j / 8) as u8);
            }
        }
    }
}
