//! GGML MXFP4 rows. A partial final block still occupies 17 bytes.
const LUT: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[inline]
fn scale(e: u8) -> f32 {
    f32::from_bits(match e {
        0 => 1 << 21,
        1 => 1 << 22,
        _ => u32::from(e - 1) << 23,
    })
}

pub fn dequant(e: u8, code: u8) -> f32 {
    if code == 8 {
        -0.0
    } else {
        LUT[code as usize] as f32 * scale(e)
    }
}
#[inline]
fn nibble(block: &[u8], j: usize) -> u8 {
    (block[1 + j % 16] >> (4 * (j / 16))) & 15
}

// Four independent lanes, reduced pairwise identically on all platforms.
pub(crate) fn dot(x: &[f32], weight: impl Fn(usize) -> f32) -> f32 {
    let mut acc = [0.; 4];
    for (j, &v) in x.iter().enumerate() {
        acc[j % 4] += weight(j) * v;
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

fn rows<'a>(
    w: &'a [u8],
    k: usize,
    m: usize,
) -> Result<std::slice::ChunksExact<'a, u8>, &'static str> {
    let stride = k.div_ceil(32) * 17;
    if stride == 0 || stride.checked_mul(m) != Some(w.len()) {
        return Err("invalid MXFP4 shape");
    }
    Ok(w.chunks_exact(stride))
}
fn scalar(row: &[u8], x: &[f32]) -> f32 {
    dot(x, |j| {
        let b = &row[j / 32 * 17..];
        dequant(b[0], nibble(b, j % 32))
    })
}

pub fn gemv_ref(w: &[u8], x: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
    let matrix = rows(w, x.len(), y.len())?;
    for (out, row) in y.iter_mut().zip(matrix) {
        *out = scalar(row, x);
    }
    Ok(())
}
pub fn gemv(w: &[u8], x: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
    let matrix = rows(w, x.len(), y.len())?;
    for (out, row) in y.iter_mut().zip(matrix) {
        #[cfg(target_arch = "aarch64")]
        if x.len().is_multiple_of(32) {
            *out = neon::row_dot(row, x);
            continue;
        }
        *out = scalar(row, x);
    }
    Ok(())
}

/// Already-quantized signed inputs with one FP32 multiplier per block.
/// No implicit activation quantization on the strict FP32 path. Each integer
/// sum is bounded by 32 * 12 * 128, exactly representable in FP32.
pub fn gemv_i8(w: &[u8], x: &[i8], multipliers: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
    let matrix = rows(w, x.len(), y.len())?;
    if multipliers.len() != x.len().div_ceil(32) {
        return Err("invalid input scales");
    }
    for (out, row) in y.iter_mut().zip(matrix) {
        *out = 0.;
        for ((block, v), &factor) in row
            .as_chunks::<17>()
            .0
            .iter()
            .zip(x.chunks(32))
            .zip(multipliers)
        {
            let n = integer_dot(block, v);
            *out += (n as f32 * scale(block[0])) * factor;
        }
    }
    Ok(())
}
fn integer_dot(block: &[u8; 17], v: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    if v.len() == 32 && std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU feature verified and both input slices are complete.
        return unsafe { neon::integer_dot(&block[1..], v) };
    }
    integer_ref(block, v)
}
fn integer_ref(block: &[u8], v: &[i8]) -> i32 {
    v.iter()
        .enumerate()
        .map(|(i, &a)| i32::from(a) * i32::from(LUT[nibble(block, i) as usize]))
        .sum()
}

pub fn squared_relu(x: f32) -> f32 {
    let u = (16. * (x / 16.).tanh()).max(0.);
    u * u
}

/// Dense reference for finite weights, in increasing hidden-index order.
pub fn dense_w2(w: &[u8], a: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
    let matrix = rows(w, a.len(), y.len())?;
    for (out, row) in y.iter_mut().zip(matrix) {
        *out = 0.;
        for (j, &v) in a.iter().enumerate() {
            let b = &row[j / 32 * 17..];
            let weight = dequant(b[0], nibble(b, j % 32));
            *out += weight * v;
        }
    }
    Ok(())
}

/// Transpose once at expert admission. Each code byte holds two outputs
/// (i and i+16 within a 32-output tile) for the same hidden neuron.
pub struct PackedW2 {
    hidden: usize,
    outputs: usize,
    scales: Vec<u8>,
    codes: Vec<u8>,
}
impl PackedW2 {
    pub fn pack(w: &[u8], hidden: usize, outputs: usize) -> Result<Self, &'static str> {
        if hidden > crate::descriptor::Descriptor::HIDDEN
            || outputs > crate::descriptor::Descriptor::LATENT
        {
            return Err("exceeds one Nano expert");
        }
        if outputs == 0 || !outputs.is_multiple_of(32) {
            return Err("expected complete output tiles");
        }
        let matrix = rows(w, hidden, outputs)?;
        // Both allocations together are bounded by the checked source extent.
        let mut scales = vec![0; hidden.div_ceil(32) * outputs];
        let mut codes = vec![0; hidden * (outputs / 2)];
        for (i, row) in matrix.enumerate() {
            for (b, block) in row.as_chunks::<17>().0.iter().enumerate() {
                scales[b * outputs + i] = block[0];
                for j in 0..32.min(hidden - b * 32) {
                    codes[(b * 32 + j) * (outputs / 2) + i / 32 * 16 + i % 16] |=
                        nibble(block, j) << (4 * ((i / 16) % 2));
                }
            }
        }
        Ok(Self {
            hidden,
            outputs,
            scales,
            codes,
        })
    }
    pub(crate) fn store(&self, dst: &mut [u8]) {
        let (a, b) = dst.split_at_mut(self.scales.len());
        a.copy_from_slice(&self.scales);
        b.copy_from_slice(&self.codes);
    }
    pub fn apply(&self, a: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
        apply(self.hidden, self.outputs, &self.scales, &self.codes, a, y)
    }
}
pub(crate) fn apply(
    hidden: usize,
    outputs: usize,
    scales: &[u8],
    codes: &[u8],
    a: &[f32],
    y: &mut [f32],
) -> Result<(), &'static str> {
    if a.len() != hidden || y.len() != outputs {
        return Err("invalid w2 buffers");
    }
    y.fill(0.);
    for (b, values) in a.chunks(32).enumerate() {
        // Iterate set bits from least to most significant to preserve
        // dense addition order without rescanning zeros for each tile.
        let active = values
            .iter()
            .enumerate()
            .fold(0u32, |mask, (j, &v)| mask | (u32::from(v != 0.) << j));
        if active == 0 {
            continue;
        }
        for (tile, out) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let start = b * outputs + tile * 32;
            let scales: [f32; 32] = std::array::from_fn(|i| scale(scales[start + i]));
            let mut remaining = active;
            while remaining != 0 {
                let j = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                let v = values[j];
                let p = (b * 32 + j) * (outputs / 2) + tile * 16;
                let code = &codes[p..p + 16];
                #[cfg(target_arch = "aarch64")]
                neon::axpy(code, &scales, v, out);
                #[cfg(not(target_arch = "aarch64"))]
                for i in 0..32 {
                    let c = (code[i % 16] >> (4 * (i / 16))) & 15;
                    out[i] += LUT[c as usize] as f32 * scales[i] * v;
                }
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn integer_dot(codes: &[u8], v: &[i8]) -> i32 {
        let bytes = vld1q_u8(codes.as_ptr());
        let table = vreinterpretq_u8_s8(vld1q_s8(LUT.as_ptr()));
        let lo = vreinterpretq_s8_u8(vqtbl1q_u8(table, vandq_u8(bytes, vdupq_n_u8(15))));
        let hi = vreinterpretq_s8_u8(vqtbl1q_u8(table, vshrq_n_u8::<4>(bytes)));
        let acc = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(v.as_ptr()));
        vaddvq_s32(vdotq_s32(acc, hi, vld1q_s8(v[16..].as_ptr())))
    }
    #[inline(always)]
    unsafe fn unpack(p: *const u8) -> [float32x4_t; 8] {
        let bytes = vld1q_u8(p);
        let table = vreinterpretq_u8_s8(vld1q_s8(LUT.as_ptr()));
        let mut result = [vdupq_n_f32(0.); 8];
        for (dst, idx) in result
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip([vandq_u8(bytes, vdupq_n_u8(15)), vshrq_n_u8::<4>(bytes)])
        {
            let q = vreinterpretq_s8_u8(vqtbl1q_u8(table, idx));
            for (pair, h) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip([vmovl_s8(vget_low_s8(q)), vmovl_high_s8(q)])
            {
                pair[0] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h)));
                pair[1] = vcvtq_f32_s32(vmovl_high_s16(h));
            }
        }
        result
    }
    pub(super) fn row_dot(row: &[u8], x: &[f32]) -> f32 {
        // SAFETY: chunks prove all 16-byte loads fit. NEON is baseline on AArch64.
        unsafe {
            let mut acc = vdupq_n_f32(0.);
            for (b, inputs) in row
                .as_chunks::<17>()
                .0
                .iter()
                .zip(x.as_chunks::<32>().0.iter())
            {
                let s = scale(b[0]);
                for (q, v) in unpack(b[1..].as_ptr())
                    .into_iter()
                    .zip(inputs.as_chunks::<4>().0.iter())
                {
                    acc = vaddq_f32(acc, vmulq_f32(vmulq_n_f32(q, s), vld1q_f32(v.as_ptr())));
                }
            }
            vaddvq_f32(acc)
        }
    }
    #[inline]
    pub(super) fn axpy(code: &[u8], s: &[f32; 32], v: f32, out: &mut [f32; 32]) {
        assert_eq!(code.len(), 16);
        // SAFETY: one complete code tile and four floats per scale/output slice.
        unsafe {
            let q = unpack(code.as_ptr());
            // Spell out all eight groups so LLVM retains the decoded tile in
            // registers even when this loop is inlined into a sparse walk.
            let mut update = |i: usize| {
                let scale = vld1q_f32(s[i * 4..].as_ptr());
                let y = out[i * 4..].as_mut_ptr();
                let weight = vmulq_f32(q[i], scale);
                vst1q_f32(y, vaddq_f32(vld1q_f32(y), vmulq_n_f32(weight, v)));
            };
            update(0);
            update(1);
            update(2);
            update(3);
            update(4);
            update(5);
            update(6);
            update(7);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn weights(k: usize, m: usize) -> Vec<u8> {
        let mut seed = 715u32;
        (0..k.div_ceil(32) * 17 * m)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if i % 17 == 0 {
                    119 + (seed % 10) as u8
                } else {
                    (seed >> 24) as u8
                }
            })
            .collect()
    }
    fn acts(k: usize, zeros: usize) -> Vec<f32> {
        (0..k)
            .map(|i| {
                squared_relu(if i * 37 % 100 < zeros {
                    -1.
                } else {
                    (i % 41 + 1) as f32 / 17.
                })
            })
            .collect()
    }
    #[test]
    fn encoding() {
        assert_eq!(dequant(127, 8).to_bits(), (-0f32).to_bits());
        assert_eq!(dequant(0, 1).to_bits(), 1 << 21);
        assert_eq!(dequant(1, 1).to_bits(), 1 << 22);
        assert_eq!(dequant(2, 1), f32::MIN_POSITIVE);
        assert_eq!(dequant(255, 1).to_bits(), 254 << 23);
        for (i, x) in [0., 0.5, 1., 1.5, 2., 3., 4., 6.].into_iter().enumerate() {
            assert_eq!(dequant(127, i as u8), x);
            assert_eq!(dequant(127, i as u8 + 8), -x);
        }
        let mut w = [0; 17];
        w[0] = 127;
        w[1] = 0x31;
        let mut x = [0.; 32];
        x[0] = 1.;
        x[16] = 2.;
        let mut y = [0.];
        gemv(&w, &x, &mut y).unwrap();
        assert_eq!(y, [3.5]);
        assert!(gemv(&w[..16], &x, &mut y).is_err());
        assert!(PackedW2::pack(&[], usize::MAX, 32).is_err());
    }
    #[test]
    fn compare_rows() {
        for k in [1, 17, 31, 32, 33, 768, 4096] {
            let x = acts(k, 0);
            let mut w = weights(k, 8);
            for e in [
                None,
                Some(0),
                Some(1),
                Some(2),
                Some(127),
                Some(254),
                Some(255),
            ] {
                if let Some(e) = e {
                    for b in w.as_chunks_mut::<17>().0.iter_mut() {
                        b[0] = e;
                    }
                }
                let mut a = [0.; 8];
                let mut b = a;
                gemv_ref(&w, &x, &mut a).unwrap();
                gemv(&w, &x, &mut b).unwrap();
                for (x, y) in a.into_iter().zip(b) {
                    assert!(x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan());
                }
            }
        }
    }
    #[test]
    fn integer_blocks() {
        for k in [13usize, 32, 63, 768, 4096] {
            let mut w = weights(k, 1);
            let x: Vec<_> = (0..k).map(|i| i as i8).collect();
            let factors = vec![0.125; k.div_ceil(32)];
            for e in [0, 1, 2, 127, 254, 255] {
                for b in w.as_chunks_mut::<17>().0.iter_mut() {
                    b[0] = e
                }
                let mut out = [0.];
                gemv_i8(&w, &x, &factors, &mut out).unwrap();
                let expected = w
                    .as_chunks::<17>()
                    .0
                    .iter()
                    .zip(x.chunks(32))
                    .fold(0., |acc, (b, v)| {
                        acc + integer_ref(b, v) as f32 * scale(e) * 0.125
                    });
                assert!(
                    expected.to_bits() == out[0].to_bits() || expected.is_nan() && out[0].is_nan()
                );
            }
        }
    }
    #[test]
    fn sparse_bitwise() {
        assert_eq!(squared_relu(-3.), 0.);
        assert_eq!(squared_relu(1e6), 256.);
        for (k, m) in [(39, 64), (4096, 768)] {
            let w = weights(k, m);
            let packed = PackedW2::pack(&w, k, m).unwrap();
            for zeros in [0, 50, 80, 90, 100] {
                let x = acts(k, zeros);
                let mut a = vec![0.; m];
                let mut b = a.clone();
                dense_w2(&w, &x, &mut a).unwrap();
                packed.apply(&x, &mut b).unwrap();
                assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
    #[test]
    #[ignore = "release microbenchmark, single thread, warm expert"]
    fn bench_expert() {
        use std::{hint::black_box, time::Instant};
        fn measure(name: &str, bytes: usize, mut f: impl FnMut()) {
            for _ in 0..5 {
                f()
            }
            let mut samples = [0.; 41];
            for time in &mut samples {
                let start = Instant::now();
                f();
                *time = start.elapsed().as_secs_f64();
            }
            samples.sort_by(f64::total_cmp);
            let t = samples[20];
            println!(
                "{name}: {:.4} ms, {:.3} GB/s",
                t * 1e3,
                bytes as f64 / t / 1e9
            );
        }
        let w = weights(768, 4096);
        let mut temp = vec![0.; 4096];
        let bytes: Vec<_> = (0..768).map(|i| i as i8).collect();
        measure("w1 i8 inputs", w.len(), || {
            gemv_i8(black_box(&w), &bytes, &[0.125; 24], black_box(&mut temp)).unwrap()
        });
        let x = acts(768, 0);
        let mut hidden = vec![0.; 4096];
        measure("w1", w.len(), || {
            gemv(black_box(&w), &x, black_box(&mut hidden)).unwrap()
        });
        let packed = PackedW2::pack(&weights(4096, 768), 4096, 768).unwrap();
        let mut y = vec![0.; 768];
        for z in [0, 50, 80, 90] {
            let a = acts(4096, z);
            let bytes = a.iter().filter(|&&v| v != 0.).count() * 384
                + a.chunks(32).filter(|b| b.iter().any(|&v| v != 0.)).count() * 768;
            measure(&format!("w2 {z}%"), bytes, || {
                packed.apply(black_box(&a), black_box(&mut y)).unwrap()
            });
        }
    }
}
