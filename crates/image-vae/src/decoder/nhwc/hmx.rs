//! Bounded VTCM bands. Retain the integer accumulator across all taps.
use super::*;
use oxn::linear::VaeBand;

pub(super) fn eligible(x: &F, c: &Conv, cx: &Ctx) -> bool {
    let same = c.k == 3 && c.cout == x.c;
    let reduce = matches!(c.k, 1 | 3) && x.c >= 256 && c.cout == x.c / 2 && !cx.hmx_resnet;
    (same || reduce)
        && c.cin == x.c
        && matches!(x.c, 128 | 256 | 512)
        && x.w.is_multiple_of(64)
        && x.w > 0
        && x.w <= (if same { 131072 } else { 262144 }) / x.c
        && x.h.is_multiple_of(8)
}

fn filter(conv: &Conv, folded: bool) -> Result<(Vec<u8>, Vec<f32>), String> {
    let k = conv.cin;
    let n = conv.cout * if folded { 4 } else { 1 };
    let taps = if folded { 4 } else { conv.k * conv.k };
    let mut bytes = vec![0; (taps * k + 24) * n];
    let mut scales = Vec::with_capacity(n);
    let up = folded.then(|| conv.folded_up());
    for oc in 0..n {
        let weight = |i: usize| match &up {
            Some(f) => f[oc * taps * k + i],
            None => conv.w[(oc * k + i % k) * taps + i / k],
        };
        let mut peak = 0f32;
        for i in 0..taps * k {
            let v = weight(i);
            if !v.is_finite() {
                return Err("nonfinite convolution weight".into());
            }
            peak = peak.max(v.abs());
        }
        let scale = peak.max(1e-20) / 127.;
        let mut sum = 0i32;
        let mut l1 = 0i32;
        for i in 0..taps * k {
            let q = (weight(i) / scale).round_ties_even() as i8;
            let j = (oc / 32 * taps * k + i) / 4 * 128 + oc % 32 * 4 + i % 4;
            bytes[j] = q as u8;
            sum += i32::from(q);
            l1 += i32::from(q).abs();
        }
        // Bound every signed dot before extracting its upper three bytes.
        let shift = (0..=4)
            .find(|&s| 127 * l1 < (1 << (23 + s)))
            .ok_or("VAE readout bound")?;
        scales.push(scale * (1 << shift) as f32);
        for pass in 0..3 {
            let off = taps * k * n + oc / 32 * 768 + pass * 256 + oc % 32 * 4;
            let exponent = 24u32 - shift - 8 * pass as u32;
            bytes[off..off + 4].copy_from_slice(&(exponent << 10).to_le_bytes());
            bytes[off + 128..off + 132].copy_from_slice(&(-128 * sum).to_le_bytes());
        }
    }
    Ok((bytes, scales))
}

fn pack_row(src: &[f32], dst: &mut [u8], k: usize, inv: f32) {
    assert!(k.is_multiple_of(32));
    for (px, tile) in src.chunks_exact(64 * k).zip(dst.chunks_exact_mut(64 * k)) {
        for m in (0..64).step_by(4) {
            for c in (0..k).step_by(32) {
                let offset = c * 64 + m * 32;
                #[cfg(target_arch = "aarch64")]
                // SAFETY: 64-pixel tiles and k divisible by 32. Each pair of
                // loads stays in a single pixel and the store covers 8x4 bytes.
                unsafe {
                    use std::arch::aarch64::*;
                    for j in (0..32).step_by(8) {
                        let quant = |lane: usize| {
                            let a = px.as_ptr().add((m + lane) * k + c + j);
                            let q = |p| vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p), inv)));
                            veor_u8(
                                vreinterpret_u8_s8(vmovn_s16(vcombine_s16(q(a), q(a.add(4))))),
                                vdup_n_u8(128),
                            )
                        };
                        vst4_u8(
                            tile.as_mut_ptr().add(offset + j * 4),
                            uint8x8x4_t(quant(0), quant(1), quant(2), quant(3)),
                        );
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for j in 0..32 {
                    for lane in 0..4 {
                        let v = px[(m + lane) * k + c + j];
                        tile[offset + j * 4 + lane] =
                            ((v * inv).round_ties_even() as i32 + 128) as u8;
                    }
                }
            }
        }
    }
}

fn unpack_row(
    src: &[u8],
    dst: &mut [f32],
    bias: &[f32],
    scales: &[f32],
    scale: f32,
    res: Option<&[f32]>,
    phase: Option<usize>,
) {
    let stride = if phase.is_some() { 2 } else { 1 };
    let parity = phase.unwrap_or(0);
    assert!(parity < stride);
    let k = bias.len();
    assert!(
        k.is_multiple_of(32)
            && scales.len() == k
            && k != 0
            && src.len().is_multiple_of(3 * 64 * k)
            && src.len() * stride == 3 * dst.len()
            && res.is_none_or(|r| r.len() == dst.len())
    );
    for (x, tile) in src.chunks_exact(3 * 64 * k).enumerate() {
        for (c, block) in tile.as_chunks::<6144>().0.iter().enumerate() {
            for m in (0..64).step_by(4) {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: each plane is 2048 bytes. Interleaved reads cover
                // 8 channels of 4 pixels. Each destination has k channels.
                unsafe {
                    use std::arch::aarch64::*;
                    for j in (0..32).step_by(8) {
                        let p = block.as_ptr().add(m * 32 + j * 4);
                        let lo = vld4_u8(p);
                        let mid = vld4_u8(p.add(2048));
                        let hi = vld4_u8(p.add(4096));
                        let apply = |lane: usize, a, b, h| {
                            let low = vorrq_u16(vmovl_u8(a), vshlq_n_u16::<8>(vmovl_u8(b)));
                            let high = vmovl_s8(vreinterpret_s8_u8(h));
                            let mut half = |off: usize, l, h| {
                                let ch = c * 32 + j + off;
                                let idx = ((x * 64 + m + lane) * stride + parity) * k + ch;
                                let dot = vorrq_s32(
                                    vreinterpretq_s32_u32(vmovl_u16(l)),
                                    vshlq_n_s32::<16>(vmovl_s16(h)),
                                );
                                let v = vmulq_n_f32(
                                    vmulq_f32(
                                        vcvtq_f32_s32(dot),
                                        vld1q_f32(scales.as_ptr().add(ch)),
                                    ),
                                    scale,
                                );
                                let v = vaddq_f32(v, vld1q_f32(bias.as_ptr().add(ch)));
                                let v = if let Some(r) = res {
                                    vaddq_f32(v, vld1q_f32(r.as_ptr().add(idx)))
                                } else {
                                    v
                                };
                                vst1q_f32(dst.as_mut_ptr().add(idx), v);
                            };
                            half(0, vget_low_u16(low), vget_low_s16(high));
                            half(4, vget_high_u16(low), vget_high_s16(high));
                        };
                        let mut apply = apply;
                        apply(0, lo.0, mid.0, hi.0);
                        apply(1, lo.1, mid.1, hi.1);
                        apply(2, lo.2, mid.2, hi.2);
                        apply(3, lo.3, mid.3, hi.3);
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for j in 0..128 {
                    let p = m * 32 + j;
                    let dot =
                        i32::from_le_bytes([0, block[p], block[p + 2048], block[p + 4096]]) >> 8;
                    let channel = c * 32 + j / 4;
                    let i = ((x * 64 + m + j % 4) * stride + parity) * k + channel;
                    dst[i] = dot as f32 * scales[channel] * scale
                        + bias[channel]
                        + res.map_or(0., |r| r[i]);
                }
            }
        }
    }
}

// The second normalization needs statistics over every pixel. Keep the
// first convolution's FP16 wire image until those statistics are known.
// Each task converts only a small tile for the deterministic FP64 sums.
fn half_moments(raw: &[u16], h: usize, w: usize, k: usize, cx: &Ctx) -> Vec<f64> {
    let mut part = vec![0.; h * 2 * k];
    let ptr = SendPtr(part.as_mut_ptr());
    cx.par.run(h, &|y| {
        // SAFETY: tasks own disjoint pairs of channel arrays.
        let (sum, sq) =
            unsafe { std::slice::from_raw_parts_mut(ptr.pointer().add(y * 2 * k), 2 * k) }
                .split_at_mut(k);
        let mut tile = [0f32; 1024];
        for chunk in raw[y * w * k..][..w * k].chunks_exact(tile.len()) {
            oxn::tiles::halfs_to_f32s(chunk, &mut tile);
            for px in tile.chunks_exact(k) {
                for j in 0..k {
                    let v = f64::from(px[j]);
                    sum[j] += v;
                    sq[j] += v * v;
                }
            }
        }
    });
    part
}

fn half_slice(data: &[u8]) -> &[u16] {
    assert!(data.as_ptr().cast::<u16>().is_aligned() && data.len().is_multiple_of(2));
    // SAFETY: the checked slice is aligned and every u16 pattern is valid.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() / 2) }
}

fn half_slice_mut(data: &mut [u8]) -> &mut [u16] {
    assert!(data.as_ptr().cast::<u16>().is_aligned() && data.len().is_multiple_of(2));
    // SAFETY: alignment and length checked above. The mapping is exclusive.
    unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), data.len() / 2) }
}

// Only same-channel residual pairs. Transition and upsample filters keep
// their original band protocol and don't allocate a second frame here.
pub(super) fn resblocks(blocks: &[ResBlock], mut x: F, cx: &Ctx) -> Result<F, String> {
    let (h, w, k) = (x.h, x.w, x.c);
    let pitch = w * k;
    let mut ctx = cx.hmx.borrow_mut();
    let dev = ctx.as_deref_mut().ok_or("missing VAE session")?;
    let size = x.n();
    if size > 1 << 27 {
        return Err("VAE intermediate exceeds 256 MiB".into());
    }
    let mut workspace = cx.hmx_hidden.borrow_mut();
    if workspace.len() < size {
        let extra = size - workspace.len();
        workspace
            .try_reserve_exact(extra)
            .map_err(|e| e.to_string())?;
        workspace.resize(size, 0);
    }
    let hidden = &mut workspace[..size];
    let graph = cx.hmx_graph;
    let mut parts = vec![0.; usize::from(graph) * h * 2 * k];
    // Each compact residual occupies the first half of its own FP32 row.
    // Expansion on the final pass cannot clobber a later band's skip.
    assert!(graph || blocks.len() == 1);
    for (index, b) in blocks.iter().enumerate() {
        let compact = index != 0;
        let last = index + 1 == blocks.len();
        for (kind, norm, conv) in [
            (
                if graph {
                    VaeBand::NormStats
                } else {
                    VaeBand::Norm
                },
                &b.norm1,
                &b.conv1,
            ),
            (
                if graph {
                    VaeBand::ResAct
                } else {
                    VaeBand::NormResidual
                },
                &b.norm2,
                &b.conv2,
            ),
        ] {
            let start = Instant::now();
            if conv.hmx_filter.get().is_none() {
                let _ = conv.hmx_filter.set(filter(conv, false)?);
            }
            let (weights, scales) = conv.hmx_filter.get().unwrap();
            let weight_pack = start.elapsed();
            let norm_start = Instant::now();
            let second = matches!(kind, VaeBand::NormResidual | VaeBand::ResAct);
            let co = if second || compact {
                if !graph {
                    parts = half_moments(hidden, h, w, k, cx);
                }
                cx.par.check().map_err(|e| e.to_string())?;
                gn_reduce(&parts, h, w, k, norm, cx.groups)
            } else {
                gn_coef(&x, norm, cx)
            };
            let mask = if graph { 16 * k } else { 12 * k };
            let mut meta = vec![0u8; mask + 128];
            for (dst, &v) in meta[..8 * k]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(scales.iter().chain(&conv.b))
            {
                *dst = v.to_le_bytes();
            }
            if graph {
                // HVX half widening separates even and odd channels.
                for j in 0..k {
                    let lane = j / 64 * 64 + j % 2 * 32 + j % 64 / 2;
                    let off = 8 * k + 4 * lane;
                    meta[off..off + 4].copy_from_slice(&co.a[j].to_le_bytes());
                    let bias = (-co.mean[j]).mul_add(co.a[j], co.b[j]);
                    meta[off + 4 * k..off + 4 * k + 4].copy_from_slice(&bias.to_le_bytes());
                }
            } else {
                let bias: Vec<_> = (0..k).map(|j| co.b[j] - co.mean[j] * co.a[j]).collect();
                oxn::tiles::f32s_to_halfs(&co.a, half_slice_mut(&mut meta[8 * k..10 * k]));
                oxn::tiles::f32s_to_halfs(&bias, half_slice_mut(&mut meta[10 * k..12 * k]));
            }
            let norm_time = norm_start.elapsed();
            let mut pack = std::time::Duration::ZERO;
            let mut unpack = pack;
            let mut device = 0u128;
            let stride = kind.input_bytes(pitch, k, true);
            let mut first = 0;
            // The callbacks borrow sequentially. In the second pass the output
            // replaces only residual rows whose final use finished in prepare.
            let buffers = RefCell::new((&mut x.d, &mut *hidden));
            while first < h {
                cx.par.check().map_err(|e| e.to_string())?;
                let (us, count) = dev.vae_band(
                    (w, (h - first) / 8, true),
                    k,
                    kind,
                    (first == 0).then_some(weights.as_slice()),
                    |input| {
                        let t = Instant::now();
                        let buffers = buffers.borrow();
                        for (idx, band) in input.chunks_exact_mut(stride).enumerate() {
                            let y = first + idx * 8;
                            let (raw, rest) = band.split_at_mut(20 * pitch);
                            let (params, skip) = rest.split_at_mut(meta.len());
                            params.copy_from_slice(&meta);
                            params[mask] = u8::from(y == 0) | (u8::from(y + 8 == h) << 1);
                            let raw = half_slice_mut(raw);
                            let from = y.saturating_sub(1) * pitch;
                            let end = (y + 9).min(h) * pitch;
                            let offset = usize::from(y == 0) * pitch;
                            if y == 0 {
                                raw[..pitch].fill(0);
                            }
                            if y + 8 == h {
                                raw[9 * pitch..].fill(0);
                            }
                            let active = &mut raw[offset..][..end - from];
                            if second {
                                active.copy_from_slice(&buffers.1[from..end]);
                                let rows = &buffers.0[y * pitch..][..8 * pitch];
                                if compact {
                                    read_compact(rows, half_slice_mut(skip), pitch);
                                } else {
                                    oxn::tiles::f32s_to_halfs(rows, half_slice_mut(skip));
                                }
                            } else if compact {
                                read_compact(&buffers.0[from..end], active, pitch);
                            } else {
                                oxn::tiles::f32s_to_halfs(&buffers.0[from..end], active);
                            }
                        }
                        pack += t.elapsed();
                        Ok(())
                    },
                    |bytes| {
                        let t = Instant::now();
                        let src = half_slice(bytes);
                        let mut buffers = buffers.borrow_mut();
                        if second && !graph {
                            oxn::tiles::halfs_to_f32s(
                                src,
                                &mut buffers.0[first * pitch..][..src.len()],
                            );
                        } else {
                            if graph {
                                for (i, row) in bytes.chunks_exact(2 * pitch + 8 * k).enumerate() {
                                    let y = first + i;
                                    let (values, moments) = row.split_at(2 * pitch);
                                    let values = half_slice(values);
                                    if !second {
                                        buffers.1[y * pitch..][..pitch].copy_from_slice(values);
                                    } else {
                                        let row = &mut buffers.0[y * pitch..][..pitch];
                                        if last {
                                            oxn::tiles::halfs_to_f32s(values, row);
                                        } else {
                                            // SAFETY: f32 rows are aligned for u16, all bit patterns
                                            // are valid, and this row is exclusively borrowed.
                                            unsafe {
                                                row.align_to_mut::<u16>().1[..pitch]
                                                    .copy_from_slice(values);
                                            }
                                        }
                                    }
                                    for (dst, src) in parts[y * 2 * k..][..2 * k]
                                        .iter_mut()
                                        .zip(moments.as_chunks::<4>().0)
                                    {
                                        *dst = f64::from(f32::from_le_bytes(*src));
                                    }
                                }
                            } else {
                                buffers.1[first * pitch..][..src.len()].copy_from_slice(src);
                            }
                        }
                        unpack += t.elapsed();
                    },
                )?;
                first += 8 * count;
                device += u128::from(us);
            }
            cx.hmx_calls.set(cx.hmx_calls.get() + 1);
            if cx.profile {
                let total = start.elapsed();
                let wait = total
                    .saturating_sub(weight_pack + norm_time + pack + unpack)
                    .as_micros()
                    .saturating_sub(device);
                eprintln!("vae_hmx width={w} channels={k} device_us={device} total_us={} weight_pack_us={} groupnorm_silu_us={} host_pack_us={} rpc_wait_us={wait} host_unpack_us={} factor=1 kind={kind:?}",total.as_micros(),weight_pack.as_micros(),norm_time.as_micros(),pack.as_micros(),unpack.as_micros());
            }
        }
    }
    Ok(x)
}

fn read_compact(rows: &[f32], dst: &mut [u16], pitch: usize) {
    assert_eq!(rows.len(), dst.len());
    for (row, out) in rows.chunks_exact(pitch).zip(dst.chunks_exact_mut(pitch)) {
        // SAFETY: compact rows are aligned and contain at least pitch initialized half words.
        out.copy_from_slice(unsafe { &row.align_to::<u16>().1[..pitch] });
    }
}

pub(super) fn run(
    x: &mut F,
    owned: bool,
    norm: Option<&Norm>,
    conv: &Conv,
    residual: Option<&F>,
    cx: &Ctx,
) -> Result<F, String> {
    let start = Instant::now();
    let kind = match (norm.is_some(), conv.k, x.c == conv.cout) {
        (false, 3, true) if cx.hmx_graph => VaeBand::Up2xPhase,
        (false, 3, true) => VaeBand::Folded,
        (true, 3, true) => VaeBand::Same,
        (true, 3, false) => VaeBand::Reduce,
        (false, 1, false) => VaeBand::Shortcut,
        _ => return Err("unsupported VAE convolution".into()),
    };
    let folded = matches!(kind, VaeBand::Folded | VaeBand::Up2xPhase);
    let factor = if folded { 2 } else { 1 };
    let (k, w, h, n) = (x.c, x.w, x.h, conv.cout);
    assert!(eligible(x, conv, cx) && (!owned || matches!(kind, VaeBand::Same | VaeBand::Shortcut)));
    let pitch = w * k;
    let out_pitch = w * n;
    let rows = kind.rows(pitch);
    let skip = usize::from(kind == VaeBand::Shortcut);
    if conv.hmx_filter.get().is_none() {
        let _ = conv.hmx_filter.set(filter(conv, folded)?);
    }
    let (weights, scales) = conv.hmx_filter.get().unwrap();
    let weight_pack = start.elapsed();
    let norm_start = Instant::now();
    let co = norm.map(|n| gn_coef(x, n, cx));
    let mut norm_time = norm_start.elapsed();
    let mut pack_time = std::time::Duration::ZERO;
    let mut unpack_time = pack_time;
    let mut rpc_time = pack_time;
    let mut d = if owned {
        Vec::new()
    } else {
        cx.hmx_spare
            .take()
            .filter(|buf| buf.len() == h * out_pitch * factor * factor)
            .unwrap_or_else(|| cx.pool.take(h * out_pitch * factor * factor))
    };
    let mut normed = if co.is_some() {
        vec![0f32; (rows + 2) * pitch]
    } else {
        Vec::new()
    };

    let mut device_us = 0u64;
    let mut ctx = cx.hmx.borrow_mut();
    let dev = ctx.as_deref_mut().ok_or("missing VAE session")?;
    let half = cx.hmx_half;
    let meta = usize::from(half) * 8 * scales.len();
    let wire = (3 - usize::from(half)) * out_pitch;
    let mut first = 0;
    while first < h {
        let band_scales = RefCell::new(Vec::with_capacity(32));
        let mut prepared = None;
        let mut consumed = None;

        // The callbacks are sequential. Release the shared source borrow
        // after packing and obtain the output pointer only after the RPC.
        // For a halving shortcut the write ends at (y+rows)/2 input rows,
        // strictly before the next band's first halo at y+rows-1.
        let source = RefCell::new(&mut *x);
        let (us, count) = dev.vae_band(
            (w, (h - first) / rows, half),
            k,
            kind,
            (first == 0).then_some(weights.as_slice()),
            |input| {
                let input_plane = source.borrow();
                let x = &**input_plane;
                for (index, input) in input
                    .chunks_exact_mut((rows + 2) * pitch + meta)
                    .enumerate()
                {
                    let y = first + index * rows;
                    let norm_start = Instant::now();
                    // The previous output may already have overwritten row y-1.
                    // Retain both normalized halo rows and recompute their contribution
                    // to the new band scale before quantization.
                    if y != 0 && co.is_some() {
                        normed.copy_within(rows * pitch..(rows + 2) * pitch, 0);
                    }
                    let max = AtomicUsize::new(0);
                    let ptr = SendPtr(normed.as_mut_ptr());
                    cx.par.run(rows + 2 - 2 * skip, &|r| {
                        let r = r + skip;
                        let src = || &x.data()[(y + r - 1) * pitch..][..pitch];
                        let padding = y + r == 0 || y + r > h;
                        let values = if let Some(co) = &co {
                            // SAFETY: one complete normalized row belongs to each task.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(ptr.pointer().add(r * pitch), pitch)
                            };
                            if padding {
                                dst.fill(0.);
                                return;
                            }
                            if y == 0 || r >= 2 {
                                // SAFETY: equal-sized, disjoint rows with k channels and whole-frame coefficients.
                                let peak = unsafe {
                                    gn_apply_inner::<true>(
                                        src().as_ptr(),
                                        dst.as_mut_ptr(),
                                        pitch,
                                        k,
                                        co,
                                        true,
                                    )
                                };
                                max.fetch_max(peak as usize, Ordering::Relaxed);
                                return;
                            }
                            &*dst
                        } else {
                            // Nearest-neighbor repetition leaves the peak unchanged.
                            if padding {
                                return;
                            }
                            src()
                        };
                        // Positive IEEE bit patterns sort as integers, including NaN
                        // above infinity. Every row is checked before quantizing.
                        let peak = values.iter().map(|x| x.abs().to_bits()).max().unwrap();
                        max.fetch_max(peak as usize, Ordering::Relaxed);
                    });
                    cx.par.check().map_err(|e| e.to_string())?;
                    let peak = f32::from_bits(max.into_inner() as u32);
                    if !peak.is_finite() {
                        return Err("invalid VAE activation range".into());
                    }
                    let scale = peak.max(1e-20) / 127.;
                    norm_time += norm_start.elapsed();
                    band_scales.borrow_mut().push(scale);
                    let pack_start = Instant::now();
                    if half {
                        // Two aligned FP32 arrays follow the activation plane.
                        let values = scales
                            .iter()
                            .map(|v| v * scale)
                            .chain(conv.b.iter().copied().cycle());
                        for (dst, v) in input[(rows + 2) * pitch..]
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(values)
                        {
                            dst.copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    let raw = co.is_none().then(|| input_plane.data());
                    let ptr = SendPtr(input.as_mut_ptr());
                    cx.par.run(rows + 2 - 2 * skip, &|r| {
                        let r = r + skip;
                        let row_ptr = ptr.pointer();
                        // SAFETY: each task packs its disjoint row before DMA.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(row_ptr.add(r * pitch), pitch)
                        };
                        if let Some(src) = raw {
                            if y + r == 0 || y + r > h {
                                dst.fill(128);
                            } else {
                                let off = (y + r - 1) * pitch;
                                pack_row(&src[off..][..pitch], dst, k, scale.recip());
                            }
                        } else {
                            pack_row(&normed[r * pitch..][..pitch], dst, k, scale.recip());
                        }
                    });
                    cx.par.check().map_err(|e| e.to_string())?;
                    pack_time += pack_start.elapsed();
                }
                prepared = Some(Instant::now());
                Ok(())
            },
            |output| {
                consumed = Some(Instant::now());
                let mut plane = source.borrow_mut();
                for (index, output) in output
                    .chunks_exact(wire * rows * factor * factor)
                    .enumerate()
                {
                    let y = first + index * rows;
                    let scale = band_scales.borrow()[index];
                    let ptr = SendPtr(if owned {
                        plane.d.as_mut_ptr()
                    } else {
                        d.as_mut_ptr()
                    });
                    cx.par.run(rows * factor, &|r| {
                        let off = (y * factor + r) * out_pitch * factor;
                        // SAFETY: each task owns one complete destination row.
                        // Both horizontal phases are processed by that same task.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                ptr.pointer().add(off),
                                out_pitch * factor,
                            )
                        };
                        if kind == VaeBand::Up2xPhase {
                            oxn::tiles::halfs_to_f32s(
                                half_slice(&output[r * 2 * wire..][..2 * wire]),
                                dst,
                            );
                            return;
                        }
                        for dx in 0..factor {
                            let phase = (r % factor) * factor + dx;
                            let pos = (r * factor + dx) * wire;
                            if half {
                                // SAFETY: rpcmem starts aligned and every phase stride is
                                // a multiple of 128 bytes. All u16 bit patterns are valid.
                                assert!(output.as_ptr().cast::<u16>().is_aligned());
                                let src = unsafe {
                                    std::slice::from_raw_parts(
                                        output[pos..][..wire].as_ptr().cast::<u16>(),
                                        out_pitch,
                                    )
                                };
                                if folded {
                                    for (pixel, values) in
                                        dst.chunks_exact_mut(2 * n).zip(src.chunks_exact(n))
                                    {
                                        oxn::tiles::halfs_to_f32s(
                                            values,
                                            &mut pixel[dx * n..][..n],
                                        );
                                    }
                                } else {
                                    oxn::tiles::halfs_to_f32s(src, dst);
                                    if let Some(res) = residual {
                                        for (v, r) in
                                            dst.iter_mut().zip(&res.data()[off..][..out_pitch])
                                        {
                                            *v += r;
                                        }
                                    }
                                }
                                continue;
                            }
                            unpack_row(
                                &output[pos..][..3 * out_pitch],
                                dst,
                                &conv.b,
                                &scales[phase * n..][..n],
                                scale,
                                residual.map(|s| &s.data()[off..][..out_pitch]),
                                folded.then_some(dx),
                            );
                        }
                    });
                }
            },
        )?;
        first += count * rows;
        device_us += u64::from(us);
        let ready = prepared.unwrap();
        let returned = consumed.unwrap();

        rpc_time += returned - ready;
        unpack_time += returned.elapsed();
        cx.par.check().map_err(|e| e.to_string())?;
    }
    if cx.profile {
        eprintln!(
            "vae_hmx width={w} channels={k} device_us={device_us} total_us={} weight_pack_us={} groupnorm_silu_us={} host_pack_us={} rpc_wait_us={} host_unpack_us={} factor={factor} kind={kind:?}",
            start.elapsed().as_micros(),
            weight_pack.as_micros(),
            norm_time.as_micros(),
            pack_time.as_micros(),
            rpc_time.as_micros().saturating_sub(device_us as u128),
            unpack_time.as_micros()
        );
    }
    if owned {
        d = std::mem::take(&mut x.d);
        d.truncate(h * out_pitch);
    }
    Ok(F {
        d,
        c: n,
        w: w * factor,
        h: h * factor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_moments_match_expanded_rows() {
        let cx = Ctx::new(2, 32, true, false);
        for c in [128, 256, 512] {
            let (h, w) = (8, 64);
            let raw: Vec<_> = (0..h * w * c)
                .map(|i| oxn::tiles::f32_to_half((i % 177) as f32 / 13. - 5.))
                .collect();
            let mut x = F {
                h,
                w,
                c,
                d: vec![0.; raw.len()],
            };
            oxn::tiles::halfs_to_f32s(&raw, &mut x.d);
            assert_eq!(half_moments(&raw, h, w, c, &cx), gn_rows(&x, &cx));
        }
    }

    #[test]
    fn tile_interleave_signed_bytes_and_residual() {
        let k = 128;
        let x: Vec<_> = (0..128 * k).map(|i| (i % 255) as f32 - 127.).collect();
        let mut a = vec![0; x.len()];
        pack_row(&x, &mut a, k, 1.);
        let mut b = vec![0; 3 * x.len()];
        for m in 0..128 {
            for c in 0..k {
                let tile = m / 64 * (k / 32) + c / 32;
                let lane = m % 64 / 4 * 128 + c % 32 * 4 + m % 4;
                let val = x[m * k + c] as i32;
                assert_eq!(i32::from(a[tile * 2048 + lane]), val + 128);
                for (pass, byte) in (val * 65537).to_le_bytes()[..3].iter().enumerate() {
                    b[tile * 6144 + pass * 2048 + lane] = *byte;
                }
            }
        }
        let mut out = vec![0.; x.len()];
        unpack_row(&b, &mut out, &vec![1.; k], &vec![1.; k], 1., Some(&x), None);
        assert!(out.iter().zip(x).all(|(y, v)| *y == v * 65538. + 1.));
    }

    #[test]
    fn folded_readout_interleaves_phases() {
        let k = 128;
        let mut dst = vec![0.; 128 * k];
        for dx in 0..2 {
            let mut src = vec![0; 3 * 64 * k];
            for block in src.as_chunks_mut::<6144>().0 {
                block[..2048].fill(1 + dx as u8);
            }
            unpack_row(
                &src,
                &mut dst,
                &vec![0.; k],
                &vec![1.; k],
                1.,
                None,
                Some(dx),
            );
        }
        for (i, pixel) in dst.chunks_exact(k).enumerate() {
            assert!(pixel.iter().all(|&v| v == (1 + i % 2) as f32));
        }
    }

    #[test]
    fn phase_filter_and_reduction_sizes() {
        let k = 256;
        for (kernel, n, folded) in [(1, 128, false), (3, 128, false), (3, 256, true)] {
            let mut w = vec![0.; kernel * kernel * k * n];
            w[((n - 1) * k + 3) * kernel * kernel + kernel * kernel / 2] = 1.;
            let conv = Conv::new(w, vec![0.; n], n, k, kernel);
            let (buf, scales) = filter(&conv, folded).unwrap();
            assert!(conv.wp.get().is_none() && conv.wup.get().is_none());
            let phases = if folded { 4 } else { 1 };
            let taps = if folded { 4 } else { kernel * kernel };
            assert_eq!(buf.len(), phases * n * (taps * k + 24));
            for phase in 0..phases {
                let oc = (phase + 1) * n - 1;
                let tap = if folded { 3 - phase } else { taps / 2 };
                let off = (oc / 32 * taps + tap) * (k / 4) * 128 + oc % 32 * 4 + 3;
                assert_eq!(buf[off], 127);
                assert_eq!(scales[oc], 1. / 127.);
            }
        }
    }

    #[test]
    fn filter_tap_order_and_zero_point() {
        let k = 128;
        let mut w = vec![0.; 9 * k * k];
        w[(75 * k + 97) * 9 + 7] = -1.;
        let conv = Conv::new(w, vec![0.; k], k, k, 3);
        let (buf, scales) = filter(&conv, false).unwrap();
        assert_eq!(
            buf[((2 * 9 + 7) * k + 97) / 4 * 128 + 11 * 4 + 1] as i8,
            -127
        );
        assert_eq!(scales[75], 1. / 127.);
        for p in 0..3 {
            let off = 9 * k * k + 2 * 768 + p * 256 + 128 + 11 * 4;
            assert_eq!(
                i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
                128 * 127
            );
        }
    }
}
