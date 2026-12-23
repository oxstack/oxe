//! Double-buffered Nano expert prefill. The reader pool owns repacking.
//! Only a completed bank enters normal-priority accelerator admission.
use super::*;
use crate::{
    cache::{Cache, Expert},
    graph::check_cancel,
    mxfp4,
};
use oxn::{BatchCmd, Buf, GemmW8a8Args, W8A8_LUT_BYTES};

const BLOCK: usize = 256;
const RECORD: usize = oxn::w8a8_kblk_col_bytes(BLOCK as u32);

#[derive(Clone, Copy)]
pub(crate) struct Config {
    min: usize,
    percent: usize,
}
impl Config {
    pub fn read(get: impl Fn(&str) -> Option<String>) -> Result<Option<Self>> {
        match get("OXE_NEMO_HMX_EXPERTS").as_deref() {
            None | Some("0") => return Ok(None),
            Some("1") => (),
            _ => return Err("invalid OXE_NEMO_HMX_EXPERTS".into()),
        }
        let parse = |name: &str, default| match get(name) {
            None => Ok(default),
            Some(value) => value
                .parse::<usize>()
                .map_err(|_| format!("invalid {name}")),
        };
        let min = parse("OXE_NEMO_HMX_EXPERT_MIN_ROWS", MIN_ROWS)?;
        let percent = parse("OXE_NEMO_HMX_EXPERT_FRAC", 40)?;
        if min < MIN_ROWS || !(1..=100).contains(&percent) {
            return Err("Nano HMX experts require min rows >=64 and percentage 1..=100".into());
        }
        Ok(Some(Self { min, percent }))
    }
    pub fn hash(self, h: &mut blake3::Hasher) {
        h.update(b":experts:relu2t16:xu8:certified:768:1024:512:256:v2");
        h.update(&(self.min as u64).to_le_bytes());
        h.update(&(self.percent as u64).to_le_bytes());
    }
    pub fn select(self, ends: &[u16]) -> Vec<usize> {
        let count = |i: usize| usize::from(ends[i + 1] - ends[i]);
        let mut ids: Vec<_> = (0..ends.len() - 1)
            .filter(|&i| count(i) >= self.min)
            .collect();
        ids.sort_unstable_by_key(|&i| (std::cmp::Reverse(count(i)), i));
        ids.truncate(ids.len() * self.percent / 100);
        ids
    }
}

#[derive(Clone, Copy)]
struct Layout {
    k: usize,
    h: usize,
    matrix: usize,
    bank: usize,
    scratch: usize,
}
impl Layout {
    fn new(s: Shape) -> Result<Self> {
        // Validate before all products, tile rounding and wire conversions.
        if s.latent == 0
            || s.hidden == 0
            || s.latent > crate::NANO.latent
            || s.hidden > crate::NANO.hidden
            || !s.latent.is_multiple_of(32)
            || !s.hidden.is_multiple_of(32)
        {
            return Err("invalid Nano expert dimensions".into());
        }
        let k = s.latent.next_multiple_of(BLOCK);
        let h = s.hidden.next_multiple_of(BLOCK);
        let matrix = k / BLOCK * (h / 32) * RECORD;
        let bank = (2 * matrix + W8A8_LUT_BYTES).next_multiple_of(4096);
        let scratch = s.latent * s.hidden / 32 * 34 + 8 * 4096;
        Ok(Self {
            k,
            h,
            matrix,
            bank,
            scratch,
        })
    }
}
pub fn planned(s: Shape) -> Result<usize> {
    let l = Layout::new(s)?;
    Ok(2 * l.bank + l.scratch)
}

pub fn hot_bytes(s: Shape) -> Result<usize> {
    Ok(super::MOE_LAYERS * Layout::new(s)?.bank)
}

enum MatrixSource<'a> {
    Gguf(&'a [u8]),
    Split(&'a [u8], &'a [u8]),
    Transposed(&'a [u8], &'a [u8]),
}
impl MatrixSource<'_> {
    fn block(&self, n: usize, b: usize, o: usize, k: usize, dst: &mut [u8]) -> u8 {
        let index = n * (k / 32) + b;
        match *self {
            Self::Gguf(w) => {
                let p = &w[index * 17..][..17];
                for (j, v) in dst.iter_mut().enumerate() {
                    *v = (p[1 + j % 16] >> (4 * (j / 16))) & 15;
                }
                p[0]
            }
            Self::Split(w, scales) => {
                let p = &w[index * 16..][..16];
                for (j, v) in dst.iter_mut().enumerate() {
                    *v = (p[j / 2] >> (4 * (j % 2))) & 15;
                }
                scales[index]
            }
            Self::Transposed(scales, codes) => {
                let e = scales[b * o + n];
                for (j, v) in dst.iter_mut().enumerate() {
                    let p = codes[(b * 32 + j) * (o / 2) + n / 32 * 16 + n % 16];
                    *v = (p >> (4 * ((n / 16) % 2))) & 15;
                }
                e
            }
        }
    }
}

fn down_flags(block: usize) -> u32 {
    oxn::W8A8_F_X_TILES | oxn::W8A8_F_X_NONNEG | if block > BLOCK { oxn::W8A8_F_2PASS } else { 0 }
}

// Retry in the same bank. Smaller blocks need more metadata, so the
// original 256-wide allocation covers all candidates including padding.
fn pack(src: MatrixSource<'_>, o: usize, k: usize, up: bool, dst: &mut [u8]) -> Result<usize> {
    let candidates: &[usize] = if up { &[768] } else { &[1024, 512] };
    for &block in candidates {
        if k.is_multiple_of(block) && try_pack(&src, o, k, up, dst, block)? {
            return Ok(block);
        }
    }
    try_pack(&src, o, k, up, dst, BLOCK)?;
    Ok(BLOCK)
}

fn try_pack(
    src: &MatrixSource<'_>,
    o: usize,
    k: usize,
    up: bool,
    dst: &mut [u8],
    block: usize,
) -> Result<bool> {
    let tiles = o.next_multiple_of(BLOCK) / 32;
    let rejected = AtomicBool::new(false);
    let record = oxn::w8a8_kblk_col_bytes(block as u32);
    let bytes = tiles * k.div_ceil(block) * record;
    let limit = if up {
        (1 << 23) - 1
    } else {
        i32::from(i16::MAX) << oxn::w8a8_eff_shift(block as u32, down_flags(block), 0)
    };
    dst[..bytes]
        .par_chunks_exact_mut(record)
        .enumerate()
        .try_for_each(|(i, rec)| -> Result<()> {
            if rejected.load(Ordering::Relaxed) {
                return Ok(());
            }
            let first = i % tiles * 32;
            if first >= o {
                rec.fill(0);
                return Ok(());
            }
            let b0 = i / tiles * (block / 32);
            for lane in 0..32 {
                let mut codes = [[0u8; 32]; 32];
                let mut exponents = [0u8; 32];
                let mut peaks = [0u8; 32];
                let count = (k / 32 - b0).min(block / 32);
                let mut amax = 0f32;
                let (mut lo, mut hi) = (255, 0);
                for j in 0..count {
                    let e = src.block(first + lane, b0 + j, o, k, &mut codes[j]);
                    exponents[j] = e;
                    lo = lo.min(e);
                    hi = hi.max(e);
                    // MXFP4 magnitude codes are monotone. Dequantize only
                    // each block's peak to find the exact chunk maximum.
                    let peak = codes[j].iter().map(|c| c & 7).max().unwrap();
                    peaks[j] = peak;
                    amax = amax.max(mxfp4::dequant(e, peak));
                }
                // MXFP4 signed magnitudes are <=12. With <=3 exponent steps,
                // W1 fits exactly (12 << 3 = 96). Never assume that for W2.
                // Wide W2 can also use exact integers. Rebase each half
                // independently on retry. Keep the original 256-wide W2 scale.
                let exact = (up || block > BLOCK) && hi - lo <= 3;
                if up && block > BLOCK && !exact {
                    rejected.store(true, Ordering::Relaxed);
                    return Ok(());
                }
                let scale = if exact {
                    mxfp4::dequant(lo, 1)
                } else {
                    amax / 127.
                };
                if !amax.is_finite() || !scale.is_finite() || (scale == 0. && amax != 0.) {
                    return Err("invalid MXFP4 expert scale".into());
                }
                let mut bounds = oxn::hmx_cert::Bounds::default();
                let mut sum = 0i32;
                for (j, block) in codes[..block / 32].iter().enumerate() {
                    let mut table = [0i8; 16];
                    if j < count && scale != 0. {
                        let e = exponents[j];
                        if exact {
                            table = mxfp4::LUT.map(|q| q << (e - lo));
                        } else {
                            // Only eight magnitudes per exponent. Restrict the
                            // table to observed codes so absent high values
                            // cannot overflow when the actual peak is small.
                            for code in 1..=peaks[j] {
                                let q = (mxfp4::dequant(e, code) / scale).round();
                                if !(0.0..=127.0).contains(&q) {
                                    return Err("invalid MXFP4 expert weight".into());
                                }
                                table[code as usize] = q as i8;
                                table[code as usize + 8] = -(q as i8);
                            }
                        }
                    }
                    for (col, &c) in block.iter().enumerate() {
                        let q = table[c as usize];
                        sum += i32::from(q);
                        bounds.add(q);
                        rec[j * 1024 + oxn::wfmt::w8a8_wt_byte_idx(col, lane)] = q as u8;
                    }
                }
                // The raw unsigned dot must fit before zero-point correction.
                if block > BLOCK && !bounds.admits_peak(255, limit as u64) {
                    rejected.store(true, Ordering::Relaxed);
                    return Ok(());
                }
                let at = 32 * block + 4 * lane;
                rec[at..at + 4].copy_from_slice(&scale.to_le_bytes());
                rec[at + 128..at + 132].copy_from_slice(&(-128 * sum).to_le_bytes());
            }
            Ok(())
        })?;
    Ok(!rejected.into_inner())
}

struct Bank(Buf, [usize; 2], usize);
const TILE_ROWS: usize = 256;
const GROUP_TILES: usize = 16;

struct CachedPair {
    id: Option<usize>,
    bank: Bank,
}

struct Staging {
    hot: Vec<CachedPair>,
    commands: Vec<BatchCmd>,
    banks: [Bank; 2],
    scratch: memmap2::MmapMut,
}
pub(crate) struct Experts {
    pub config: Config,
    layout: Layout,
    multi_ffn: bool,
    staging: Mutex<Staging>,
}
impl Experts {
    pub fn new(ctx: &NpuCtx, config: Config, s: Shape) -> Result<Self> {
        let layout = Layout::new(s)?;
        let lut = oxn::w8a8_relu2t16_lut();
        let bank = |buf: Buf, offset: usize| -> Result<Bank> {
            if buf.len < offset + layout.bank || buf.slot as usize >= oxn::MAX_SLOTS - 1 {
                return Err("Nano HMX expert staging exceeds session".into());
            }
            // SAFETY: fresh mapping covers both matrices and the immutable LUT.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    lut.as_ptr(),
                    buf.ptr.add(offset + 2 * layout.matrix),
                    lut.len(),
                )
            };
            Ok(Bank(buf, [BLOCK; 2], offset))
        };
        let mut hot = Vec::new();
        if ctx.sessions() > 1 {
            // Two mappings keep each allocation under 128 MiB and leave a command slot.
            let half = super::MOE_LAYERS / 2;
            for _ in 0..2 {
                let buf = ctx.alloc_aux_buf(0, half * layout.bank)?;
                for i in 0..half {
                    hot.push(CachedPair {
                        id: None,
                        bank: bank(buf, i * layout.bank)?,
                    });
                }
            }
        }
        let scratch_bank = || bank(ctx.alloc_aux_buf(0, layout.bank)?, 0);
        Ok(Self {
            config,
            layout,
            multi_ffn: ctx.supports_multi_ffn(),
            staging: Mutex::new(Staging {
                hot,
                commands: Vec::with_capacity(2 * GROUP_TILES),
                banks: [scratch_bank()?, scratch_bank()?],
                scratch: memmap2::MmapMut::map_anon(layout.scratch).map_err(|e| e.to_string())?,
            }),
        })
    }
}

pub(crate) struct Sweep<'a> {
    pub layer: Layer<'a>,
    pub cache: &'a Cache,
    pub weights: &'a [Expert],
    pub latent: &'a Batch,
    pub cancel: Option<&'a AtomicBool>,
}

impl Sweep<'_> {
    fn prepare(
        &self,
        id: usize,
        bank: &mut Bank,
        scratch: &mut [u8],
        layout: Layout,
    ) -> Result<()> {
        check_cancel(self.cancel)?;
        let s = self.cache.shape();
        let (k, h) = (s.latent, s.hidden);
        let blocks = k * h / 32;
        // SAFETY: both banks are private to the live Slot. The pipeline joins
        // the previous submission before reusing this bank. Exclude its LUT.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(bank.0.ptr.add(bank.2), 2 * layout.matrix) };
        let (up, down) = dst.split_at_mut(layout.matrix);
        let mut cached = |a: &[u8], b: &[u8]| {
            let (scales, codes) = b.split_at(blocks);
            let (x, y) = rayon::join(
                || pack(MatrixSource::Gguf(a), h, k, true, up),
                || pack(MatrixSource::Transposed(scales, codes), k, h, false, down),
            );
            bank.1 = [x?, y?];
            Ok(())
        };
        let b = self.layer.1;
        if self.cache.resident(b, id) {
            let (a, b) = self.cache.weights(b, id);
            return cached(a, b);
        }
        let key = b * s.experts + id;
        if let Some(cache) = &self.cache.sidecar {
            if let Some(span) = cache.span(key) {
                if let Ok(range) = span.read_into(scratch) {
                    let bytes = &scratch[range];
                    if bytes.len() == blocks * 34 && cache.valid(key, bytes) {
                        let (a, b) = bytes.split_at(blocks * 17);
                        return cached(a, b);
                    }
                }
            }
        }
        // Cold misses read the checkpoint directly. No temporary CPU W2
        // transpose, sidecar writes or per-expert allocation.
        for ((codes, scales), (o, k, first, out)) in self.weights[id]
            .0
            .iter()
            .zip([(h, k, true, up), (k, h, false, down)])
        {
            let r = codes.read_into(scratch)?;
            let (data, rest) = scratch.split_at_mut(r.end.next_multiple_of(4096));
            let data = &data[r];
            let src = match scales {
                Some(scales) => {
                    let r = scales.read_into(rest)?;
                    if data.len() != blocks * 16 || r.len() != blocks {
                        return Err("invalid split expert".into());
                    }
                    MatrixSource::Split(data, &rest[r])
                }
                None if data.len() == blocks * 17 => MatrixSource::Gguf(data),
                None => return Err("invalid GGUF expert".into()),
            };
            bank.1[usize::from(!first)] = pack(src, o, k, first, out)?;
        }
        Ok(())
    }

    fn tile(
        &self,
        bank: &Bank,
        l: Layout,
        cmds: &mut Vec<BatchCmd>,
        routes: &[usize],
        dst: &mut [crate::Row],
    ) -> Result<()> {
        let slot = self.layer.0;
        let rt = slot.runtime.lock().map_err(|_| "HMX mutex poisoned")?;
        let ctx = &rt.ctx;
        // Match the v73 fused pair's row-major W1 input quantizer. Only
        // the private, nonnegative W2 input uses tiled FP16 quantization.
        let act = ctx.act_buf_info(0, 0)?;
        let t_pad = routes.len().next_multiple_of(32);
        let elements = t_pad * l.k;
        if 2 * elements > act.len {
            return Err("short HMX expert activation".into());
        }
        // SAFETY: exclusive, aligned session mapping covers the checked
        // extent. All CPU writes end before the synchronous submission.
        let input = unsafe { std::slice::from_raw_parts_mut(act.ptr.cast::<u16>(), elements) };
        for (&r, row) in routes.iter().zip(input.chunks_exact_mut(l.k)) {
            let src = &self.latent[r / 10];
            if src.len() > row.len() || src.iter().any(|x| !x.is_finite() || x.abs() > 65504.) {
                FAILED.store(true, Ordering::Release);
                return Err("invalid HMX expert input".into());
            }
            oxn::tiles::f32s_to_halfs(src, &mut row[..src.len()]);
            row[src.len()..].fill(0);
        }
        input[routes.len() * l.k..].fill(0);
        let out = ctx.out_buf_info(0)?;
        let lay = oxn::tiles::OutLayout {
            t_pad,
            o: l.k,
            nchunks: 1,
            ycol: false,
        };
        let mid = lay.bytes();
        if mid + 2 * lay.t_pad.min(TILE_ROWS) * l.h > out.len {
            return Err("short HMX expert output".into());
        }
        // Keep the same row-major tile order. Only the private edge is
        // recycled. Input and final output ranges are disjoint per pair.
        cmds.clear();
        for start in (0..t_pad).step_by(TILE_ROWS) {
            let offset = (2 * start * l.k) as u32;
            let up = GemmW8a8Args {
                x_off: offset,
                x_slot: act.slot,
                w_slot: bank.0.slot,
                w_off: bank.2 as u32,
                y_slot: out.slot,
                y_off: mid as u32,
                t: (t_pad - start).min(TILE_ROWS) as u32,
                k: l.k as u32,
                o: l.h as u32,
                k_blk: bank.1[0] as u32,
                ..Default::default()
            };
            let down = GemmW8a8Args {
                x_slot: out.slot,
                x_off: mid as u32,
                w_off: (bank.2 + l.matrix) as u32,
                y_off: offset,
                k: up.o,
                o: up.k,
                k_blk: bank.1[1] as u32,
                flags: down_flags(bank.1[1]),
                ..up
            };
            cmds.extend([
                BatchCmd::gemm_w8a8_relu2(&up, (bank.2 + 2 * l.matrix) as u32),
                BatchCmd::gemm_w8a8(&down),
            ]);
        }
        let result = slot.submit.install(|| ctx.run_vtcm_ffns(0, cmds));
        if result.is_err() && ctx.session_failed() {
            FAILED.store(true, Ordering::Release);
        }
        result?;
        for (i, row) in dst.iter_mut().enumerate() {
            // SAFETY: completed output covers lay and stays exclusive until return.
            if !unsafe { oxn::tiles::read_out_row_checked(out.ptr.cast(), &lay, i, 0, row) } {
                FAILED.store(true, Ordering::Release);
                return Err("nonfinite HMX expert output".into());
            }
        }
        Ok(())
    }

    pub fn run(
        &self,
        experts: &Experts,
        jobs: &[(usize, Vec<usize>)],
        mut dst: &mut [crate::Row],
    ) -> Result<()> {
        let mut staging = experts
            .staging
            .lock()
            .map_err(|_| "HMX expert staging poisoned")?;
        let Staging {
            hot,
            commands,
            banks: [mut_a, mut_b],
            scratch,
        } = &mut *staging;
        let (mut current, mut next) = (mut_a, mut_b);
        let l = experts.layout;
        // A cancellation flag requires a poll before every 256-row tile.
        let group = if self.cancel.is_none() && experts.multi_ffn {
            GROUP_TILES * TILE_ROWS
        } else {
            TILE_ROWS
        };
        // Slab profiles reserve one packed pair per layer for the busiest
        // expert. Its identity is the checkpoint layer and expert, independent
        // of CPU LFU placement. No memoization on the legacy two-bank path.
        let id = jobs[0].0;
        let hybrid = self
            .layer
            .0
            .mxfp4_experts
            .as_ref()
            .is_some_and(|mx| mx.mode.pools() > 0);
        let pinned = if hybrid {
            let entry = hot
                .get_mut(super::moe_index(self.layer.1)?)
                .ok_or("invalid hot expert layer")?;
            if entry.id.is_none() {
                self.prepare(id, &mut entry.bank, scratch, l)?;
                entry.id = Some(id);
            }
            (entry.id == Some(id)).then_some(&entry.bank)
        } else {
            None
        };
        if pinned.is_none() {
            self.prepare(id, current, scratch, l)?;
        }
        for (i, (_, routes)) in jobs.iter().enumerate() {
            let (rows, rest) = dst.split_at_mut(routes.len());
            dst = rest;
            let (run, pack) = rayon::join(
                || -> Result<()> {
                    for (tile, output) in routes.chunks(group).zip(rows.chunks_mut(group)) {
                        check_cancel(self.cancel)?;
                        self.layer.0.submit.project(Priority::Normal, || {
                            if FAILED.load(Ordering::Acquire) {
                                return Err("Nano HMX disabled after failure".into());
                            }
                            self.tile(
                                if i == 0 {
                                    pinned.unwrap_or(current)
                                } else {
                                    current
                                },
                                l,
                                commands,
                                tile,
                                output,
                            )
                        })?;
                    }
                    Ok(())
                },
                || match jobs.get(i + 1) {
                    Some((id, _)) => self.prepare(*id, next, scratch, l),
                    None => Ok(()),
                },
            );
            run?;
            pack?;
            std::mem::swap(&mut current, &mut next);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_and_budget() {
        let config = Config::read(|key| (key == "OXE_NEMO_HMX_EXPERTS").then(|| "1".into()))
            .unwrap()
            .unwrap();
        let bins = [0, 63, 127, 227, 355, 455, 520];
        assert_eq!(config.select(&bins), [3, 2]);
        assert_eq!(
            Config {
                percent: 100,
                ..config
            }
            .select(&bins),
            [3, 2, 4, 5, 1]
        );
        assert!(planned(Shape {
            hidden: usize::MAX,
            ..crate::NANO
        })
        .is_err());
        assert!(planned(crate::NANO).unwrap() < 17 << 20);
    }

    #[test]
    fn exact_up_and_wide_spread_down() {
        const K: usize = 512;
        const O: usize = 256;
        let mut raw = vec![0; K * O / 32 * 17];
        let mut packed = vec![0; oxn::w8a8_weight_bytes(O as u32, K as u32, 256)];
        for up in [true, false] {
            for (i, b) in raw.as_chunks_mut::<17>().0.iter_mut().enumerate() {
                b[0] = 108 + if up { (i % 4) as u8 } else { 2 * (i % 8) as u8 };
                for (j, x) in b[1..].iter_mut().enumerate() {
                    *x = (i * 19 + j * 37) as u8;
                }
            }
            pack(MatrixSource::Gguf(&raw), O, K, up, &mut packed).unwrap();
            if !up {
                let mut image = vec![0; raw.len()];
                mxfp4::PackedW2::pack(&raw, K, O).unwrap().store(&mut image);
                let (scales, codes) = image.split_at(K * O / 32);
                let mut transposed = vec![0; packed.len()];
                pack(
                    MatrixSource::Transposed(scales, codes),
                    O,
                    K,
                    false,
                    &mut transposed,
                )
                .unwrap();
                assert_eq!(transposed, packed);
            }
            for n in 0..O {
                let mut decoded = [0.; K];
                oxn::wfmt::w8a8_dequant_row(&packed, O, K, 256, false, n, &mut decoded);
                for (kb, chunk) in decoded.as_chunks::<256>().0.iter().enumerate() {
                    let original: [f32; 256] = std::array::from_fn(|j| {
                        let block = &raw[(n * K / 32 + kb * 8 + j / 32) * 17..];
                        mxfp4::dequant(block[0], (block[1 + j % 16] >> (4 * ((j / 16) % 2))) & 15)
                    });
                    let scale = original.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.;
                    for (x, &y) in original.into_iter().zip(chunk) {
                        assert_eq!(y, if up { x } else { (x / scale).round() * scale });
                    }
                }
            }
        }
    }

    #[test]
    fn unsigned_dot_certificate_boundaries() {
        for (k, extra) in [(1024, 15), (512, 7)] {
            let mut raw = vec![0; k * 17];
            let mut dst = vec![0; oxn::w8a8_weight_bytes(256, k as u32, 256)];
            // Last lane only, base magnitude 4, then raise selected
            // weights to 6 and 8. Both signs count toward the bound.
            let row = &mut raw[31 * k / 32 * 17..];
            for b in row.as_chunks_mut::<17>().0 {
                b[0] = 120;
                b[1..].fill(0xc4);
            }
            row[1..=extra / 2].fill(0xc5);
            row[9] = 0xc3;
            row[10] = 0xc5;
            let src = MatrixSource::Gguf(&raw);
            assert!(try_pack(&src, 32, k, false, &mut dst, k).unwrap());
            raw[31 * k / 32 * 17 + 9] = 0xc4;
            assert!(!try_pack(&MatrixSource::Gguf(&raw), 32, k, false, &mut dst, k).unwrap());
        }
    }

    #[test]
    fn certified_fused_expert_emulation() {
        let s = crate::NANO;
        let (k, h) = (s.latent, s.hidden);
        let rt = HmxRuntime::open(true, HmxPolicy::default(), &[]).unwrap();
        let slot = Slot::new(
            rt,
            Some(Config {
                min: 64,
                percent: 100,
            }),
            s,
        )
        .unwrap();
        let experts = slot.experts.as_ref().unwrap();
        let latent = vec![(0..k)
            .map(|i| (i as f32 % 17. - 6.) / 16.)
            .collect::<Vec<_>>()];
        let mut staging = experts.staging.lock().unwrap();
        let Staging {
            banks,
            scratch,
            commands,
            ..
        } = &mut *staging;
        let bank = &mut banks[0];
        for (expected, shift) in [(1024, 5), (512, 4), (256, 0)] {
            // W1 repeats the identity. One exponent outlier forces
            // fallback without changing the diagonal weight.
            let mut image = vec![0; k * h / 32 * 34];
            let (up, packed) = image.split_at_mut(k * h / 32 * 17);
            for (i, row) in up.chunks_exact_mut(k / 32 * 17).enumerate() {
                for b in row.as_chunks_mut::<17>().0 {
                    b[0] = 127;
                }
                let j = i % k;
                row[j / 32 * 17 + 1 + j % 16] = 2 << (4 * ((j / 16) % 2));
            }
            if expected == 256 {
                up[17] = 131;
            }
            let mid: Vec<_> = (0..h)
                .map(|i| (16. * (latent[0][i % k].max(0.) / 16.).tanh()).powi(2))
                .collect();
            let mut down = vec![0; packed.len()];
            let mut reference = vec![0f32; k];
            for (n, row) in down.chunks_exact_mut(h / 32 * 17).enumerate() {
                for (b, block) in row.as_chunks_mut::<17>().0.iter_mut().enumerate() {
                    // With alternating exponents, 3 * (512 + 2*512)
                    // fails at 1024 but 3 * 512 fits after rebasing.
                    let e = 115 + u8::from(expected != 1024 && b / 16 % 2 == 1);
                    let mag = if expected == 256 && n == k - 1 {
                        7
                    } else {
                        2 + (n % 2) as u8
                    };
                    let code = mag + if (n + b) % 5 == 0 { 8 } else { 0 };
                    block[0] = e;
                    block[1..].fill(code * 17);
                    for &v in &mid[b * 32..][..32] {
                        reference[n] += v * mxfp4::dequant(e, code);
                    }
                }
            }
            mxfp4::PackedW2::pack(&down, h, k).unwrap().store(packed);
            let mut cache = Cache::new(s, 1).unwrap();
            cache.admit_hint(0, &image);
            let sweep = Sweep {
                layer: Layer(&slot, 0),
                cache: &cache,
                weights: &[],
                latent: &latent,
                cancel: None,
            };
            sweep.prepare(0, bank, scratch, experts.layout).unwrap();
            assert_eq!(bank.1, [if expected == 256 { 256 } else { 768 }, expected]);
            let flags = down_flags(expected);
            assert_eq!(flags & oxn::W8A8_F_2PASS != 0, shift != 0);
            if shift != 0 {
                assert_eq!(oxn::w8a8_eff_shift(expected as u32, flags, 0), shift);
            }
            let mut out = vec![vec![0.; k]];
            sweep
                .tile(bank, experts.layout, commands, &[0], &mut out)
                .unwrap();
            let dot = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| f64::from(*x) * f64::from(*y))
                    .sum::<f64>()
            };
            let y = &out[0];
            let cos = dot(y, &reference) / (dot(y, y) * dot(&reference, &reference)).sqrt();
            assert!(cos >= 0.9999, "block {expected}: {cos}");
        }
    }
}
