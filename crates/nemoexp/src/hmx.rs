//! Set A and B prefill with a single dedicated FastRPC submitter.
pub(crate) mod experts;
pub(crate) mod gdp;
pub(crate) mod mxfp4_hmx;
use crate::stats::Stats;
use crate::{
    descriptor::{Descriptor, Ffn, Mixer},
    weights::{HmxPolicy, Matrix},
    Batch, Result, Shape,
};
use oxn::{
    linear::{NpuConfig, NpuCtx, NpuLinear, WeightRows},
    wfmt::{DenseWFmt, WFmt},
};
use rayon::prelude::*;
use std::time::Instant;
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Condvar, Mutex,
    },
};

pub(crate) const MIN_ROWS: usize = 64;
const SLAB: usize = 128 << 20;
const ACT: usize = 32 << 20;
const OUT: usize = 48 << 20;
const COMMANDS: usize = oxn::FULL_PASS_MAX * size_of::<oxn::BatchCmd>();
const GROUP: [&str; 4] = ["attn_q", "attn_k", "attn_v", "attn_gate"];
static FAILED: AtomicBool = AtomicBool::new(false);

fn geometry(o: usize, k: usize, wide: bool) -> (usize, usize, u32) {
    let k = k.next_multiple_of(64);
    // Avoid the measured 2048 UDMA cliff. Other widths retain the safe divisor.
    let blk = match (wide, k) {
        (true, 3072) => 1536,
        (true, 4096 | 12288) => 1024,
        _ => (1..=8)
            .rev()
            .map(|i| i * 64)
            .find(|&b| k.is_multiple_of(b))
            .unwrap(),
    };
    (o.next_multiple_of(32), k, blk as u32)
}

// Only the validated Nano descriptor and the internal test fixture reach here.
pub(crate) type Placement = (usize, &'static str, usize, usize);
pub(crate) fn matrices(desc: &Descriptor, s: Shape) -> Vec<Placement> {
    let mut list = vec![];
    for (b, block) in desc.trunk.iter().enumerate() {
        if block.mixer == Mixer::Gdp {
            let (k, v) = (s.heads * s.dk, s.heads * s.dv);
            for (name, o) in GROUP.into_iter().zip([k, 3 * k, 3 * v, v]) {
                list.push((b, name, o, s.d));
            }
            list.push((b, "attn_output", s.d, v));
        }
        let (up, down, n) = match block.ffn {
            Ffn::None => continue,
            Ffn::Dense => ("ffn_up", "ffn_down", s.dense),
            Ffn::Moe => {
                list.extend([
                    (b, "ffn_latent_down", s.latent, s.d),
                    (b, "ffn_latent_up", s.d, s.latent),
                ]);
                ("ffn_up_shexp", "ffn_down_shexp", s.hidden)
            }
        };
        list.extend([(b, up, n, s.d), (b, down, s.d, n)]);
    }
    list
}
const MOE_LAYERS: usize = 28;
fn moe_index(layer: usize) -> Result<usize> {
    static MAP: std::sync::OnceLock<[Option<usize>; 40]> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        let mut i = 0;
        crate::descriptor::Descriptor::nano().trunk.map(|b| {
            (b.ffn == Ffn::Moe).then(|| {
                i += 1;
                i - 1
            })
        })
    })
    .get(layer)
    .copied()
    .flatten()
    .ok_or_else(|| "expected Nano MoE layer".into())
}
pub(crate) fn planned(list: &[Placement], wide: bool) -> usize {
    // Each record is 32 rows of K_blk INT8 weights and 256 bytes of metadata.
    let bytes: usize = list
        .iter()
        .copied()
        .map(|(_, _, o, k)| {
            let (o, k, blk) = geometry(o, k, wide);
            oxn::w8a8_weight_bytes(o as u32, k as u32, blk)
        })
        .sum();
    bytes.next_multiple_of(SLAB) + ACT + OUT + COMMANDS
}

fn hash_readout(hash: &mut blake3::Hasher, k_blk: u32, two_pass: bool, shift: Option<u32>) {
    hash.update(&k_blk.to_le_bytes());
    hash.update(&[two_pass as u8]);
    hash.update(&shift.unwrap_or(u32::MAX).to_le_bytes());
}

struct Rows<'a>(&'a Matrix, Option<usize>);
impl WeightRows for Rows<'_> {
    fn shape(&self) -> (usize, usize) {
        let (o, k, _) = geometry(self.0.rows, self.0.cols, false);
        (o, k)
    }
    fn read_row(&self, i: usize, dst: &mut [f32]) -> Result<()> {
        let m = self.0;
        dst.fill(0.);
        if i < m.rows {
            let src = if let Some(h) = self.1 {
                let n = m.rows / (3 * h);
                let j = i / n;
                ((j % h) * 3 + j / h) * n + i % n
            } else {
                i
            };
            m.row(src, &mut dst[..m.cols]);
            if dst.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite HMX weight".into());
            }
        }
        Ok(())
    }
}

pub(crate) struct HmxRuntime {
    policy: HmxPolicy,
    layers: Vec<HashMap<&'static str, (NpuLinear, usize, usize)>>,
    ctx: NpuCtx,
    pub(crate) dsa: bool,
    pub(crate) dsa_stream: bool,
    pub(crate) mxfp4_moe: bool,
    pub(crate) gdp_hvx: gdp::Mode,
    submit: Arc<Submit>,
    pub fused: bool,
}
impl HmxRuntime {
    pub fn open(emu: bool, policy: HmxPolicy, list: &[Placement]) -> Result<Self> {
        Self::open_with_caps(
            emu,
            policy,
            list,
            oxn::CAP_W8A8_RELU2
                | oxn::CAP_W8A8_XU8
                | oxn::CAP_MULTI_FFN
                | oxn::CAP_VTCM_FFN
                | oxn::CAP_DSA
                | oxn::CAP_DSA_STREAM
                | oxn::CAP_VTCM_DRAFT
                | oxn::CAP_CERT_INT
                | oxn::CAP_NEMO_MXFP4_MOE
                | oxn::CAP_NEMO_GDP,
        )
    }
    pub fn open_with_caps(
        emu: bool,
        policy: HmxPolicy,
        list: &[Placement],
        extra: u32,
    ) -> Result<Self> {
        Self::open_sessions(emu, policy, list, extra, 1)
    }

    pub fn open_sessions(
        emu: bool,
        policy: HmxPolicy,
        list: &[Placement],
        extra: u32,
        sessions: usize,
    ) -> Result<Self> {
        if FAILED.load(Ordering::Acquire) {
            return Err("Nano HMX disabled after failure".into());
        }
        if sessions > 1 && emu {
            return Err("Nano slab pools require a physical device".into());
        }
        let mut backend: Box<dyn oxn::Backend> = if emu {
            Box::new(oxn::emu::Emu::with_moe_caps(
                8 << 20,
                1,
                oxn::CAP_BATCH | oxn::CAP_FULL_PASS | oxn::CAP_GEMM_W8A8 | extra,
            ))
        } else {
            #[cfg(feature = "npu-device")]
            {
                Box::new(oxn::device::Device::open(sessions)?)
            }
            #[cfg(not(feature = "npu-device"))]
            return Err("Nano HMX requires npu-device".into());
        };
        let request_dsa = std::env::var("OXE_NEMO_HMX_DSA").as_deref() == Ok("1");
        let dsa = request_dsa && backend.supports_dsa();
        if request_dsa && !dsa {
            eprintln!("nemoexp: missing OXN_CAP_DSA, using CPU attention");
        }
        let dsa_stream = dsa && backend.supports_dsa_stream();
        let mxfp4_moe = backend.supports_nemo_mxfp4_moe()
            && (backend.vtcm_bytes() as u64)
                >= oxn::nemo_mxfp4_vtcm_min(crate::NANO.latent as u32, crate::NANO.hidden as u32);
        let gdp_mode = gdp::Mode::read(|k| std::env::var(k).ok())?;
        let gdp_hvx = if backend.supports_nemo_gdp() {
            gdp_mode
        } else {
            gdp::Mode::Off
        };
        if gdp_mode == gdp::Mode::Prefill && gdp_hvx == gdp::Mode::Off {
            return Err("GDP prefill requires OXN_CAP_NEMO_GDP".into());
        }
        if gdp_mode != gdp::Mode::Off && gdp_hvx == gdp::Mode::Off {
            eprintln!(
                "nemoexp: GDP requested but backend lacks OXN_CAP_NEMO_GDP; falling back to CPU"
            );
        }
        let fused = backend.supports_w8a8_relu2()
            && backend.supports_w8a8_xu8()
            && backend.supports_vtcm_ffn()
            && backend.vtcm_bytes() >= (4 << 20) + oxn::W8A8_LUT_BYTES as u32;
        let budget = planned(list, policy.wide);
        let mut ctx = NpuCtx::single_activation(
            backend,
            NpuConfig {
                // NpuCtx divides this placement cap evenly. Only PD 0 holds dense weights.
                budget_bytes: (budget - ACT - OUT - COMMANDS) * sessions,
                kc_max: 0,
                ycol: true,
                pack_threads: 0,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 0,
                audit: false,
                act_bytes: ACT,
                out_bytes: OUT,
            },
        )?;
        if !ctx.full_pass_enabled() || !ctx.supports_w8a8() {
            return Err("Nano requires W8A8 full pass".into());
        }
        ctx.alloc_batch_cmd_buf(0)?;
        let mut lens = vec![];
        for &(_, _, o, k) in list {
            let (o, k, k_blk) = geometry(o, k, policy.wide);
            let fmt = DenseWFmt::W8A8 {
                k_blk,
                fwht64: true,
                two_pass: false,
            };
            lens.extend(
                ctx.linear_blob_lens(o, k, fmt, 1)
                    .ok_or("invalid HMX geometry")?,
            );
        }
        // Preflight the whole set together. This includes all four GDP siblings
        // and prevents partial placement on machines with insufficient mappings.
        if ctx.reserve_session_for_blobs(Some(0), &lens)? != Some(0)
            || ctx.stats().allocated_bytes > budget + (sessions - 1) * (ACT + OUT + COMMANDS)
        {
            return Err("Nano HMX exceeds planned session".into());
        }
        Ok(Self {
            policy,
            ctx,
            fused,
            dsa,
            dsa_stream,
            mxfp4_moe,
            gdp_hvx,
            submit: Arc::new(Submit::new()?),
            layers: vec![HashMap::new(); 40],
        })
    }

    // The graph supplies at most one 1024-row mixer tile. All planes together
    // fit in the 32 MiB ACT buffer without another RPC slot (4096 keys resident,
    // or up to ACT capacity when the skeleton advertises OXN_CAP_DSA_STREAM).
    fn dsa_act_bytes(n: usize, m: usize) -> usize {
        n * 1280 + m * 9216 + (m * 16).next_multiple_of(128)
    }
    fn dsa_tile(
        &mut self,
        kv: &crate::graph::Kv,
        q: &mut Batch,
        iq: &Batch,
        proj: &Batch,
        stats: &mut Stats,
    ) -> Result<()> {
        use half::f16;
        let start = Instant::now();
        let n = kv.index.len() / 128;
        let m = q.len();
        let max_n = if self.dsa_stream {
            oxn::DSA_STREAM_MAX_N as usize
        } else {
            oxn::DSA_MAX_N as usize
        };
        if !self.dsa
            || !(1..=1024).contains(&m)
            || !(m..=max_n).contains(&n)
            || Self::dsa_act_bytes(n, m) > ACT
            || kv.rows.len() != n * 512
            || kv.index.len() != n * 128
            || (n > 2048 && (iq.len() != m || proj.len() != m))
        {
            return Err("invalid Nano DSA geometry".into());
        }
        let a = self.ctx.act_buf_info(0, 0)?;
        let o = self.ctx.out_buf_info(0)?;
        let v = n * 512;
        let idxk = 2 * v;
        let query = idxk + n * 256;
        let idxq = query + m * 8192;
        let weights = idxq + m * 1024;
        let bytes = weights + (m * 16).next_multiple_of(128);
        if bytes > a.len || m * 8192 > o.len {
            return Err("short DSA staging buffer".into());
        }
        // SAFETY: exclusive runtime on the submit thread, checked mapped extent.
        // ACT is 128-byte aligned and the borrow ends before the synchronous RPC.
        let act = unsafe { std::slice::from_raw_parts_mut(a.ptr.cast::<f16>(), bytes / 2) };
        let (keys, values) = act[..idxk / 2].split_at_mut(v / 2);
        keys.par_chunks_exact_mut(256)
            .zip(values.par_chunks_exact_mut(256))
            .zip(kv.rows.par_chunks_exact(512))
            .with_min_len(32)
            .for_each(|((k, v), row)| {
                k.copy_from_slice(&row[..256]);
                v.copy_from_slice(&row[256..]);
            });
        act[idxk / 2..query / 2].copy_from_slice(&kv.index);
        let pack = |dst: &mut [f16], src: &Batch, width: usize| -> Result<()> {
            dst.par_chunks_exact_mut(width)
                .zip(src.par_iter())
                .with_min_len(8)
                .try_for_each(|(row, input)| {
                    if input.len() != width {
                        return Err("invalid DSA query".into());
                    }
                    half::slice::HalfFloatSliceExt::convert_from_f32_slice(row, input);
                    Ok(())
                })
        };
        pack(&mut act[query / 2..idxq / 2], q, 4096)?;
        act[weights / 2..].fill(f16::ZERO);
        if n > 2048 {
            pack(&mut act[idxq / 2..weights / 2], iq, 512)?;
            for (dst, p) in act[weights / 2..]
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(proj)
            {
                if p.len() != 4 {
                    return Err("invalid DSA projection".into());
                }
                for (pair, x) in dst.as_chunks_mut::<2>().0.iter_mut().zip(p) {
                    pair[0] = f16::from_bits(x.to_bits() as u16);
                    pair[1] = f16::from_bits((x.to_bits() >> 16) as u16);
                }
            }
        } else {
            act[idxq / 2..weights / 2].fill(f16::ZERO);
        }
        let params = oxn::DsaParams {
            q_slot: a.slot,
            q_off: query as u32,
            kv_slot: a.slot,
            k_off: 0,
            v_off: v as u32,
            idxk_off: idxk as u32,
            idx_slot: a.slot,
            idxq_off: idxq as u32,
            proj_off: weights as u32,
            o_slot: o.slot,
            o_off: 0,
            nq: m as u32,
            nkv: n as u32,
            q_pos0: (n - m) as u32,
            top_k: oxn::DSA_TOPK,
            flags: oxn::DsaFlags::CAUSAL,
        };
        let ctx = &mut self.ctx;
        self.submit.mark_vtcm_evicted();
        let timing = self.submit.install(move || ctx.dsa(&params))?;
        // SAFETY: OUT has the checked length above and the RPC has completed.
        let out = unsafe { std::slice::from_raw_parts(o.ptr.cast::<f16>(), m * 4096) };
        if out.iter().any(|v| !v.is_finite()) {
            FAILED.store(true, Ordering::Release);
            return Err("nonfinite DSA output".into());
        }
        for (row, src) in q.iter_mut().zip(out.as_chunks::<4096>().0) {
            half::slice::HalfFloatSliceExt::convert_to_f32_slice(&src[..], row);
        }
        stats.hmx_dsa += start.elapsed();
        stats.hmx_dsa_dsp_us += u64::from(timing.dsp_us);
        Ok(())
    }

    pub fn add(
        &mut self,
        b: usize,
        key: &'static str,
        m: &Matrix,
        rank: Option<usize>,
    ) -> Result<()> {
        let (_, _, blk) = geometry(m.rows, m.cols, self.policy.wide);
        let rows = Rows(m, rank);
        let name = format!("blk.{b}.{key}");
        let lin = if self.policy.wide {
            self.ctx
                .add_certified_w8a8(&name, &rows, blk, true, self.policy.two_pass, 0)?
        } else {
            self.ctx
                .add_linear_w8a8_rows_on_session(&name, &rows, blk, true, false, Some(0))?
        }
        .ok_or("HMX placement failed")?;
        self.layers[b].insert(key, (lin, m.rows, m.cols));
        Ok(())
    }

    pub fn hash_readouts(&self, hash: &mut blake3::Hasher, list: &[Placement]) {
        if self.policy.wide {
            for &(b, key, _, _) in list {
                let lin = &self.layers[b][key].0;
                let DenseWFmt::W8A8 {
                    k_blk, two_pass, ..
                } = lin.dense_fmt()
                else {
                    unreachable!()
                };
                hash_readout(hash, k_blk, two_pass, lin.certified_shift());
            }
        }
    }

    pub fn check(&self, list: &[Placement]) -> Result<()> {
        if self.ctx.stats().allocated_bytes
            > planned(list, self.policy.wide) + (self.ctx.sessions() - 1) * (ACT + OUT + COMMANDS)
        {
            return Err("Nano HMX exceeded planned allocation".into());
        }
        for &(b, key, o, k) in list {
            let placed = self.layers[b]
                .get(key)
                .map(|(_, rows, cols)| (*rows, *cols));
            if placed != Some((o, k)) {
                return Err(format!("Nano HMX placement mismatch at blk.{b}.{key}"));
            }
        }
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn calls(&self) -> u64 {
        self.ctx.stats().calls
    }

    fn stream(&mut self, active: bool) {
        let ctx = &mut self.ctx;
        self.submit.install(move || {
            if active {
                ctx.nano_power(true);
            }
            ctx.prefill_stream(active);
            if !active {
                // Drain the stream first. A final dense projection may still
                // hold VTCM in a multi-session plan. Release that hold before
                // lowering votes on all PDs, retaining every mapped slab.
                let released = ctx.release_resmode();
                ctx.nano_power(false);
                if released.is_err() {
                    FAILED.store(true, Ordering::Release);
                }
            }
        });
    }

    fn project_group_into(
        &mut self,
        b: usize,
        names: &[&str],
        x: &[&[f32]],
        mut dst: Destination<'_>,
        stats: &mut Stats,
    ) -> Result<()> {
        let start = Instant::now();
        let mut group = vec![];
        let mut widths = vec![];
        for &name in names {
            let (lin, o, k) = self.layers[b].get(name).ok_or("missing HMX matrix")?;
            if x.iter().any(|r| r.len() != *k) {
                return Err("HMX input width mismatch".into());
            }
            group.push(lin);
            widths.push(*o);
        }
        let k = group[0].k;
        if x.is_empty() || x.len() > 1024 {
            return Err("invalid HMX tile".into());
        }
        let act = self.ctx.act_zero_pad(0, 0, x.len(), k, k)?;
        // act_zero_pad clears the last partial tile. Allocate scratch only
        // for matrices whose activation width requires column padding.
        let valid = x.par_chunks(32).enumerate().all(|(rt, rows)| {
            #[cfg(target_arch = "aarch64")]
            if rows.len() == 32 && rows[0].len() == k {
                let refs = std::array::from_fn(|i| rows[i]);
                // SAFETY: distinct complete tiles, no submission until all writes finish.
                return unsafe { act.put_scattered_checked(rt, &refs) };
            }
            if rows[0].len() == k {
                return rows.iter().enumerate().all(|(r, row)| {
                    // SAFETY: one writer per real row, no device access until join.
                    unsafe { act.put_checked(rt * 32 + r, 0, row) }
                });
            }
            let mut tile = vec![0.; 32 * k];
            for (dst, src) in tile.chunks_exact_mut(k).zip(rows) {
                dst[..src.len()].copy_from_slice(src)
            }
            // SAFETY: disjoint padded tiles inside the exclusive activation.
            unsafe { act.put_tile_rows_checked(rt, 0, k, &tile) }
        });
        if !valid {
            FAILED.store(true, Ordering::Release);
            return Err("invalid HMX activation".into());
        }
        stats.hmx_marshal_ns += start.elapsed().as_nanos();
        let ctx = &mut self.ctx;
        let submit = || {
            self.submit.install(move || {
                let before = ctx.stats().dsp_us;
                let outputs = if group.len() == 1 {
                    ctx.run(group[0], &act).map(|out| vec![out])
                } else {
                    ctx.run_w8a8_group(&group, &act)
                };
                (outputs, ctx.stats().dsp_us.saturating_sub(before))
            })
        };
        // Only host-owned storage is prepared during submission. The session
        // has one output bank, so no tile may be read until submit returns.
        let (outputs, dsp) = if let Destination::Rows(rows) = &mut dst {
            let ((result, done), ()) = rayon::join(
                || {
                    self.submit.mark_vtcm_evicted();
                    (submit(), Instant::now())
                },
                || {
                    **rows = (0..x.len())
                        .into_par_iter()
                        .map(|_| vec![0.; widths[0]])
                        .collect();
                },
            );
            // Count only exposed allocation time after submission.
            stats.hmx_marshal_ns += done.elapsed().as_nanos();
            result
        } else {
            self.submit.mark_vtcm_evicted();
            submit()
        };
        stats.hmx_dsp_ns += u128::from(dsp) * 1000;
        let outputs = outputs?;
        let start = Instant::now();
        let valid = match dst {
            Destination::Gdp(raw, gate) => {
                let (a, b) = rayon::join(
                    || unpack(&outputs[..3], &widths[..3], x.len(), raw),
                    || unpack(&outputs[3..], &widths[3..], x.len(), gate),
                );
                a && b
            }
            Destination::Flat(buf) => unpack(&outputs, &widths, x.len(), buf),
            Destination::Rows(rows) => {
                rows.par_chunks_mut(32).enumerate().all(|(rt, tile)| {
                    #[cfg(target_arch = "aarch64")]
                    if tile.len() == 32 {
                        let mut iter = tile.iter_mut();
                        let refs = std::array::from_fn(|_| iter.next().unwrap().as_mut_slice());
                        // SAFETY: completed output stays exclusive through the join.
                        unsafe {
                            return outputs[0].scattered_checked(rt, refs);
                        }
                    }
                    tile.iter_mut().enumerate().all(|(r, row)| {
                        // SAFETY: only real rows of the completed output are read.
                        unsafe { outputs[0].row_checked(rt * 32 + r, 0, row) }
                    })
                })
            }
        };
        stats.hmx_marshal_ns += start.elapsed().as_nanos();
        if !valid {
            FAILED.store(true, Ordering::Release);
            return Err("nonfinite HMX output".into());
        }
        Ok(())
    }
}

fn unpack(outputs: &[oxn::linear::NpuOut], widths: &[usize], rows: usize, dst: &mut [f32]) -> bool {
    let stride = widths.iter().sum::<usize>();
    assert_eq!(dst.len(), rows * stride);
    dst.par_chunks_mut(32 * stride)
        .enumerate()
        .all(|(rt, tile)| {
            let mut offset = 0;
            for (out, &width) in outputs.iter().zip(widths) {
                // SAFETY: exclusive runtime ownership lasts through this parallel join.
                // Each projection occupies disjoint columns of the same real token rows.
                #[cfg(target_arch = "aarch64")]
                if tile.len() == 32 * stride {
                    if !unsafe { out.tile_strided_checked(rt, width, stride, &mut tile[offset..]) }
                    {
                        return false;
                    }
                    offset += width;
                    continue;
                }
                for (r, row) in tile.chunks_exact_mut(stride).enumerate() {
                    // SAFETY: tail rows exclude padding and width is the original matrix height.
                    if !unsafe { out.row_checked(rt * 32 + r, 0, &mut row[offset..offset + width]) }
                    {
                        return false;
                    }
                }
                offset += width;
            }
            true
        })
}

enum Destination<'a> {
    Gdp(&'a mut [f32], &'a mut [f32]),
    Flat(&'a mut [f32]),
    Rows(&'a mut Batch),
}

#[derive(Clone, Copy)]
enum Priority {
    High,
    Normal,
}

// FIFO tickets within each class. Only the finite mixer chain can interrupt
// the normal queue, and only between complete projections.
#[derive(Default)]
struct Tickets {
    next: [u64; 2],
    served: [u64; 2],
    busy: bool,
    vtcm_evict_epoch: u64,
}

// Unique across reopened devices. The ticket mutex serializes publication.
fn next_epoch() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

struct Admission<'a>(&'a Submit, usize);
impl Drop for Admission<'_> {
    fn drop(&mut self) {
        let mut q = self.0.queue.lock().unwrap();
        q.served[self.1] += 1;
        q.busy = false;
        self.0.ready.notify_all();
    }
}

struct Submit {
    queue: Mutex<Tickets>,
    ready: Condvar,
    staging: rayon::ThreadPool,
    pool: Option<rayon::ThreadPool>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Submit {
    fn new() -> Result<Self> {
        let staging = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .thread_name(|i| format!("nemo-stage-{i}"))
            .build()
            .map_err(|e| e.to_string())?;
        let mut thread = None;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .spawn_handler(|worker| {
                thread = Some(
                    std::thread::Builder::new()
                        .name("nemo-hmx".into())
                        .spawn(move || worker.run())?,
                );
                Ok(())
            })
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            queue: Mutex::new(Tickets {
                vtcm_evict_epoch: next_epoch(),
                ..Tickets::default()
            }),
            ready: Condvar::new(),
            staging,
            pool: Some(pool),
            thread,
        })
    }
    // Admission covers activation packing through output readback: the DSP
    // has a single shared bank. Release *inside* the staging pool so a caller
    // stealing the other branch during install can never wait on its own stack.
    fn mark_vtcm_evicted(&self) {
        let mut q = self.queue.lock().unwrap();
        q.vtcm_evict_epoch = next_epoch();
    }
    fn project<T: Send>(&self, priority: Priority, f: impl FnOnce() -> T + Send) -> T {
        self.admit(priority, true, move |_| f())
    }
    fn project_checked<T: Send>(&self, priority: Priority, f: impl FnOnce() -> T + Send) -> T {
        self.admit(priority, false, move |_| f())
    }
    fn admit<T: Send>(
        &self,
        priority: Priority,
        evicts: bool,
        f: impl FnOnce(u64) -> T + Send,
    ) -> T {
        let class = priority as usize;
        let mut q = self.queue.lock().unwrap();
        let ticket = q.next[class];
        q.next[class] += 1;
        while q.busy
            || ticket != q.served[class]
            || (class == Priority::Normal as usize && q.next[0] != q.served[0])
        {
            q = self.ready.wait(q).unwrap();
        }
        q.busy = true;
        // Set A+B, expert and DSA projections can all overwrite the draft bank.
        if evicts {
            q.vtcm_evict_epoch = next_epoch();
        }
        let epoch = q.vtcm_evict_epoch;
        drop(q);
        let admission = Admission(self, class);
        self.staging.install(move || {
            let _guard = admission;
            f(epoch)
        })
    }
    fn install<T: Send>(&self, f: impl FnOnce() -> T + Send) -> T {
        self.pool.as_ref().unwrap().install(f)
    }
}
impl Drop for Submit {
    fn drop(&mut self) {
        drop(self.pool.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(crate) struct Slot {
    pub experts: Option<experts::Experts>,
    pub mxfp4_experts: Option<mxfp4_hmx::Mxfp4Experts>,
    pub(crate) dsa: bool,
    pub(crate) dsa_stream: bool,
    pub(crate) gdp_hvx: gdp::Mode,
    submit: Arc<Submit>,
    pub(crate) runtime: Mutex<HmxRuntime>,
}
impl Slot {
    pub(crate) fn with_draft_ctx<T: Send>(
        &self,
        run: impl FnOnce(&mut NpuCtx, u64) -> Result<T> + Send,
    ) -> Result<T> {
        self.submit.admit(Priority::High, false, move |epoch| {
            let mut rt = self.runtime.lock().map_err(|_| "HMX mutex poisoned")?;
            let ctx = &mut rt.ctx;
            self.submit.install(move || run(ctx, epoch))
        })
    }
    pub fn new(mut rt: HmxRuntime, config: Option<experts::Config>, s: Shape) -> Result<Self> {
        let experts = config
            .filter(|_| rt.fused)
            .map(|c| experts::Experts::new(&rt.ctx, c, s))
            .transpose()?;
        // Device open votes high even when a short first prompt will
        // bypass Stream::start. Enter the same idle state as a drained pass.
        rt.stream(false);
        Ok(Self {
            experts,
            mxfp4_experts: None,
            submit: rt.submit.clone(),
            dsa: rt.dsa,
            dsa_stream: rt.dsa_stream,
            gdp_hvx: rt.gdp_hvx,
            runtime: Mutex::new(rt),
        })
    }

    pub(crate) fn uses_prefill_device(&self, rows: usize) -> bool {
        rows >= MIN_ROWS
            || self.gdp_hvx.use_hvx(rows, true)
            || self
                .mxfp4_experts
                .as_ref()
                .is_some_and(|e| rows >= e.mode.min_rows())
    }

    pub fn with_mxfp4(mut self, mode: mxfp4_hmx::Mode, s: Shape) -> Result<Self> {
        if mode.enabled() {
            let attach = {
                let rt = self.runtime.lock().map_err(|_| "HMX mutex poisoned")?;
                rt.mxfp4_moe
                    .then(|| mxfp4_hmx::Mxfp4Experts::new(&rt.ctx, mode, s))
                    .transpose()?
            };
            self.mxfp4_experts = attach;
        }
        Ok(self)
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Layer<'a>(pub &'a Slot, pub usize);
impl Layer<'_> {
    pub(crate) fn integer_tiles(self, input: &[u8], out: &mut [i32]) -> bool {
        self.0.submit.project(Priority::Normal, move || {
            let Ok(mut rt) = self.0.runtime.lock() else {
                return false;
            };
            let ctx = &mut rt.ctx;
            self.0
                .submit
                .install(move || ctx.certified_tiles(input, out).is_ok())
        })
    }

    pub fn for_dsa(self, s: Shape, end: usize, m: usize) -> Option<Self> {
        let fits = end <= oxn::DSA_MAX_N as usize
            || (self.0.dsa_stream
                && end <= oxn::DSA_STREAM_MAX_N as usize
                && HmxRuntime::dsa_act_bytes(end, m) <= ACT);
        (self.0.dsa
            && fits
            && (1..=1024).contains(&m)
            && (s.q, s.att, s.idx, s.ih, s.top) == (16, 256, 128, 4, 2048))
            .then_some(self)
    }
    pub fn dsa(
        self,
        kv: &crate::graph::Kv,
        q: &mut Batch,
        iq: &Batch,
        proj: &Batch,
        stats: &mut Stats,
    ) -> Result<()> {
        self.0.submit.project_checked(Priority::High, move || {
            let mut rt = self.0.runtime.lock().map_err(|_| "HMX mutex poisoned")?;
            let result = rt.dsa_tile(kv, q, iq, proj, stats);
            if result.is_err() && rt.ctx.session_failed() {
                FAILED.store(true, Ordering::Release)
            }
            result
        })
    }

    fn run(
        self,
        names: &[&str],
        x: &[&[f32]],
        dst: Destination<'_>,
        stats: &mut Stats,
    ) -> Result<()> {
        let priority = match names[0] {
            "attn_q" | "attn_k" | "attn_v" | "attn_gate" | "attn_output" | "ffn_up_shexp"
            | "ffn_down_shexp" | "ffn_up" | "ffn_down" => Priority::High,
            // Latent projections and future expert work are fillers.
            _ => Priority::Normal,
        };
        self.0.submit.project_checked(priority, move || {
            if FAILED.load(Ordering::Acquire) {
                return Err("Nano HMX disabled after failure".into());
            }
            let mut rt = self.0.runtime.lock().map_err(|_| "HMX mutex poisoned")?;
            let result = rt.project_group_into(self.1, names, x, dst, stats);
            if result.is_err() && rt.ctx.session_failed() {
                FAILED.store(true, Ordering::Release)
            }
            result
        })
    }
    pub fn gdp(
        self,
        x: &Batch,
        raw: &mut [f32],
        gate: &mut [f32],
        stats: &mut Stats,
    ) -> Result<()> {
        self.run(
            &GROUP,
            &x.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            Destination::Gdp(raw, gate),
            stats,
        )
    }
    pub fn output(self, x: &[f32], width: usize, out: &mut [f32], stats: &mut Stats) -> Result<()> {
        self.run(
            &["attn_output"],
            &x.chunks_exact(width).collect::<Vec<_>>(),
            Destination::Flat(out),
            stats,
        )
    }
    pub fn project_one(self, name: &str, x: &[crate::Row], stats: &mut Stats) -> Result<Batch> {
        let mut rows = vec![];
        self.run(
            &[name],
            &x.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            Destination::Rows(&mut rows),
            stats,
        )?;
        Ok(rows)
    }
    pub fn for_gdp(self, s: Shape, rows: usize, prefilling: bool) -> Option<Self> {
        (self.0.gdp_hvx.use_hvx(rows, prefilling)
            && s.heads > 0
            && s.heads <= oxn::NEMO_GDP_MAX_H as usize
            && s.dk.is_multiple_of(32)
            && s.dk <= oxn::NEMO_GDP_MAX_DK as usize
            && s.dv.is_multiple_of(32)
            && s.dv <= oxn::NEMO_GDP_MAX_DV as usize)
            .then_some(self)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_scan(
        self,
        s: Shape,
        rows: usize,
        mixed: &[f32],
        alpha: &[&[f32]],
        beta: &[&[f32]],
        state_in: Option<&[f32]>,
        state_out: &mut [f32],
        out_heads: &mut [f32],
        pre_norm: bool,
        stats: &mut Stats,
    ) -> Result<()> {
        self.0.submit.project(Priority::High, move || {
            if FAILED.load(Ordering::Acquire) {
                return Err("Nano HMX disabled after failure".into());
            }
            let mut rt = self.0.runtime.lock().map_err(|_| "HMX mutex poisoned")?;
            let result = rt.gdp_scan_impl(
                s, rows, mixed, alpha, beta, state_in, state_out, out_heads, pre_norm, stats,
            );
            if result.is_err() && rt.ctx.session_failed() {
                FAILED.store(true, Ordering::Release)
            }
            result
        })
    }
}
pub(crate) struct Stream<'a>(&'a Slot);
impl<'a> Stream<'a> {
    pub fn start(rt: &'a Slot) -> Result<Self> {
        if FAILED.load(Ordering::Acquire) {
            return Err("Nano HMX disabled after failure".into());
        }
        rt.runtime
            .lock()
            .map_err(|_| "HMX mutex poisoned")?
            .stream(true);
        Ok(Self(rt))
    }
}
impl Drop for Stream<'_> {
    fn drop(&mut self) {
        self.0
            .runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stream(false);
    }
}

#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());
#[cfg(test)]
pub(crate) fn clear_failure() {
    FAILED.store(false, Ordering::Release)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxn::wfmt::{pack_w8a8_from_f32, w8a8_dequant_row};

    #[test]
    fn half_conversion_bits() {
        use half::f16;
        let bits: Vec<_> = (0..=u16::MAX).collect();
        let mut values = vec![0.; bits.len()];
        oxn::tiles::halfs_to_f32s(&bits, &mut values);
        for (&b, &v) in bits.iter().zip(&values) {
            assert_eq!(v.to_bits(), f16::from_bits(b).to_f32().to_bits());
        }
        // Both sides of halfway, subnormal ties, overflow and a scalar tail.
        values.extend([
            1.0004882,
            1.0004883,
            1.0004884,
            1.0014648,
            2f32.powi(-25),
            -2f32.powi(-25),
            65520.,
            -65520.,
            -0.,
        ]);
        let mut packed = vec![0; values.len()];
        oxn::tiles::f32s_to_halfs(&values, &mut packed);
        for (&v, b) in values.iter().zip(packed) {
            assert_eq!(b, f16::from_f32(v).to_bits());
        }
    }

    #[test]
    fn plan_readout_fingerprints_are_distinct() {
        let fingerprint = |blk, pass, shift| {
            let mut hash = blake3::Hasher::new();
            hash_readout(&mut hash, blk, pass, shift);
            hash.finalize()
        };
        assert_ne!(
            fingerprint(512, false, None),
            fingerprint(1536, false, None)
        );
        assert_ne!(
            fingerprint(1024, false, None),
            fingerprint(1024, true, None)
        );
        assert_ne!(
            fingerprint(1024, true, Some(7)),
            fingerprint(1024, true, Some(8))
        );
    }

    #[test]
    fn set_a_and_b_budget() {
        let d = Descriptor::from_params(include_bytes!("../tests/nano.json")).unwrap();
        let list = matrices(&d, crate::NANO);
        assert_eq!(list.len(), 32 * 5 + 28 * 4 + 4 * 2);
        assert_eq!(geometry(768, 3072, false), (768, 3072, 512));
        assert_eq!(geometry(3072, 768, false), (3072, 768, 384));
        assert!(list.iter().all(|(_, name, _, _)| *name != "ffn_gate_inp"));
        let weights: usize = list.iter().map(|(_, _, o, k)| o * k).sum();
        assert_eq!(weights, 2958 << 20);
        assert_eq!((ACT, OUT), (32 << 20, 48 << 20));
        for &(_, _, o, k) in &list {
            assert!(1024 * k * 2 <= ACT && 1024 * o * 2 <= OUT);
        }
        let group_width = 4 * crate::NANO.heads * (crate::NANO.dk + crate::NANO.dv);
        assert!(1024 * group_width * 2 <= OUT);
        for (k, b) in [(3072, 1536), (4096, 1024), (12288, 1024), (768, 384)] {
            assert_eq!(geometry(32, k, true).2, b);
        }
        assert_eq!(
            (0..40)
                .filter_map(|b| moe_index(b).ok())
                .collect::<Vec<_>>(),
            (0..MOE_LAYERS).collect::<Vec<_>>()
        );
        assert!(moe_index(40).is_err());
        assert!(planned(&list, true) <= planned(&list, false));
        assert_eq!(planned(&list, false), 24 * SLAB + ACT + OUT + COMMANDS);
    }

    #[test]
    #[ignore = "reserves the full Nano mapping in Emu"]
    fn nano_reserves_24_slabs() {
        let _guard = TEST_LOCK.lock().unwrap();
        let d = Descriptor::from_params(include_bytes!("../tests/nano.json")).unwrap();
        let rt = HmxRuntime::open(true, HmxPolicy::default(), &matrices(&d, crate::NANO)).unwrap();
        let stats = rt.ctx.stats();
        assert_eq!(stats.weight_capacity_bytes, 24 * SLAB);
        assert!(stats.allocated_bytes <= 3584 << 20);
    }

    #[test]
    fn project_group_matches_w8a8_dequant() {
        let _guard = TEST_LOCK.lock().unwrap();
        let d = Descriptor::from_params(include_bytes!("../tests/nano.json")).unwrap();
        let shape = Shape {
            d: 512,
            heads: 1,
            dk: 32,
            dv: 32,
            dense: 64,
            hidden: 64,
            ..crate::NANO
        };
        let mut rt = HmxRuntime::open(true, HmxPolicy::default(), &matrices(&d, shape)).unwrap();
        let mut references = vec![];
        for (id, name) in GROUP.into_iter().enumerate() {
            let o = 32 * (id + 1);
            let mut m = crate::weights::bench_decay(o, 512);
            let mut w = vec![0.; o * 512];
            for (i, v) in w.iter_mut().enumerate() {
                *v = (((i * 137 + id * 53) % 251) as f32 - 125.) / 128.;
            }
            m.set_test_weights(&w);
            rt.add(0, name, &m, None).unwrap();
            let mut packed = vec![0; oxn::w8a8_weight_bytes(o as u32, 512, 512)];
            pack_w8a8_from_f32(&mut packed, &w, o, 512, 512, true);
            references.push((packed, o));
        }
        // FWHT64 maps one-hot rows to ±1/8. The v73 tiled signed quantizer
        // rounds those peaks to ±127 and uses a 126.9 divisor for the scale.
        let x: Batch = (0..65)
            .map(|i| {
                let mut v = vec![0.; 512];
                v[i * 7] = 1.;
                v
            })
            .collect();
        let refs = x.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut raw = vec![f32::NAN; 192 * x.len()];
        let mut gate = vec![f32::NAN; 128 * x.len()];
        let mut stats = Stats::default();
        rt.project_group_into(
            0,
            &GROUP,
            &refs,
            Destination::Gdp(&mut raw, &mut gate),
            &mut stats,
        )
        .unwrap();
        assert_eq!(rt.calls(), 1);
        assert!(stats.hmx_marshal_ns > 0);
        for ((name, (blob, o)), offset) in GROUP.into_iter().zip(references).zip([0, 32, 96, 0]) {
            let mut batch = vec![];
            rt.project_group_into(0, &[name], &refs, Destination::Rows(&mut batch), &mut stats)
                .unwrap();
            let (flat, stride) = if name == "attn_gate" {
                (&gate, 128)
            } else {
                (&raw, 192)
            };
            for (row, expected) in flat.chunks_exact(stride).zip(&batch) {
                assert!(row[offset..offset + o]
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected.iter().map(|x| x.to_bits())));
            }
            for j in 0..o {
                let mut row = vec![0.; 512];
                w8a8_dequant_row(&blob, o, 512, 512, true, j, &mut row);
                for (i, y) in batch.iter().enumerate() {
                    let reference = row[i * 7] * (127.0 / 126.9);
                    assert!(
                        (y[j] - reference).abs() <= 0.0005,
                        "{} vs {}",
                        y[j],
                        reference
                    );
                }
            }
        }
        for bad in [f32::NAN, 65505., f32::NEG_INFINITY] {
            assert!(rt
                .project_group_into(
                    0,
                    &GROUP,
                    &[&[bad; 512]],
                    Destination::Gdp(&mut raw, &mut gate),
                    &mut stats
                )
                .is_err());
        }
        // Invalid activation probes latch the process-wide failure flag.
        // Restore it while this test still owns TEST_LOCK.
        clear_failure();
    }

    #[test]
    fn caller_can_run_cpu_jobs_during_submit() {
        let cpu = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let submit = Submit::new().unwrap();
        cpu.install(|| {
            let (tx, rx) = std::sync::mpsc::channel();
            rayon::spawn(move || tx.send(std::thread::current().id()).unwrap());
            let id = submit
                .install(move || rx.recv_timeout(std::time::Duration::from_secs(5)))
                .unwrap();
            assert_eq!(id, std::thread::current().id());
        });
    }

    #[test]
    fn submit_priority_is_nonpreemptive_and_fifo() {
        use std::sync::mpsc::channel;
        use std::time::Duration;
        let submit = Submit::new().unwrap();
        let (tx, rx) = channel();
        let (release, wait) = channel();
        let timeout = Duration::from_secs(5);
        std::thread::scope(|scope| {
            let submit = &submit;
            let started = tx.clone();
            scope.spawn(move || {
                submit.project(Priority::Normal, || {
                    submit.install(move || {
                        started.send(0).unwrap();
                        wait.recv_timeout(timeout).unwrap();
                        started.send(1).unwrap();
                    })
                })
            });
            assert_eq!(rx.recv_timeout(timeout).unwrap(), 0);
            for (id, class) in [
                (2, Priority::Normal),
                (3, Priority::High),
                (4, Priority::Normal),
                (5, Priority::High),
            ] {
                let tx = tx.clone();
                scope.spawn(move || {
                    submit.project(class, || submit.install(move || tx.send(id).unwrap()))
                });
                let start = Instant::now();
                while submit.queue.lock().unwrap().next.iter().sum::<u64>() < id {
                    assert!(start.elapsed() < timeout);
                    std::thread::yield_now();
                }
            }
            release.send(()).unwrap();
            for id in [1, 3, 5, 2, 4] {
                assert_eq!(rx.recv_timeout(timeout).unwrap(), id);
            }
        });
        drop(submit);
    }

    #[test]
    fn submit_reuses_thread_and_joins_on_drop() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        struct OnExit(Arc<AtomicUsize>);
        impl Drop for OnExit {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        thread_local! {static EXIT:std::cell::OnceCell<OnExit>=const{std::cell::OnceCell::new()};}
        let exits = Arc::new(AtomicUsize::new(0));
        for n in 1..=8 {
            let submit = Submit::new().unwrap();
            let id = submit.install(|| {
                EXIT.with(|slot| {
                    slot.get_or_init(|| OnExit(exits.clone()));
                });
                std::thread::current().id()
            });
            assert_ne!(id, std::thread::current().id());
            assert!(submit.install(|| Err::<(), _>("rpc")).is_err());
            assert_eq!(id, submit.install(|| std::thread::current().id()));
            drop(submit);
            assert_eq!(exits.load(Ordering::SeqCst), n);
        }
    }
}
