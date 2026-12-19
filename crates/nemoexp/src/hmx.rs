//! Synchronous Set A prefill. The arena serializes sessions, and the runtime
//! mutex protects the single staging pair across the complete projection.
use crate::{
    descriptor::{Descriptor, Ffn, Mixer},
    weights::Matrix,
    Batch, Result, Shape,
};
use oxn::{
    linear::{NpuConfig, NpuCtx, NpuLinear, WeightRows},
    wfmt::{DenseWFmt, WFmt},
};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
};

pub(crate) const MIN_ROWS: usize = 64;
const SLAB: usize = 128 << 20;
const ACT: usize = 16 << 20;
const OUT: usize = 32 << 20;
const COMMANDS: usize = oxn::FULL_PASS_MAX * size_of::<oxn::BatchCmd>();
const GROUP: [&str; 4] = ["attn_q", "attn_k", "attn_v", "attn_gate"];
static FAILED: AtomicBool = AtomicBool::new(false);

fn geometry(o: usize, k: usize) -> (usize, usize, u32) {
    let k = k.next_multiple_of(64);
    let blk = (1..=8)
        .rev()
        .map(|i| i * 64)
        .find(|&b| k.is_multiple_of(b))
        .unwrap();
    (o.next_multiple_of(32), k, blk as u32)
}

// Only the validated Nano descriptor and the internal test fixture reach here.
pub(crate) fn matrices(desc: &Descriptor, s: Shape) -> Vec<(usize, &'static str, usize, usize)> {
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
            Ffn::Moe => ("ffn_up_shexp", "ffn_down_shexp", s.hidden),
        };
        list.extend([(b, up, n, s.d), (b, down, s.d, n)]);
    }
    list
}
pub(crate) fn planned(desc: &Descriptor, s: Shape) -> usize {
    // Each record is 32 rows of K_blk INT8 weights and 256 bytes of metadata.
    let bytes: usize = matrices(desc, s)
        .into_iter()
        .map(|(_, _, o, k)| {
            let (o, k, blk) = geometry(o, k);
            oxn::w8a8_weight_bytes(o as u32, k as u32, blk)
        })
        .sum();
    bytes.next_multiple_of(SLAB) + ACT + OUT + COMMANDS
}

struct Rows<'a>(&'a Matrix, Option<usize>);
impl WeightRows for Rows<'_> {
    fn shape(&self) -> (usize, usize) {
        let (o, k, _) = geometry(self.0.rows, self.0.cols);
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
    layers: Vec<HashMap<&'static str, (NpuLinear, usize, usize)>>,
    ctx: NpuCtx,
}
impl HmxRuntime {
    pub fn open(emu: bool, desc: &Descriptor, s: Shape) -> Result<Self> {
        if FAILED.load(Ordering::Acquire) {
            return Err("Nano HMX disabled after failure".into());
        }
        let backend: Box<dyn oxn::Backend> = if emu {
            Box::new(oxn::emu::Emu::with_moe_caps(
                8 << 20,
                1,
                oxn::CAP_BATCH | oxn::CAP_FULL_PASS | oxn::CAP_GEMM_W8A8,
            ))
        } else {
            #[cfg(feature = "npu-device")]
            {
                Box::new(oxn::device::Device::open(1)?)
            }
            #[cfg(not(feature = "npu-device"))]
            return Err("Nano HMX requires npu-device".into());
        };
        let budget = planned(desc, s);
        let mut ctx = NpuCtx::single_activation(
            backend,
            NpuConfig {
                budget_bytes: budget - ACT - OUT - COMMANDS,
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
        for (_, _, o, k) in matrices(desc, s) {
            let (o, k, k_blk) = geometry(o, k);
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
            || ctx.stats().allocated_bytes > budget
        {
            return Err("Nano HMX exceeds planned session".into());
        }
        Ok(Self {
            ctx,
            layers: vec![HashMap::new(); 40],
        })
    }

    pub fn add(
        &mut self,
        b: usize,
        key: &'static str,
        m: &Matrix,
        rank: Option<usize>,
    ) -> Result<()> {
        let (_, _, blk) = geometry(m.rows, m.cols);
        let lin = self
            .ctx
            .add_linear_w8a8_rows_on_session(
                &format!("blk.{b}.{key}"),
                &Rows(m, rank),
                blk,
                true,
                false,
                Some(0),
            )?
            .ok_or("HMX placement failed")?;
        self.layers[b].insert(key, (lin, m.rows, m.cols));
        Ok(())
    }

    pub fn check(&self, desc: &Descriptor, s: Shape) -> Result<()> {
        if self.ctx.stats().allocated_bytes > planned(desc, s) {
            return Err("Nano HMX exceeded planned allocation".into());
        }
        for (b, key, o, k) in matrices(desc, s) {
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

    fn project_group(&self, group: &[&NpuLinear], x: &Batch) -> Result<Vec<Batch>> {
        let k = group[0].k;
        let mut result: Vec<Batch> = group.iter().map(|_| Vec::with_capacity(x.len())).collect();
        // A 1024-row prompt can exceed either staging buffer. Split only
        // between full tiles, keeping the four siblings in one submission.
        let width = group.iter().map(|l| l.o).sum::<usize>();
        let limit = (ACT / (2 * k)).min(OUT / (2 * width)) / 32 * 32;
        if limit == 0 {
            return Err("HMX tile exceeds staging".into());
        }
        for rows in x.chunks(limit) {
            let act = self.ctx.act_zero_pad(0, 0, rows.len(), k, k)?;
            let mut tile = vec![0.; 32 * k];
            for (rt, chunk) in rows.chunks(32).enumerate() {
                if chunk.len() < 32 {
                    tile.fill(0.);
                }
                for (dst, src) in tile.chunks_exact_mut(k).zip(chunk) {
                    dst[..src.len()].copy_from_slice(src);
                }
                // SAFETY: one complete 32 x K tile inside the padded allocation.
                // The runtime mutex excludes all other staging users.
                if !unsafe { act.put_tile_rows_checked(rt, 0, k, &tile) } {
                    return Err("invalid HMX activation".into());
                }
            }
            let outputs = if group.len() == 1 {
                vec![self.ctx.run(group[0], &act)?]
            } else {
                self.ctx.run_w8a8_group(group, &act)?
            };
            for (out, dst) in outputs.iter().zip(&mut result) {
                let o = out.lay.o;
                tile.resize(32 * o, 0.);
                for (rt, chunk) in rows.chunks(32).enumerate() {
                    // SAFETY: the session has not been reused, and rt and the
                    // full-width destination are within this padded view.
                    if !unsafe { out.tile_rows_checked(rt, 0, o, &mut tile) } {
                        return Err("nonfinite HMX output".into());
                    }
                    dst.extend(tile.chunks_exact(o).take(chunk.len()).map(<[f32]>::to_vec));
                }
            }
        }
        Ok(result)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Layer<'a>(pub &'a Mutex<HmxRuntime>, pub usize);
impl Layer<'_> {
    fn run(self, names: &[&str], x: &Batch) -> Result<Vec<Batch>> {
        let result = (|| {
            let rt = self.0.lock().map_err(|_| "HMX mutex poisoned")?;
            if FAILED.load(Ordering::Acquire) {
                return Err("Nano HMX disabled after failure".into());
            }
            let mut group = vec![];
            let mut widths = vec![];
            for &name in names {
                let (lin, o, k) = rt.layers[self.1].get(name).ok_or("missing HMX matrix")?;
                if x.iter().any(|r| r.len() != *k) {
                    return Err("HMX input width mismatch".into());
                }
                group.push(lin);
                widths.push(*o);
            }
            let mut batches = rt.project_group(&group, x)?;
            for (batch, o) in batches.iter_mut().zip(widths) {
                for row in batch {
                    row.truncate(o)
                }
            }
            Ok(batches)
        })();
        if result.is_err() {
            FAILED.store(true, Ordering::Release)
        }
        result
    }
    pub fn gdp(self, x: &Batch) -> Result<[Batch; 4]> {
        self.run(&GROUP, x)?
            .try_into()
            .map_err(|_| "invalid GDP outputs".into())
    }
    pub fn project_one(self, name: &str, x: &Batch) -> Result<Batch> {
        Ok(self.run(&[name], x)?.remove(0))
    }
}

pub(crate) struct Stream<'a>(&'a Mutex<HmxRuntime>);
impl<'a> Stream<'a> {
    pub fn start(rt: &'a Mutex<HmxRuntime>) -> Result<Self> {
        if FAILED.load(Ordering::Acquire) {
            return Err("Nano HMX disabled after failure".into());
        }
        rt.lock()
            .map_err(|_| "HMX mutex poisoned")?
            .ctx
            .prefill_stream(true);
        Ok(Self(rt))
    }
}
impl Drop for Stream<'_> {
    fn drop(&mut self) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ctx
            .prefill_stream(false);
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
    fn set_a_budget() {
        let d = Descriptor::from_params(include_bytes!("../tests/nano.json")).unwrap();
        let list = matrices(&d, crate::NANO);
        assert_eq!(list.len(), 32 * 5 + 28 * 2 + 4 * 2);
        let weights: usize = list.iter().map(|(_, _, o, k)| o * k).sum();
        assert_eq!(weights, 2832 << 20);
        assert_eq!(planned(&d, crate::NANO), 23 * SLAB + ACT + OUT + COMMANDS);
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
        let mut rt = HmxRuntime::open(true, &d, shape).unwrap();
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
        // One-hot rows are exactly representable after FWHT64 and A8.
        let x: Batch = (0..65)
            .map(|i| {
                let mut v = vec![0.; 512];
                v[i * 7] = 1.;
                v
            })
            .collect();
        let group: Vec<_> = GROUP.iter().map(|&name| &rt.layers[0][name].0).collect();
        let fused = rt.project_group(&group, &x).unwrap();
        assert_eq!(rt.ctx.stats().calls, 1);
        for ((lin, batch), (blob, o)) in group.iter().zip(fused).zip(references) {
            assert_eq!(rt.project_group(&[lin], &x).unwrap()[0], batch);
            for j in 0..o {
                let mut row = vec![0.; 512];
                w8a8_dequant_row(&blob, o, 512, 512, true, j, &mut row);
                for (i, y) in batch.iter().enumerate() {
                    let reference = row[i * 7];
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
            assert!(rt.project_group(&group, &vec![vec![bad; 512]]).is_err());
        }
    }
}
