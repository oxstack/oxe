//! One VTCM bank per device. Only proposals live here. Never restore this
//! history as target KV, or share it across logical sequences.
use crate::vdraft_train::online::Online;
use crate::{hmx::Slot, Result};
use oxn::{linear::NpuCtx, vdraft::*};
use std::{
    path::Path,
    sync::{Arc, Mutex},
};

pub(super) struct Drafter {
    pub(super) online: Option<Online>,
    pack: OxvdPack,
    standalone: Option<Mutex<NpuCtx>>,
    history: Mutex<History>,
}

#[derive(Default)]
struct History {
    generation: u64,
    current: Option<Arc<OxvdPack>>,
    loaded_evict_epoch: Option<u64>,
    owner: Option<Arc<()>>,
    base: usize,
    start: u32,
    pos: u32,
}

#[cfg(feature = "npu-device")]
fn standalone() -> Result<Option<Mutex<NpuCtx>>> {
    use oxn::{linear::NpuConfig, wfmt::WFmt, Backend};
    let mut be = oxn::device::Device::open(1)?;
    if !be.supports_vtcm_draft() {
        return Ok(None);
    }
    let ctx = NpuCtx::single_activation(
        Box::new(be),
        NpuConfig {
            budget_bytes: 0,
            kc_max: 0,
            ycol: true,
            pack_threads: 0,
            cpu_rows_pct: 0,
            weights: WFmt::W8,
            max_blob_bytes: 0,
            audit: false,
            act_bytes: VDRAFT_PAYLOAD_BYTES,
            out_bytes: 4096,
        },
    )?;
    Ok(Some(Mutex::new(ctx)))
}

impl Drafter {
    pub(super) fn open(slot: Option<&Slot>, path: &Path, vocab: usize) -> Result<Option<Self>> {
        let standalone = if let Some(slot) = slot {
            if !slot.with_draft_ctx(|ctx, _| Ok(ctx.supports_vtcm_draft()))? {
                return Ok(None);
            }
            None
        } else {
            #[cfg(not(feature = "npu-device"))]
            return Ok(None);
            #[cfg(feature = "npu-device")]
            match standalone()? {
                Some(ctx) => Some(ctx),
                None => return Ok(None),
            }
        };
        if !path.is_file() {
            return Err("expected a regular OXVD01 pack".into());
        }
        let pack = OxvdPack::from_file(path)?;
        if pack.vocab_map.iter().any(|&t| t as usize >= vocab) {
            return Err("shortlist exceeds target vocabulary".into());
        }
        let d = Self {
            online: None,
            pack,
            standalone,
            history: Mutex::default(),
        };
        d.run(slot, |_, _| Ok(()))?;
        Ok(Some(d))
    }

    pub(super) fn enable(&mut self) -> Result<()> {
        self.online = Some(Online::configured(&mut self.pack)?);
        self.history = Mutex::default();
        Ok(())
    }

    fn run<T: Send>(
        &self,
        slot: Option<&Slot>,
        op: impl FnOnce(&mut NpuCtx, &mut History) -> Result<T> + Send,
    ) -> Result<T> {
        let run = |ctx: &mut NpuCtx, epoch: u64| -> Result<T> {
            let mut h = self.history.lock().map_err(|_| "draft history poisoned")?;
            // Hold the same admission through LOAD and all dependent commands.
            // Probing an evicted bank would permanently fail the physical device.
            let next = self.online.as_ref().and_then(|o| o.latest(h.generation));
            if h.loaded_evict_epoch != Some(epoch) || next.is_some() {
                let generation = h.generation;
                let current = h.current.take();
                *h = History::default();
                if let Some((generation, pack)) = next {
                    ctx.vtcm_draft_load(&pack)?;
                    h.current = Some(pack);
                    h.generation = generation;
                    self.online.as_ref().unwrap().swapped();
                } else {
                    ctx.vtcm_draft_load(current.as_deref().unwrap_or(&self.pack))?;
                    h.current = current;
                    h.generation = generation;
                }
                h.loaded_evict_epoch = Some(epoch);
            }
            let result = op(ctx, &mut h);
            if result.is_err() {
                *h = History::default()
            }
            result
        };
        if let Some(slot) = slot {
            slot.with_draft_ctx(run)
        } else {
            let mut ctx = self
                .standalone
                .as_ref()
                .ok_or("no draft backend")?
                .lock()
                .map_err(|_| "draft device poisoned")?;
            run(&mut ctx, 0)
        }
    }

    #[cfg(test)]
    pub(super) fn loaded_epoch(&self) -> Option<u64> {
        self.history.lock().unwrap().loaded_evict_epoch
    }

    pub(super) fn propose(
        &self,
        slot: Option<&Slot>,
        owner: &Arc<()>,
        base: usize,
        token: u32,
        last: &[f32],
        limit: usize,
    ) -> Option<Vec<u32>> {
        let seed = self.pack.vocab_map.iter().position(|&t| t == token)? as u32;
        let steps = limit.min(VDRAFT_MAX_STEPS) as u32;
        if steps == 0 || last.len() > VDRAFT_H {
            return None;
        }
        // Small test models occupy the leading channels of the fixed ABI.
        let mut hidden = vec![0u16; VDRAFT_H];
        for (dst, &x) in hidden.iter_mut().zip(last) {
            let v = half::f16::from_f32(x);
            if !v.is_finite() {
                return None;
            }
            *dst = v.to_bits();
        }
        self.run(slot, |ctx, h| {
            let same = h.owner.as_ref().is_some_and(|o| Arc::ptr_eq(o, owner));
            if !same || base != h.base + (h.pos - h.start) as usize + 1 {
                ctx.vtcm_draft_reset_kv()?;
                h.pos = 0;
            }
            let r = ctx.vtcm_draft_step(steps, seed, bytemuck::cast_slice(&hidden))?;
            if r.magic != VDRAFT_MAGIC
                || r.crc != h.current.as_deref().unwrap_or(&self.pack).checksum
                || r.steps != steps
                || Some(r.kv_pos) != h.pos.checked_add(steps)
            {
                return Err("stale VTCM draft response".into());
            }
            *h = History {
                current: h.current.take(),
                generation: h.generation,
                loaded_evict_epoch: h.loaded_evict_epoch,
                owner: Some(owner.clone()),
                base,
                start: h.pos,
                pos: r.kv_pos,
            };
            r.tokens[..steps as usize]
                .iter()
                .map(|&t| self.pack.map_shortlist_tok(t))
                .collect()
        })
        .ok()
    }

    pub(super) fn truncate(&self, slot: Option<&Slot>, owner: &Arc<()>, n: usize) {
        let _ = self.run(slot, |ctx, h| {
            if !h.owner.as_ref().is_some_and(|o| Arc::ptr_eq(o, owner)) {
                return Ok(());
            }
            if n == 0 || n < h.base {
                ctx.vtcm_draft_reset_kv()?;
                h.owner = None;
            } else {
                // n includes the seed. Only accepted proposals survive.
                let keep = n.saturating_sub(h.base + 1);
                if keep < (h.pos - h.start) as usize {
                    let pos = h.start + keep as u32;
                    if ctx.vtcm_draft_rewind_kv(pos).is_ok() {
                        h.pos = pos;
                    } else {
                        // A rewind beyond the 512-row ring returns recoverable
                        // VDRAFT_ARGS. Discard the draft history, never target KV.
                        ctx.vtcm_draft_reset_kv()?;
                        h.owner = None;
                    }
                }
            }
            Ok(())
        });
    }
}
