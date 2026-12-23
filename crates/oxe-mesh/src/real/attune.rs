use super::{GgufStage, Handoff, Result};
use crate::attune_kv::{AttunePlan, Model, Request, RopeKind};
use half::f16;
use model::desc::LayerKind;

/// Approximate KV stays private. This handle cannot export, persist or
/// promote a relocated sequence into a strict prefix.
pub struct AttunedStage<'a>(GgufStage<'a>);
impl AttunedStage<'_> {
    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        Ok(self.0.tokens(&[token])?)
    }
}

fn compatible(stage: &GgufStage<'_>, model: Model<'_>) -> bool {
    let d = stage.desc();
    let bytes = [stage.total(), d.n_head_kv, d.head_dim, 4]
        .into_iter()
        .try_fold(1usize, usize::checked_mul);
    let hash = stage.weights().info.model_sha256.as_str();
    stage.layers() == (0..stage.total())
        && d.num_loops == 1
        && d.layers.len() == stage.total()
        && model.layers.len() == stage.total()
        && d.layers.iter().all(|l| matches!(l, LayerKind::Attention))
        && d.transformer.is_none()
        && !d.is_imrope
        && d.rope_sections[3] == 0
        && d.n_rot > 0
        && d.n_rot <= d.head_dim
        && d.n_rot.is_multiple_of(2)
        && model.rope
            == RopeKind::Fixed {
                base: d.rope_freq_base as f64,
            }
        && d.head_dim == model.head_dim as usize
        && d.n_head_kv == model.kv_heads as usize
        && model.kv_format == "gguf-f16-vt"
        && bytes.map(|n| n as u64) == Some(model.kv_bytes_per_token)
        && blake3::Hash::from_hex(hash).is_ok_and(|h| h.as_bytes() == &model.weight_hash)
}

impl Handoff {
    /// Reuse a span of a completed full-model handoff after a local prefix.
    /// The caller supplies the original span's IDs and receiver probe mass.
    /// Consume the destination so errors also discard partial imports.
    pub fn attune<'a>(
        &self,
        source: &GgufStage<'_>,
        mut destination: GgufStage<'a>,
        ids: &[u32],
        mut request: Request<'_>,
        mass: &[f32],
    ) -> Result<(AttunedStage<'a>, Vec<f32>)> {
        if request.mode != oxe_core::Mode::Fast || !request.allow_approx {
            return Err("AttuneKV requires explicit fast mode".into());
        }
        if ids.len() != mass.len()
            || !compatible(source, request.sender)
            || !compatible(&destination, request.receiver)
            || source.weights().info.model_sha256 != destination.weights().info.model_sha256
            || request.receiver_start as usize != destination.pos()
            || ids
                .iter()
                .any(|&t| t as usize >= destination.desc().n_vocab)
            || !matches!(self.chunk, 64 | 128 | 256)
        {
            return Err("incompatible AttuneKV stages".into());
        }
        request.available_bytes = request.available_bytes.min(
            model::weights::mem_available_bytes()
                .ok_or("unknown headroom")?
                .saturating_sub(1 << 30),
        );
        request.recompute_scratch_bytes = request
            .recompute_scratch_bytes
            .max((ids.len() as u64).saturating_mul(4));
        let mut plan =
            AttunePlan::build(request, mass).map_err(|e| format!("AttuneKV refused {e:?}"))?;
        if plan.source.end as usize > source.pos()
            || plan.destination.end as usize > destination.context_capacity()
        {
            return Err("AttuneKV span out of bounds".into());
        }
        plan.recompute.sort_unstable();
        if plan.recompute.last() != Some(&(plan.destination.end - 1)) {
            plan.recompute.push(plan.destination.end - 1);
        }
        let mut logits = Vec::new();
        let d = source.desc();
        let mut i = 0;
        for &pos in &plan.recompute {
            let stop = (pos - plan.destination.start) as usize;
            while i < stop {
                let count = (stop - i).min(self.chunk);
                let mut payload = source.export_kv_chunk(plan.source.start as usize + i, count)?;
                // gguf-f16-vt stores head-major K rows then transposed V per layer.
                let key_bytes = count * d.head_dim * d.n_head_kv * 2;
                for layer in payload.bytes.chunks_exact_mut(2 * key_bytes) {
                    for key in layer[..key_bytes].chunks_exact_mut(2 * d.head_dim) {
                        relocate(&plan, key, d.n_rot, d.rope_neox, d.rope_freq_base as f64)?;
                    }
                }
                payload.start_pos = destination.pos();
                payload.checksum = model::weights::hash_bytes(&payload.bytes);
                destination.extend_remote_prefill(destination.pos() + count)?;
                destination.import_kv_chunk(
                    0..destination.total(),
                    destination.pos() - count,
                    payload,
                )?;
                i += count;
            }
            logits = destination.prompt_tile(&ids[i..i + 1], &[], i + 1 == ids.len())?;
            i += 1;
        }
        if logits.is_empty() || !logits.iter().all(|x| x.is_finite()) {
            return Err("invalid AttuneKV readout".into());
        }
        Ok((AttunedStage(destination), logits))
    }
}

fn relocate(plan: &AttunePlan, key: &mut [u8], rot: usize, neox: bool, base: f64) -> Result<()> {
    for j in 0..rot / 2 {
        let offsets = if neox {
            [j, j + rot / 2]
        } else {
            [2 * j, 2 * j + 1]
        }
        .map(|x| 2 * x);
        let pair = offsets.map(|i| f16::from_le_bytes([key[i], key[i + 1]]).to_f32());
        let rotated = plan
            .relocate_pair(pair, base.powf(-2. * j as f64 / rot as f64))
            .ok_or("unsupported RoPE")?;
        for (i, v) in offsets.into_iter().zip(rotated) {
            let half = f16::from_f32(v);
            if !half.is_finite() {
                return Err("nonfinite relocated key".into());
            }
            key[i..i + 2].copy_from_slice(&half.to_le_bytes());
        }
    }
    Ok(())
}
