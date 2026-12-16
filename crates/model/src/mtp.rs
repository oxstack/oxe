//! M3.1: MTP (nextn) speculative decoding for dense and MoE targets.
//!
//! The head (llama.cpp `llama_model_qwen35moe::graph_mtp`, PR #22673) is one extra decoder
//! block `blk.{n_layer}` (attention + dense or MoE FFN, its own KV) fed by
//! `eh_proj . [enorm(embd(tok)); hnorm(h)]`, then `shared_head_norm` and a shared or independent output
//! head. `h` is the target's normalised final hidden state (`h_nextn` = output_norm(x)) of
//! the previous position, or for chained drafts the MTP's own `h_nextn`.
//!
//! Semantics follow `common/speculative.cpp` `common_speculative_impl_draft_mtp` (single
//! head, greedy, p_min 0):
//! - MTP KV position p always holds the pair (x_p, h_{p-1}) from the target (catch-up over
//!   every target-committed token; h_{-1} = 0).
//! - Draft: (x_last, h_{P-1}) at position P -> d1; then (d_i, h_mtp) at P+i -> d_{i+1}.
//! - Verify [x_last, d1..dk] through the target in one batch-invariant run, accept the
//!   longest prefix with d_i == argmax(lane i-1), commit a+1 tokens, bonus = argmax(lane a).
//!
//! Exactness: the verify run computes every lane with the one-token arithmetic (see
//! `engine.rs`), so the output is bit-identical to plain greedy decoding; drafts only
//! decide how many tokens one run yields.

use crate::desc::ModelDesc;
use crate::engine::{Engine, MAX_LANES};
use crate::plan::{
    split, split_rows, DenseFfn, Ffn, LayerTensors, Mixer, MoeTensors, Phase, PhaseKind, Plan, Tid,
    Work,
};
use crate::weights::{LoadOptions, WeightRef, WeightStore};
use gguf::{GgmlType, Gguf};
use sched::Team;
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

/// Per-model MTP default when no --spec-type flag is given (M3.1 speed results, Codex
/// 2026-11-09): Qwen3.6 depth 2 (+30 % decode); Ornith off (its MTP head chains badly: no
/// gain); any other model off.
pub fn default_mtp_depth(model: &Path, head: Option<&Path>) -> usize {
    let name = model
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if name.contains("ornith") {
        // Ornith's own MTP head chains badly (64.9% / 15.1%, WP-D5a); with Qwen3.6's head as a
        // sidecar it reaches 2.22-2.38 tokens/verify at depth 2 (ticket 014). The depth is
        // ORNITH_GRAFT_DEPTH, confirmed by 014's speed screen before any promotion.
        if head.is_some() {
            ORNITH_GRAFT_DEPTH
        } else {
            0
        }
    } else if name.contains("qwen3.6") || name.contains("qwen36") {
        2
    } else {
        0
    }
}

/// Ornith's MTP depth with a sidecar head and no tune table: 1 (ticket 018 [M]: the restricted
/// graft head at depth 1 ~47 vs 44 tok/s on the short screen, deeper drafts slower). A tune table
/// (`--mtp-tune`) overrides it per context bucket.
pub const ORNITH_GRAFT_DEPTH: usize = 1;

/// The MTP head source: `explicit` if given, else `<model stem>.mtp-head.gguf` next to the model if
/// it exists, else None (the model's own blk.{n_layer} block).
pub fn mtp_head_path(model: &Path, explicit: Option<&Path>) -> Option<std::path::PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let side = model.with_extension("mtp-head.gguf");
    side.exists().then_some(side)
}

/// MTP tensor ids are offset by this so they never collide with the target's ids (the MTP
/// block may come from another GGUF, e.g. a sidecar head, whose tensor indices overlap the
/// target's). `refs` is indexed by `tid - MTP_TID_BASE`.
pub const MTP_TID_BASE: Tid = 1 << 24;

/// Restricted-vocabulary draft head (WP-D3b): the target's output rows of `ids` (ascending,
/// padded to the kernels' row group by repeating the last id), repacked; the MTP's draft
/// argmax runs over these rows only. Drafts only: verify (and so the output) is unchanged.
pub struct DraftHead {
    pub w: WeightRef,
    pub ids: Vec<u32>,
    _buf: Box<[u8]>,
}

/// The MTP block's tensors (ids offset by [`MTP_TID_BASE`]; refs indexed by the local id).
pub struct MtpWeights {
    embedding: Option<(Gguf, Tid)>,
    padded: Vec<Box<[u8]>>,
    pub(crate) output: Option<Tid>,
    pub layer: LayerTensors,
    pub eh_proj: Tid,
    pub enorm: Tid,
    pub hnorm: Tid,
    pub head_norm: Tid,
    pub refs: Vec<Option<WeightRef>>,
    pub store: WeightStore,
    /// BF16 tensors converted to f32 (Qwen3.6's router / shared gate); referenced by `refs`.
    _f32: Vec<Box<[f32]>>,
    /// restricted-vocabulary draft head (None: drafts use the full output head)
    pub draft: Option<DraftHead>,
}

// SAFETY: read-only after load (the f32 boxes are never mutated).
unsafe impl Send for MtpWeights {}
unsafe impl Sync for MtpWeights {}

#[expect(clippy::chunks_exact_to_as_chunks)]
fn bf16_to_f32(b: &[u8]) -> Box<[f32]> {
    b.chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

/// Resolve a single NextN block in a target or sidecar without probing target tensors.
pub struct MtpCheckpoint<'a> {
    header: &'a gguf::Header,
    layer: usize,
}
impl<'a> MtpCheckpoint<'a> {
    pub fn new(header: &'a gguf::Header, layer: usize) -> Self {
        Self { header, layer }
    }
    pub fn find(&self, name: &str) -> Option<Tid> {
        let gguf = format!("blk.{}.{name}", self.layer);
        let hf = format!(
            "model.layers.{}.{}",
            self.layer,
            name.strip_prefix("nextn.").unwrap_or(name)
        );
        let alias = match name {
            "nextn.shared_head_norm.weight" => Some("shared_head.norm.weight"),
            "nextn.shared_head_head.weight" => Some("shared_head.head.weight"),
            "attn_norm.weight" => Some("input_layernorm.weight"),
            "post_attention_norm.weight" => Some("post_attention_layernorm.weight"),
            "attn_q.weight" => Some("self_attn.q_proj.weight"),
            "attn_k.weight" => Some("self_attn.k_proj.weight"),
            "attn_v.weight" => Some("self_attn.v_proj.weight"),
            "attn_output.weight" => Some("self_attn.o_proj.weight"),
            "ffn_gate.weight" => Some("mlp.gate_proj.weight"),
            "ffn_up.weight" => Some("mlp.up_proj.weight"),
            "ffn_down.weight" => Some("mlp.down_proj.weight"),
            _ => None,
        }
        .map(|suffix| format!("model.layers.{}.{suffix}", self.layer));
        self.header
            .tensors
            .iter()
            .position(|t| t.name == gguf || t.name == hf || alias.as_ref() == Some(&t.name))
    }
}

impl MtpWeights {
    pub(crate) fn embed(&self, token: u32, dst: &mut [f32]) -> bool {
        let Some((g, id)) = &self.embedding else {
            return false;
        };
        let t = &g.header.tensors[*id];
        let data = g.tensor_data(t);
        let stride = data.len() / t.shape[1] as usize;
        let start = token as usize * stride;
        let row = &data[start..start + stride];
        match t.ty {
            GgmlType::F32 => {
                for (x, b) in dst.iter_mut().zip(row.as_chunks::<4>().0) {
                    *x = f32::from_le_bytes(*b)
                }
            }
            GgmlType(30) => {
                for (x, b) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
                    *x = f32::from_bits((u16::from_le_bytes(*b) as u32) << 16)
                }
            }
            ty => kernels_sys::dequantize_row(crate::desc::qtype(ty).unwrap(), row, dst),
        }
        true
    }

    /// Load `blk.{n_layer}.*` of `model` (its own cache file `<sha>-<engine>-mtp.bin`).
    pub fn load(model: &Path, plan: &Plan, opt: &LoadOptions) -> Result<MtpWeights, String> {
        let g = Gguf::open(model).map_err(|e| e.to_string())?;
        let h = &g.header;
        let d = &plan.desc;
        let il = d.n_layer;
        let checkpoint = MtpCheckpoint::new(h, il);
        if d.is_dense() && checkpoint.find("nextn.eh_proj.weight").is_none() {
            return Err("dense model has no NextN projection".into());
        }
        let b = MTP_TID_BASE;
        let e = d.n_embd as u64;
        let q = (d.n_head * d.head_dim) as u64;
        let kv = (d.n_head_kv * d.head_dim) as u64;
        let vocab = d.n_vocab as u64;
        // A narrower head can share the target KV layout by zero-extending
        // whole GQA groups. The output projection ignores the padded heads.
        let width = checkpoint
            .find("attn_output.weight")
            .and_then(|id| h.tensors[id].shape.first())
            .copied()
            .unwrap_or(q);
        let group = (d.n_head / d.n_head_kv * d.head_dim) as u64;
        if group == 0 || width == 0 || width > q || !width.is_multiple_of(group) {
            return Err("incompatible MTP GQA width".into());
        }
        let compact_kv = width / group * d.head_dim as u64;
        let check = |name: &str, shape: &[u64]| -> Result<Tid, String> {
            let id = checkpoint
                .find(name)
                .ok_or_else(|| format!("MTP head: missing blk.{il}.{name}"))?;
            let t = &h.tensors[id];
            if t.shape != shape {
                return Err(format!("{}: expected {shape:?}, got {:?}", t.name, t.shape));
            }
            Ok(id + b)
        };
        let small = |name: &str, shape: &[u64]| {
            let id = check(name, shape)?;
            if !matches!(h.tensors[id - b].ty, GgmlType::F32 | GgmlType(30)) {
                return Err(format!("expected F32/BF16 {name}"));
            }
            Ok(id)
        };
        let packed = |name: &str, shape: &[u64]| {
            let id = check(name, shape)?;
            if crate::desc::qtype(h.tensors[id - b].ty).is_none() {
                return Err(format!("expected packed {name}"));
            }
            Ok(id)
        };
        let norm = |name: &str| small(name, &[e]);
        let head_dim = d.head_dim as u64;
        let eh_proj = check("nextn.eh_proj.weight", &[2 * e, e])?;
        let enorm = norm("nextn.enorm.weight")?;
        let hnorm = norm("nextn.hnorm.weight")?;
        let head_norm = norm("nextn.shared_head_norm.weight")?;
        let embedding = if checkpoint.find("nextn.embed_tokens.weight").is_some() {
            let id = check("nextn.embed_tokens.weight", &[e, vocab])? - b;
            let t = &h.tensors[id];
            if t.ty != GgmlType::F32 && t.ty != GgmlType(30) {
                let ty = crate::desc::qtype(t.ty).ok_or("unsupported NextN embedding")?;
                if ty == kernels_sys::QType::Q3K || !d.n_embd.is_multiple_of(ty.qk()) {
                    return Err("unsupported NextN embedding row".into());
                }
            }
            Some((g.remap().map_err(|e| e.to_string())?, id))
        } else {
            None
        };
        let output = [
            "nextn.shared_head_head.weight",
            "nextn.shared_head.weight",
            "nextn.lm_head.weight",
            "lm_head.weight",
        ]
        .into_iter()
        .find(|n| checkpoint.find(n).is_some())
        .map(|name| check(name, &[e, vocab]))
        .transpose()?;
        let ffn = if d.is_dense() {
            let f = d.ff_dense as u64;
            Ffn::Dense(DenseFfn {
                gate: packed("ffn_gate.weight", &[e, f])?,
                up: packed("ffn_up.weight", &[e, f])?,
                down: packed("ffn_down.weight", &[f, e])?,
            })
        } else {
            let (n, f, s) = (d.n_expert as u64, d.ff_exp as u64, d.ff_shexp as u64);
            let gate_exps = packed("ffn_gate_exps.weight", &[e, f, n])?;
            let up_exps = packed("ffn_up_exps.weight", &[e, f, n])?;
            let down_exps = packed("ffn_down_exps.weight", &[f, e, n])?;
            Ffn::Moe(MoeTensors {
                router: small("ffn_gate_inp.weight", &[e, n])?,
                exp_probs_b: d
                    .has_exp_probs_b
                    .then(|| small("exp_probs_b.bias", &[n]))
                    .transpose()?,
                shexp_gate: d
                    .has_shexp_gate
                    .then(|| norm("ffn_gate_inp_shexp.weight"))
                    .transpose()?,
                gate_exps,
                up_exps,
                down_exps,
                gate_shexp: if s == 0 {
                    gate_exps
                } else {
                    packed("ffn_gate_shexp.weight", &[e, s])?
                },
                up_shexp: if s == 0 {
                    up_exps
                } else {
                    packed("ffn_up_shexp.weight", &[e, s])?
                },
                down_shexp: if s == 0 {
                    down_exps
                } else {
                    packed("ffn_down_shexp.weight", &[s, e])?
                },
            })
        };
        let separate = d.has_attn_gate && d.attn_gate_separate;
        let layer = LayerTensors {
            attn_norm: norm("attn_norm.weight")?,
            post_norm: norm(if checkpoint.find("post_attention_norm.weight").is_some() {
                "post_attention_norm.weight"
            } else {
                "ffn_norm.weight"
            })?,
            mixer: Mixer::Attention {
                q: packed(
                    "attn_q.weight",
                    &[
                        e,
                        if d.has_attn_gate && !separate {
                            2 * width
                        } else {
                            width
                        },
                    ],
                )?,
                gate: separate
                    .then(|| packed("attn_gate.weight", &[e, width]))
                    .transpose()?,
                k: packed("attn_k.weight", &[e, compact_kv])?,
                v: packed("attn_v.weight", &[e, compact_kv])?,
                q_norm: d
                    .has_qk_norm
                    .then(|| small("attn_q_norm.weight", &[head_dim]))
                    .transpose()?,
                k_norm: d
                    .has_qk_norm
                    .then(|| small("attn_k_norm.weight", &[head_dim]))
                    .transpose()?,
                out: packed("attn_output.weight", &[width, e])?,
            },
            ffn,
        };
        let mut ids = layer.all();
        ids.extend([eh_proj, enorm, hnorm, head_norm]);
        ids.extend(output);
        for id in &mut ids {
            *id -= b;
        }
        ids.sort_unstable();
        ids.dedup();
        // BF16 small tensors: converted to f32 here (llama.cpp rounds the activation to bf16
        // for these matmuls; the drafts may differ in rare ties, the verified output cannot).
        let mut f32s = Vec::new();
        let mut expanded = 0u64;
        let mut conv = Vec::new();
        for &id in &ids {
            if h.tensors[id].ty == GgmlType(30) {
                let ti = &h.tensors[id];
                expanded = expanded
                    .checked_add(ti.elements() * 4)
                    .filter(|&n| n <= 512 << 20)
                    .ok_or("BF16 MTP conversion exceeds 512 MiB")?;
                let v = bf16_to_f32(g.tensor_data(ti));
                let r = WeightRef {
                    projection: None,
                    ptr: v.as_ptr() as usize,
                    layout: crate::weights::Layout::F32,
                    k: ti.shape[0] as usize,
                    rows: ti.shape.get(1).copied().unwrap_or(1) as usize,
                    n_expert: 1,
                    bytes: v.len() * 4,
                };
                conv.push((id, r));
                f32s.push(v);
            }
        }
        let mut padded = Vec::new();
        if width != q {
            let Mixer::Attention {
                q: query,
                gate,
                k,
                v,
                out,
                ..
            } = layer.mixer
            else {
                unreachable!()
            };
            for (id, cols, rows) in [
                (
                    query,
                    e,
                    if d.has_attn_gate && !separate {
                        2 * q
                    } else {
                        q
                    },
                ),
                (k, e, kv),
                (v, e, kv),
                (out, q, e),
            ]
            .into_iter()
            .chain(gate.map(|id| (id, e, q)))
            {
                let ti = &h.tensors[id - b];
                let ty = crate::desc::qtype(ti.ty).unwrap();
                let (cols, rows) = (cols as usize, rows as usize);
                if !cols.is_multiple_of(ty.qk())
                    || !rows.is_multiple_of(ty.nr())
                    || !(ti.shape[0] as usize).is_multiple_of(ty.qk())
                {
                    return Err("unaligned compact MTP projection".into());
                }
                let stride = ty.row_bytes(cols);
                let bytes = stride
                    .checked_mul(rows)
                    .filter(|&n| n <= 128 << 20)
                    .ok_or("compact MTP projection too large")?;
                let mut raw = vec![0; bytes];
                for (dst, src) in raw.chunks_exact_mut(stride).zip(
                    g.tensor_data(ti)
                        .chunks_exact(ty.row_bytes(ti.shape[0] as usize)),
                ) {
                    dst[..src.len()].copy_from_slice(src);
                }
                let mut buf = vec![0; bytes].into_boxed_slice();
                kernels_sys::repack(ty, &raw, &mut buf, rows, cols);
                conv.push((
                    id - b,
                    WeightRef {
                        projection: None,
                        ptr: buf.as_ptr() as usize,
                        layout: crate::weights::Layout::Packed(ty),
                        k: cols,
                        rows,
                        n_expert: 1,
                        bytes,
                    },
                ));
                padded.push(buf);
            }
        }
        let rest: Vec<Tid> = ids
            .iter()
            .copied()
            .filter(|id| !conv.iter().any(|c| c.0 == *id))
            .collect();
        let n_tensors = h.tensors.len();
        let store = WeightStore::load_ids(g, rest, None, opt, "-mtp")?;
        let mut refs = vec![None; n_tensors];
        for (i, r) in store.refs.iter().enumerate() {
            if r.is_some() {
                refs[i] = *r;
            }
        }
        for (id, r) in conv {
            refs[id] = Some(r);
        }
        Ok(MtpWeights {
            padded,
            layer,
            embedding,
            output,
            eh_proj,
            enorm,
            hnorm,
            head_norm,
            refs,
            store,
            _f32: f32s,
            draft: None,
        })
    }

    /// The local ref of an offset MTP tensor id.
    pub fn get(&self, id: Tid) -> Option<&WeightRef> {
        id.checked_sub(MTP_TID_BASE)
            .and_then(|i| self.refs.get(i))
            .and_then(|r| r.as_ref())
    }

    /// Restrict the draft head to `ids` (WP-D3b): rows of the target's `output.weight`, read from
    /// the target GGUF `target` (row-major quantised rows), gathered and repacked.
    #[expect(clippy::manual_is_multiple_of)]
    pub fn set_draft_vocab(&mut self, target: &Path, ids: &[u32]) -> Result<(), String> {
        if self.output.is_some() {
            return Err("cannot restrict independent NextN head using target rows".into());
        }
        let g = Gguf::open(target).map_err(|e| e.to_string())?;
        let ti = g
            .header
            .tensors
            .iter()
            .find(|t| t.name == "output.weight")
            .ok_or("target has no output.weight")?;
        let q = crate::desc::qtype(ti.ty).ok_or(format!(
            "output.weight type {} not supported for a draft head",
            ti.ty.name()
        ))?;
        let k = ti.shape[0] as usize;
        let n_vocab = ti.shape[1] as usize;
        let mut v: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&i| (i as usize) < n_vocab)
            .collect();
        v.sort_unstable();
        v.dedup();
        if v.is_empty() {
            return Err("empty draft vocabulary".into());
        }
        let nr = q.nr();
        while v.len() % nr != 0 {
            v.push(*v.last().unwrap());
        }
        let rb = q.row_bytes(k);
        let src = g.tensor_data(ti);
        let mut rows = vec![0u8; v.len() * rb];
        for (j, &id) in v.iter().enumerate() {
            rows[j * rb..(j + 1) * rb]
                .copy_from_slice(&src[id as usize * rb..(id as usize + 1) * rb]);
        }
        let mut buf = vec![0u8; v.len() * rb].into_boxed_slice();
        kernels_sys::repack(q, &rows, &mut buf, v.len(), k);
        let w = WeightRef {
            projection: None,
            ptr: buf.as_ptr() as usize,
            layout: crate::weights::Layout::Packed(q),
            k,
            rows: v.len(),
            n_expert: 1,
            bytes: buf.len(),
        };
        self.draft = Some(DraftHead {
            w,
            ids: v,
            _buf: buf,
        });
        Ok(())
    }

    /// Apply the draft vocabulary for an MTP head read from `src`, for target `target`: the
    /// ranking file `ranking` (one token id per line, most frequent first) cut to `k` ids if
    /// given, else the vocabulary stored in the sidecar `src` if any. Returns the draft rows.
    pub fn apply_draft_vocab(
        &mut self,
        src: &Path,
        target: &Path,
        ranking: Option<&Path>,
        k: Option<usize>,
    ) -> Result<Option<usize>, String> {
        let ids = match ranking {
            Some(r) => {
                let text =
                    std::fs::read_to_string(r).map_err(|e| format!("{}: {e}", r.display()))?;
                let mut v: Vec<u32> = text
                    .lines()
                    .filter_map(|l| l.split_whitespace().next()?.parse().ok())
                    .collect();
                if let Some(k) = k {
                    v.truncate(k);
                }
                Some(v)
            }
            None => Self::sidecar_draft_vocab(src)?,
        };
        match ids {
            Some(ids) => {
                self.set_draft_vocab(target, &ids)?;
                Ok(self.draft.as_ref().map(|d| d.w.rows))
            }
            None => Ok(None),
        }
    }

    /// The draft vocabulary stored in an MTP-head sidecar (tensor `oxe.draft_vocab.ids`, I32), if any.
    #[expect(clippy::chunks_exact_to_as_chunks)]
    pub fn sidecar_draft_vocab(src: &Path) -> Result<Option<Vec<u32>>, String> {
        let g = Gguf::open(src).map_err(|e| e.to_string())?;
        let Some(ti) = g
            .header
            .tensors
            .iter()
            .find(|t| t.name == "oxe.draft_vocab.ids")
        else {
            return Ok(None);
        };
        if ti.ty != GgmlType(26) {
            return Err(format!(
                "oxe.draft_vocab.ids: type {}, expected I32",
                ti.ty.name()
            ));
        }
        Ok(Some(
            g.tensor_data(ti)
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32)
                .collect(),
        ))
    }

    /// Bytes of the MTP head arena (cache file) plus the converted tensors.
    pub fn bytes(&self) -> u64 {
        self.store.repacked_bytes
            + self.padded.iter().map(|b| b.len() as u64).sum::<u64>()
            + self
                .embedding
                .as_ref()
                .map_or(0, |(g, id)| g.header.tensors[*id].bytes())
            + self._f32.iter().map(|v| 4 * v.len() as u64).sum::<u64>()
    }
}

/// The MTP block's phases (layer index n_layer: attention + MoE + head) and the per-thread
/// rows of eh_proj (the entry runs before them, then a barrier).
/// `head_rows`: rows of a restricted draft head (None: the full vocabulary).
pub fn phases(
    d: &ModelDesc,
    n: usize,
    head_rows: Option<usize>,
) -> (Vec<Phase>, Vec<Range<usize>>) {
    let il = d.n_layer;
    let qh = split(d.n_head, n);
    let kv_rows = d.n_head_kv * d.head_dim;
    let (ks, vs) = (split_rows(kv_rows, n), split_rows(kv_rows, n));
    let mut p = Vec::new();
    let ph = |kind, work, barrier_after| Phase {
        kind,
        layer: il,
        barrier_after,
        work,
    };
    p.push(ph(
        PhaseKind::AttnQkv,
        (0..n)
            .map(|t| Work::AttnQkv {
                qheads: qh[t].clone(),
                k_rows: ks[t].clone(),
                v_rows: vs[n - 1 - t].clone(),
            })
            .collect(),
        true,
    ));
    p.push(ph(
        PhaseKind::AttnCore,
        qh.iter()
            .map(|q| Work::AttnCore { qheads: q.clone() })
            .collect(),
        true,
    ));
    p.push(ph(
        PhaseKind::AttnOut,
        split_rows(d.n_embd, n)
            .into_iter()
            .map(|rows| Work::AttnOut { rows })
            .collect(),
        true,
    ));
    if d.is_dense() {
        let block = kernels_sys::QK_K;
        p.push(ph(
            PhaseKind::DenseGateUp,
            split(d.ff_dense / block, n)
                .into_iter()
                .map(|b| Work::DenseGateUp {
                    rows: b.start * block..b.end * block,
                })
                .collect(),
            true,
        ));
        p.push(ph(
            PhaseKind::DenseDown,
            split_rows(d.n_embd, n)
                .into_iter()
                .map(|rows| Work::DenseDown { rows })
                .collect(),
            true,
        ));
    } else {
        let sh = split_rows(d.ff_shexp, n);
        p.push(ph(
            PhaseKind::MoeRouter,
            split(d.n_expert, n)
                .into_iter()
                .zip(sh)
                .map(|(rows, sh_rows)| Work::MoeRouter { rows, sh_rows })
                .collect(),
            true,
        ));
        let units = d.n_expert_used * (d.ff_exp / kernels_sys::QK_K);
        p.push(ph(
            PhaseKind::MoeGateUp,
            split(units, n)
                .into_iter()
                .map(|units| Work::MoeGateUp { units })
                .collect(),
            true,
        ));
        p.push(ph(
            PhaseKind::MoeDown,
            split_rows(d.n_embd, n)
                .into_iter()
                .map(|rows| Work::MoeDown { rows })
                .collect(),
            true,
        ));
    }
    p.push(ph(
        PhaseKind::Head,
        split_rows(head_rows.unwrap_or(d.n_vocab), n)
            .into_iter()
            .map(|rows| Work::Head { rows })
            .collect(),
        false,
    ));
    (p, split_rows(d.n_embd, n))
}

/// OXE_MTP_TRACE=1: one stderr line per speculative step (drafts, target argmaxes, accepted).
fn mtp_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXE_MTP_TRACE").is_some())
}

/// Counters of one speculative decode (M3.1 instrumentation).
#[derive(Clone, Debug, Default)]
pub struct MtpStats {
    /// verify runs (each yields 1 + accepted tokens)
    pub steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// accepted[i] = verify steps whose draft i+1 was accepted
    pub accepted_at: [u64; MAX_LANES],
    /// tokens produced by verify steps (accepted drafts + bonus)
    pub tokens_out: u64,
    /// MTP runs (catch-up + draft chain) / their lanes
    pub mtp_runs: u64,
    pub mtp_lanes: u64,
    pub draft_s: f64,
    pub verify_s: f64,
    pub catchup_s: f64,
    /// batched prompt prefill through the driver (`prefill_nextn`), and its MTP seeding
    pub prefill_s: f64,
    pub prefill_tokens: u64,
    pub prefill_seed_s: f64,
    /// plain (non-speculative) target steps through the driver (prefill tail, context end)
    pub plain_steps: u64,
}

impl MtpStats {
    pub fn acceptance(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
    pub fn tokens_per_step(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.tokens_out as f64 / self.steps as f64
        }
    }
}

/// Greedy MTP speculative decoding over an [`Engine`] built with an MTP head.
pub struct MtpDriver {
    pub depth: usize,
    ne: usize,
    /// MTP KV holds correct (target) pairs for positions < q
    q: usize,
    /// pending catch-up pairs for positions q, q+1, ...
    cu_tok: Vec<u32>,
    cu_h: Vec<f32>,
    /// target h_nextn of position pos-1 (zeros at pos 0)
    hl: Vec<f32>,
    /// h rows of the last verify's committed lanes (for `rewind`), its pos0 and length
    last_h: Vec<f32>,
    last: Option<(usize, usize)>,
    pub stats: MtpStats,
    /// Test hook: replaces draft i (at position P+1+i) after the MTP proposed it.
    #[doc(hidden)]
    pub draft_override: Option<Box<dyn FnMut(usize, u32) -> u32 + Send>>,
    /// prefill hidden rows (reused)
    scratch: Vec<f32>,
    /// LC-6: most tokens per `prefill_nextn` call inside [`MtpDriver::prefill_batched`] (rounded
    /// down to a multiple of the ubatch, at least one ubatch; 0 = [`PREFILL_CHUNK_TOKENS`]). Bounds
    /// the hidden-row scratch and the pending catch-up rows to chunk x n_embd floats each.
    #[doc(hidden)]
    pub prefill_chunk: usize,
}

/// LC-6: default tokens per chunk of [`MtpDriver::prefill_batched`]: 8192 x n_embd f32 = 64 MiB of
/// hidden rows for Ornith's 2048 (plus the same for the pending MTP catch-up), not 1 GiB per
/// 128K-token call. Exact: chunk ends fall on ubatch boundaries, so every llama.cpp ubatch, its
/// padded n_kv and the grouped passes are what one call computes; the MTP catch-up runs the same
/// full lane groups from the same positions (each flush leaves fewer than `mtp_lanes` pairs).
pub const PREFILL_CHUNK_TOKENS: usize = 8192;

impl MtpDriver {
    pub fn new(eng: &Engine, depth: usize) -> Result<MtpDriver, String> {
        if eng.mtp_lanes() == 0 {
            return Err("engine has no MTP head".into());
        }
        if !(1..=4).contains(&depth) || depth >= eng.verify_lanes() {
            return Err(format!(
                "MTP depth {depth}: the engine verifies {} tokens per run",
                eng.verify_lanes()
            ));
        }
        let ne = eng.plan.desc.n_embd;
        let mut d = MtpDriver {
            depth,
            ne,
            q: 0,
            cu_tok: vec![],
            cu_h: vec![],
            hl: vec![0.0; ne],
            last_h: vec![],
            last: None,
            stats: MtpStats::default(),
            draft_override: None,
            scratch: Vec::new(),
            prefill_chunk: 0,
        };
        d.sync(eng, None);
        Ok(d)
    }

    /// Re-synchronise with the engine after it was reset or restored outside the driver.
    /// `h_prev` = the target's h_nextn of position pos-1 (None: zeros, e.g. after a reset).
    pub fn sync(&mut self, eng: &Engine, h_prev: Option<&[f32]>) {
        let p = eng.pos();
        if p < self.q {
            self.q = p;
        }
        let keep = p.saturating_sub(self.q).min(self.cu_tok.len());
        self.cu_tok.truncate(keep);
        self.cu_h.truncate(keep * self.ne);
        if self.q + self.cu_tok.len() < p {
            // positions the driver did not see: the MTP KV stays stale there (drafts only)
            self.q = p;
            self.cu_tok.clear();
            self.cu_h.clear();
        }
        match h_prev {
            Some(h) => self.hl.copy_from_slice(&h[..self.ne]),
            None => self.hl.fill(0.0),
        }
        self.last = None;
    }

    /// Driver state for the persistent prefix store: (q, pending catch-up tokens, their h
    /// rows, h_prev). The MTP KV of positions < q is in the engine's state.
    pub fn export_state(&self) -> (usize, Vec<u32>, Vec<f32>, Vec<f32>) {
        (
            self.q,
            self.cu_tok.clone(),
            self.cu_h.clone(),
            self.hl.clone(),
        )
    }

    /// Restore [`MtpDriver::export_state`] after the engine state was read back.
    pub fn import_state(
        &mut self,
        eng: &Engine,
        q: usize,
        cu_tok: Vec<u32>,
        cu_h: Vec<f32>,
        hl: &[f32],
    ) -> Result<(), String> {
        if cu_tok.len().checked_mul(self.ne) != Some(cu_h.len())
            || cu_tok.iter().any(|&t| t as usize >= eng.plan.desc.n_vocab)
            || hl.len() != self.ne
            || q.checked_add(cu_tok.len()) != Some(eng.pos())
        {
            return Err("MTP state does not match the engine".into());
        }
        self.q = q;
        self.cu_tok = cu_tok;
        self.cu_h = cu_h;
        self.hl.copy_from_slice(hl);
        self.last = None;
        Ok(())
    }

    /// The target's h_nextn at position pos-1 (to store with a snapshot).
    pub fn h_prev(&self) -> &[f32] {
        &self.hl
    }

    /// Record target tokens committed at positions p0.. with the engine's hidden lanes 0...
    fn note(&mut self, eng: &Engine, p0: usize, toks: &[u32]) {
        self.note_with(p0, toks, |i| eng.hidden(i));
    }

    /// Record target tokens committed at positions p0..; `h(i)` = the target's h_nextn after
    /// token i (pairs (t_i, h(i-1)), the first with the previous h).
    fn note_with<'h>(&mut self, p0: usize, toks: &[u32], h: impl Fn(usize) -> &'h [f32]) {
        for (i, &t) in toks.iter().enumerate() {
            let p = p0 + i;
            if p >= self.q {
                assert_eq!(p, self.q + self.cu_tok.len(), "MTP catch-up out of order");
                self.cu_tok.push(t);
                if i == 0 {
                    self.cu_h.extend_from_slice(&self.hl);
                } else {
                    self.cu_h.extend_from_slice(&h(i - 1)[..self.ne]);
                }
            }
        }
        self.hl.copy_from_slice(&h(toks.len() - 1)[..self.ne]);
    }

    /// Run catch-up MTP lanes until at most `keep` pairs are pending.
    fn flush<P: Team + ?Sized>(&mut self, eng: &Engine, pool: &P, keep: usize) {
        let l = eng.mtp_lanes();
        while self.cu_tok.len() > keep {
            let t = Instant::now();
            let n = l.min(self.cu_tok.len());
            let hs: Vec<&[f32]> = (0..n)
                .map(|i| &self.cu_h[i * self.ne..(i + 1) * self.ne])
                .collect();
            eng.mtp_seed(pool, &self.cu_tok[..n], self.q, &hs);
            self.cu_tok.drain(..n);
            self.cu_h.drain(..n * self.ne);
            self.q += n;
            self.stats.mtp_runs += 1;
            self.stats.mtp_lanes += n as u64;
            self.stats.catchup_s += t.elapsed().as_secs_f64();
        }
    }

    /// Append prompt tokens (verify runs of up to `verify_lanes` tokens: exact, and the
    /// weights are read once per run). Returns the argmax after the last token.
    pub fn prefill<P: Team + ?Sized>(&mut self, eng: &Engine, pool: &P, toks: &[u32]) -> u32 {
        let mut next = u32::MAX;
        for c in toks.chunks(eng.verify_lanes()) {
            let p0 = eng.pos();
            let g = eng.verify(pool, c);
            eng.commit(c.len());
            next = g[c.len() - 1];
            self.note(eng, p0, c);
            self.flush(eng, pool, eng.mtp_lanes() - 1);
        }
        self.last = None;
        next
    }

    /// Append a prompt with the batched prefill (`Engine::prefill_nextn` on `team`: the same
    /// KV, recurrent state and last-token logits as `Engine::prefill`), then seed the MTP KV
    /// from every position's h_nextn (catch-up runs on `pool`, the decode team). Returns the
    /// argmax after the last token; its logits are `eng.logits()`.
    pub fn prefill_batched<T: Team + ?Sized, P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        team: &T,
        pool: &P,
        toks: &[u32],
        ubatch: usize,
    ) -> u32 {
        if toks.len() == 1 {
            let mut out = Vec::new();
            self.step_plain(eng, pool, toks[0], &mut out);
            return out[0];
        }
        let ub = ubatch.max(1);
        let want = if self.prefill_chunk == 0 {
            PREFILL_CHUNK_TOKENS
        } else {
            self.prefill_chunk
        };
        let chunk = (want / ub).max(1) * ub;
        let (mut pf_s, mut seed_s) = (0f64, 0f64);
        let mut g = 0;
        let mut hid = std::mem::take(&mut self.scratch);
        for c in toks.chunks(chunk) {
            let p0 = eng.pos();
            let t0 = Instant::now();
            g = eng
                .prefill_nextn(team, c, ubatch, &mut hid)
                .expect("non-empty prompt");
            let t1 = Instant::now();
            let ne = self.ne;
            self.note_with(p0, c, |i| &hid[i * ne..(i + 1) * ne]);
            self.flush(eng, pool, eng.mtp_lanes() - 1);
            pf_s += (t1 - t0).as_secs_f64();
            seed_s += t1.elapsed().as_secs_f64();
        }
        self.scratch = hid;
        self.stats.prefill_s += pf_s;
        self.stats.prefill_seed_s += seed_s;
        self.stats.prefill_tokens += toks.len() as u64;
        if std::env::var_os("OXE_MTP_LOG").is_some() {
            eprintln!(
                "oxe mtp: prefill {} tokens: prefill_nextn {:.1} ms, MTP seeding {:.1} ms",
                toks.len(),
                pf_s * 1e3,
                seed_s * 1e3
            );
        }
        self.last = None;
        g
    }

    /// One plain (non-speculative) target step that keeps the MTP catch-up in sync (sampled
    /// requests). `out` = [argmax after `x`].
    pub fn step_plain<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        x: u32,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let p = eng.pos();
        let g = eng.step(pool, x);
        self.note(eng, p, &[x]);
        self.stats.plain_steps += 1;
        self.last = Some((p, 1));
        self.last_h.clear();
        self.last_h.extend_from_slice(eng.hidden(0));
        self.flush(eng, pool, eng.mtp_lanes() - 1);
        out.push(g);
    }

    /// One speculative step: `x` (the next token, not yet in the target) is appended
    /// together with every accepted draft. Returns the greedy tokens that follow, in order:
    /// out[..len-1] were committed to the target with `x` (they equal the accepted drafts),
    /// out[len-1] is the bonus token (not yet in the target: the next call's `x`).
    /// `eng.logits_lane(i)` is the target's logit row after the i-th committed token.
    pub fn step<P: Team + ?Sized>(&mut self, eng: &Engine, pool: &P, x: u32, out: &mut Vec<u32>) {
        self.step_with_sam(eng, pool, x, None, out)
    }

    /// The caller maintains a SAM of committed history only. A full-length
    /// copy hit skips neural drafting. The usual verifier and catch-up still
    /// own all commits, including partial acceptance and early rewind.
    #[expect(clippy::needless_range_loop)]
    pub fn step_with_sam<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        x: u32,
        sam: Option<&crate::dflash::SuffixAutomaton>,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let p = eng.pos();
        let k = self
            .depth
            .min(4)
            .min(eng.verify_lanes() - 1)
            .min(eng.n_ctx.saturating_sub(p + 1));
        self.flush(eng, pool, eng.mtp_lanes() - 1);
        if k == 0 {
            let g = eng.step(pool, x);
            self.note(eng, p, &[x]);
            self.stats.plain_steps += 1;
            self.last = Some((p, 1));
            self.last_h.clear();
            self.last_h.extend_from_slice(eng.hidden(0));
            out.push(g);
            return;
        }
        // draft: seed the pending catch-up pairs (KV only), then (x, h_{P-1}) at P with the
        // head, then the chain. The seeded KV rows are the bits a full MTP run writes.
        let t0 = Instant::now();
        let mut drafts = [0u32; MAX_LANES];
        if sam.is_some_and(|s| {
            s.len() == p
                && s.try_draft(x, 5, k, k, out)
                && out.iter().all(|&t| (t as usize) < eng.plan.desc.n_vocab)
        }) {
            drafts[..k].copy_from_slice(out);
        } else {
            self.flush(eng, pool, 0);
            drafts[0] = eng.mtp_run(pool, &[x], p, &[&self.hl], true);
            self.stats.mtp_runs += 1;
            self.stats.mtp_lanes += 1;
            self.q = p + 1;
            let mut h = eng.hidden(0).to_vec();
            for i in 1..k {
                drafts[i] = eng.mtp_run(pool, &[drafts[i - 1]], p + i, &[&h], true);
                h.copy_from_slice(eng.hidden(0));
                self.stats.mtp_runs += 1;
                self.stats.mtp_lanes += 1;
            }
        }
        out.clear();
        if let Some(f) = &mut self.draft_override {
            for (i, dr) in drafts.iter_mut().enumerate().take(k) {
                *dr = f(p + 1 + i, *dr);
            }
        }
        let t1 = Instant::now();
        // verify [x, d1..dk]
        let mut vt = [0u32; MAX_LANES];
        vt[0] = x;
        vt[1..=k].copy_from_slice(&drafts[..k]);
        let g = eng.verify(pool, &vt[..=k]);
        let relaxed = eng.relax_delta() > 0.0;
        let mut a = 0;
        while a < k {
            let d = drafts[a];
            let ok = if d == g[a] {
                true
            } else if relaxed {
                let (pred_id, pred_val) = eng.gather_argmax_val(a);
                eng.accepts_child(a, a + 1, d, pred_id, pred_val).is_some()
            } else {
                false
            };
            if ok {
                a += 1;
            } else {
                break;
            }
        }
        eng.commit(a + 1);
        let t2 = Instant::now();
        if mtp_trace() {
            eprintln!(
                "oxe mtp step: pos {p} x {x} drafts {:?} target {:?} accepted {a}",
                &drafts[..k],
                &g[..=k]
            );
        }
        // note() skips the anchor only if neural drafting already wrote its KV.
        self.last_h.clear();
        for i in 0..=a {
            self.last_h.extend_from_slice(eng.hidden(i));
        }
        self.note(eng, p, &vt[..=a]);
        self.last = Some((p, a + 1));
        let s = &mut self.stats;
        s.steps += 1;
        s.drafted += k as u64;
        s.accepted += a as u64;
        for i in 0..a {
            s.accepted_at[i] += 1;
        }
        s.tokens_out += a as u64 + 1;
        s.draft_s += (t1 - t0).as_secs_f64();
        s.verify_s += (t2 - t1).as_secs_f64();
        out.extend_from_slice(&drafts[..a]);
        out.push(g[a]);
    }

    /// Keep only the first `m` (>= 1) tokens the last `step` committed (the caller stopped
    /// early, e.g. on EOG inside an accepted run). Valid until the next engine run.
    pub fn rewind(&mut self, eng: &Engine, m: usize) {
        let (p0, n) = self.last.expect("rewind without a step");
        assert!(m >= 1 && m <= n);
        if m == n {
            return;
        }
        eng.commit(m);
        let keep = (p0 + m).saturating_sub(self.q).min(self.cu_tok.len());
        self.cu_tok.truncate(keep);
        self.cu_h.truncate(keep * self.ne);
        self.hl
            .copy_from_slice(&self.last_h[(m - 1) * self.ne..m * self.ne]);
        self.last = Some((p0, m));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{EngineConfig, EngineOptions};
    use crate::testkit::{mini_dense_model, mini_model_ext, GgufWriter};
    use std::{fs, time::Duration};

    fn dense_head(path: &Path, independent: bool) {
        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        w.str("general.architecture", "qwen35");
        w.u32("qwen35.block_count", 5);
        for (name, width) in [
            ("attn_norm", 256),
            ("post_attention_norm", 256),
            ("attn_q_norm", 128),
            ("attn_k_norm", 128),
            ("nextn.enorm", 256),
            ("nextn.hnorm", 256),
            ("nextn.shared_head_norm", 256),
        ] {
            w.tensor(
                &format!("blk.4.{name}.weight"),
                &[width],
                GgmlType::F32,
                width,
            );
        }
        for (i, (name, k, r)) in [
            ("attn_q", 256, 1024),
            ("attn_k", 256, 256),
            ("attn_v", 256, 256),
            ("attn_output", 512, 256),
            ("nextn.eh_proj", 512, 256),
            ("ffn_gate", 256, 512),
            ("ffn_up", 256, 512),
            ("ffn_down", 512, 256),
        ]
        .into_iter()
        .enumerate()
        {
            w.tensor(
                &format!("blk.4.{name}.weight"),
                &[k, r],
                GgmlType::Q8_0,
                90 + i as u64,
            );
        }
        if independent {
            w.tensor(
                "blk.4.nextn.embed_tokens.weight",
                &[256, 64],
                GgmlType::Q8_0,
                803,
            );
            w.tensor(
                "blk.4.nextn.shared_head.weight",
                &[256, 64],
                GgmlType::Q8_0,
                804,
            );
        }
        w.write(path);
    }

    #[test]
    fn nextn_layer_aliases() {
        let mut h = gguf::Header::default();
        for suffix in [
            "eh_proj.weight",
            "shared_head.head.weight",
            "shared_head.norm.weight",
        ] {
            h.tensors.push(gguf::TensorInfo {
                name: format!("model.layers.61.{suffix}"),
                shape: vec![1],
                ty: GgmlType::F32,
                offset: 0,
            });
        }
        let checkpoint = MtpCheckpoint::new(&h, 61);
        assert_eq!(checkpoint.find("nextn.eh_proj.weight"), Some(0));
        assert_eq!(checkpoint.find("nextn.shared_head_head.weight"), Some(1));
        assert_eq!(checkpoint.find("nextn.shared_head_norm.weight"), Some(2));
    }

    #[test]
    fn native_mtp_depth_rejection_and_round_trip() {
        let dir = std::env::temp_dir().join(format!("oxe-nextn-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let opt = LoadOptions {
            cache_dir: Some(dir.clone()),
            threads: 1,
            progress: false,
            sha_from_env: false,
            ..Default::default()
        };
        let pool = sched::Pool::new(&[0], Duration::from_micros(50)).unwrap();
        for (dense, independent) in [(true, true), (true, false), (false, false)] {
            let target = dir.join("target.gguf");
            let sidecar = dir.join("head.gguf");
            let source = if dense {
                mini_dense_model(&target);
                dense_head(&sidecar, independent);
                &sidecar
            } else {
                mini_model_ext(&target, true);
                &target
            };
            let g = Gguf::open(&target).unwrap();
            let d = ModelDesc::from_header(&g.header).unwrap();
            let plan = Plan::build(&g.header, &d, 1, 128).unwrap();
            let ws = WeightStore::load(g, &plan, &opt).unwrap();
            assert_eq!(
                Gguf::open(source)
                    .unwrap()
                    .header
                    .nextn()
                    .unwrap()
                    .unwrap()
                    .first,
                4
            );
            let weights = MtpWeights::load(source, &plan, &opt).unwrap();
            assert_eq!(weights.output.is_some(), independent);
            assert_eq!(weights.embedding.is_some(), independent);
            let cfg = EngineConfig {
                n_ctx: 128,
                logits: true,
                trace: false,
                profile: false,
            };
            let plain = Engine::new(&plan, &ws, cfg.clone()).unwrap();
            let mut tokens = vec![3];
            for i in 0..32 {
                tokens.push(plain.step(&pool, tokens[i]));
            }
            for depth in 1..=4 {
                let eng = Engine::with_options(
                    &plan,
                    &ws,
                    cfg.clone(),
                    EngineOptions {
                        verify_lanes: 5,
                        mtp: Some(&weights),
                        kv_type: None,
                    },
                )
                .unwrap();
                let mut driver = MtpDriver::new(&eng, depth).unwrap();
                if depth == 4 {
                    let mut sam = crate::dflash::SuffixAutomaton::new();
                    let history = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4];
                    sam.extend_slice(&history);
                    driver.prefill(&eng, &pool, &history);
                    let mut copied = Vec::new();
                    driver.step_with_sam(&eng, &pool, 5, Some(&sam), &mut copied);
                    assert_eq!(driver.stats.mtp_runs, 0);
                    let reference = Engine::new(&plan, &ws, cfg.clone()).unwrap();
                    for t in history {
                        reference.step(&pool, t);
                    }
                    let mut x = 5;
                    for t in copied {
                        x = reference.step(&pool, x);
                        assert_eq!(x, t)
                    }
                    eng.reset();
                    driver = MtpDriver::new(&eng, depth).unwrap();
                }
                assert_eq!(driver.prefill(&eng, &pool, &tokens[..3]), tokens[3]);
                let expected = tokens.clone();
                driver.draft_override = Some(Box::new(move |p, _| {
                    if p == 5 {
                        (expected[p] + 1) % 64
                    } else {
                        expected[p]
                    }
                }));
                let mut out = vec![];
                driver.step(&eng, &pool, tokens[3], &mut out);
                assert_eq!(out, &tokens[4..6]);
                driver.rewind(&eng, 1);
                driver.draft_override = None;
                let (q, t, h, prev) = driver.export_state();
                let mut state = vec![];
                eng.write_state(&mut state).unwrap();
                driver.step(&eng, &pool, tokens[4], &mut out);
                let first = out.clone();
                eng.read_state(&mut &state[..], 4).unwrap();
                driver.import_state(&eng, q, t, h, &prev).unwrap();
                while eng.pos() < 24 {
                    let p = eng.pos();
                    driver.step(&eng, &pool, tokens[p], &mut out);
                    if p == 4 {
                        assert_eq!(out, first)
                    }
                    assert_eq!(out, &tokens[p + 1..=p + out.len()]);
                }
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
