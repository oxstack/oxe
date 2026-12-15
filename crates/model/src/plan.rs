//! The static per-token plan (SPEC B.2/B.3, adapted for bit-exactness in M1): phases,
//! per-thread work slices, barriers, and the byte accounting derived from it. Built once at
//! load; immutable afterwards.

use crate::desc::{role, LayerKind, ModelDesc, Role};
use gguf::{Header, TensorInfo};
use std::ops::Range;

pub type Tid = usize;

#[derive(Clone, Debug)]
pub enum Mixer {
    Recurrent {
        qkv: Tid,
        z: Tid,
        beta: Tid,
        alpha: Tid,
        conv1d: Tid,
        a: Tid,
        dt_bias: Tid,
        norm: Tid,
        out: Tid,
    },
    Attention {
        q: Tid,
        /// Separate attention output gate (`minicpm5_moe`: `attn_gate.weight`).
        /// When `None`, the gate is interleaved per-head inside `q` (`qwen35moe`/`qwen35`).
        gate: Option<Tid>,
        k: Tid,
        v: Tid,
        q_norm: Option<Tid>,
        k_norm: Option<Tid>,
        out: Tid,
    },
}

/// The MoE FFN of a layer: router, optional selection bias, routed experts and shared expert.
#[derive(Clone, Debug)]
pub struct MoeTensors {
    pub router: Tid,
    pub exp_probs_b: Option<Tid>,
    pub shexp_gate: Option<Tid>,
    pub gate_exps: Tid,
    pub up_exps: Tid,
    pub down_exps: Tid,
    pub gate_shexp: Tid,
    pub up_shexp: Tid,
    pub down_shexp: Tid,
}

impl MoeTensors {
    pub fn all(&self) -> Vec<Tid> {
        let mut v = vec![self.router, self.gate_exps, self.up_exps, self.down_exps];
        if self.gate_shexp != self.gate_exps {
            v.extend([self.gate_shexp, self.up_shexp, self.down_shexp]);
        }
        if let Some(b) = self.exp_probs_b {
            v.push(b);
        }
        if let Some(g) = self.shexp_gate {
            v.push(g);
        }
        v
    }
}

/// The dense SwiGLU FFN of a `qwen35` layer: down(silu(gate . x) * (up . x)).
#[derive(Clone, Debug)]
pub struct DenseFfn {
    pub gate: Tid,
    pub up: Tid,
    pub down: Tid,
}

#[derive(Clone, Debug)]
pub enum Ffn {
    Moe(MoeTensors),
    Dense(DenseFfn),
}

#[derive(Clone, Debug)]
pub struct LayerTensors {
    pub attn_norm: Tid,
    pub post_norm: Tid,
    pub mixer: Mixer,
    pub ffn: Ffn,
}

impl LayerTensors {
    /// The MoE tensors; only MoE phases call this (a dense layer has none).
    #[inline]
    pub fn moe(&self) -> &MoeTensors {
        match &self.ffn {
            Ffn::Moe(m) => m,
            Ffn::Dense(_) => panic!("MoE tensors of a dense FFN layer"),
        }
    }
    pub fn all(&self) -> Vec<Tid> {
        let mut v = vec![self.attn_norm, self.post_norm];
        match &self.ffn {
            Ffn::Moe(m) => v.extend(m.all()),
            Ffn::Dense(f) => v.extend([f.gate, f.up, f.down]),
        }
        match self.mixer {
            Mixer::Recurrent {
                qkv,
                z,
                beta,
                alpha,
                conv1d,
                a,
                dt_bias,
                norm,
                out,
            } => v.extend([qkv, z, beta, alpha, conv1d, a, dt_bias, norm, out]),
            Mixer::Attention {
                q,
                gate,
                k,
                v: vv,
                q_norm,
                k_norm,
                out,
            } => {
                v.extend([q, k, vv, out]);
                if let Some(g) = gate {
                    v.push(g);
                }
                if let Some(qn) = q_norm {
                    v.push(qn);
                }
                if let Some(kn) = k_norm {
                    v.push(kn);
                }
            }
        }
        v
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PhaseKind {
    RecMix,
    RecOut,
    AttnQkv,
    AttnCore,
    AttnOut,
    MoeRouter,
    MoeGateUp,
    MoeDown,
    Head,
    /// Dense FFN (`qwen35`): post-attention norm, gate/up rows (256-row blocks), SwiGLU and the
    /// down activation blocks.
    DenseGateUp,
    /// Dense FFN down rows + residual.
    DenseDown,
}

impl PhaseKind {
    pub const ALL: [PhaseKind; 11] = [
        PhaseKind::RecMix,
        PhaseKind::RecOut,
        PhaseKind::AttnQkv,
        PhaseKind::AttnCore,
        PhaseKind::AttnOut,
        PhaseKind::MoeRouter,
        PhaseKind::MoeGateUp,
        PhaseKind::MoeDown,
        PhaseKind::Head,
        PhaseKind::DenseGateUp,
        PhaseKind::DenseDown,
    ];
    pub fn name(self) -> &'static str {
        match self {
            PhaseKind::RecMix => "deltanet_mix",
            PhaseKind::RecOut => "deltanet_out",
            PhaseKind::AttnQkv => "attn_qkv",
            PhaseKind::AttnCore => "attn_core",
            PhaseKind::AttnOut => "attn_out",
            PhaseKind::MoeRouter => "moe_router",
            PhaseKind::MoeGateUp => "moe_gate_up",
            PhaseKind::MoeDown => "moe_down",
            PhaseKind::Head => "head",
            PhaseKind::DenseGateUp => "ffn_gate_up",
            PhaseKind::DenseDown => "ffn_down",
        }
    }
    pub fn index(self) -> usize {
        self as usize
    }
}

/// One thread's share of a phase. Row ranges are in tensor rows (multiples of 8), head
/// ranges in heads. Every phase ends with a barrier except the head (the pool join).
#[derive(Clone, Debug, PartialEq)]
pub enum Work {
    /// Delta-net mixing for key heads `kheads` and the value heads that use them
    /// (llama.cpp maps value head v to key head v % n_kheads).
    RecMix {
        kheads: Range<usize>,
    },
    RecOut {
        rows: Range<usize>,
    },
    /// q (+gate) rows of `qheads`; raw K rows `k_rows`; V rows `v_rows` (written to the cache).
    AttnQkv {
        qheads: Range<usize>,
        k_rows: Range<usize>,
        v_rows: Range<usize>,
    },
    /// Row-split `attn_q` + `attn_gate` (when `n_head % nthreads != 0 && attn_gate_separate`):
    /// Q and gate GEMVs split evenly by 8-row groups `q_rows` into shared scratch, then RoPE +
    /// pack run per `qheads` after the existing `AttnQkv` barrier.
    AttnQkvRowSplit {
        qheads: Range<usize>,
        q_rows: Range<usize>,
        k_rows: Range<usize>,
        v_rows: Range<usize>,
    },
    AttnCore {
        qheads: Range<usize>,
    },
    AttnOut {
        rows: Range<usize>,
    },
    /// Router logits rows, and the shared expert's gate/up rows (its h slice).
    MoeRouter {
        rows: Range<usize>,
        sh_rows: Range<usize>,
    },
    /// Routed units (slot j, 256-row block b) flattened as j * blocks + b.
    MoeGateUp {
        units: Range<usize>,
    },
    /// Output rows of every expert's down projection, combined in llama.cpp order.
    MoeDown {
        rows: Range<usize>,
    },
    Head {
        rows: Range<usize>,
    },
    /// Dense FFN rows (whole 256-row blocks) of gate/up and of the h blocks this thread quantises.
    DenseGateUp {
        rows: Range<usize>,
    },
    /// Output rows of the dense down projection.
    DenseDown {
        rows: Range<usize>,
    },
}

#[derive(Clone, Debug)]
pub struct Phase {
    pub kind: PhaseKind,
    pub layer: usize,
    pub barrier_after: bool,
    pub work: Vec<Work>,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub biases: Vec<[Option<Tid>; 3]>,
    pub residual_norms: Vec<[Option<Tid>; 2]>,
    pub rope_factors: [Option<Tid>; 3],
    pub desc: ModelDesc,
    pub nthreads: usize,
    /// Cached positions attended to per token (the new token is written at n_kv - 1).
    pub n_kv: usize,
    pub layers: Vec<LayerTensors>,
    pub embd: Tid,
    pub out_norm: Tid,
    pub output: Tid,
    pub phases: Vec<Phase>,
    /// Rows of the output head per GEMV call (bounds the per-thread scratch).
    pub head_chunk: usize,
}

/// Bytes moved per token, by category (unique DRAM traffic, not counting redundancy).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Budget {
    /// Tensors read in full every token (dense projections, norms, router, shared experts, head).
    pub weights_dense: u64,
    /// Routed experts at top-k / n_expert.
    pub weights_expert: u64,
    pub embedding_row: u64,
    /// Recurrent state read + write.
    pub state_rw: u64,
    pub kv_read: u64,
    pub kv_write: u64,
}

impl Budget {
    /// What model_inspect.py calls active weight bytes per token.
    pub fn weights(&self) -> u64 {
        self.weights_dense + self.weights_expert
    }
    pub fn total(&self) -> u64 {
        self.weights() + self.embedding_row + self.state_rw + self.kv_read + self.kv_write
    }
}

/// Split `n` items into `parts` contiguous ranges, sizes differing by at most one.
pub fn split(n: usize, parts: usize) -> Vec<Range<usize>> {
    (0..parts)
        .map(|i| (n * i / parts)..(n * (i + 1) / parts))
        .collect()
}

/// Split `rows` (a multiple of 8) into per-thread ranges of whole 8-row groups.
#[expect(clippy::manual_is_multiple_of)]
pub fn split_rows(rows: usize, parts: usize) -> Vec<Range<usize>> {
    assert!(rows % 8 == 0, "rows {rows} not a multiple of 8");
    split(rows / 8, parts)
        .into_iter()
        .map(|r| r.start * 8..r.end * 8)
        .collect()
}

fn find(h: &Header, name: &str) -> Result<Tid, String> {
    h.tensors
        .iter()
        .position(|t| t.name == name)
        .ok_or(format!("missing tensor {name}"))
}

impl Plan {
    pub fn build(
        h: &Header,
        desc: &ModelDesc,
        nthreads: usize,
        n_kv: usize,
    ) -> Result<Plan, String> {
        assert!(nthreads >= 1 && n_kv >= 1);
        let mut layers = Vec::new();
        let mut biases = Vec::new();
        let mut residual_norms = Vec::new();
        for (il, kind) in desc.layers.iter().enumerate() {
            let blk = desc.phys_block(il);
            let t = |s: &str| find(h, &format!("blk.{blk}.{s}"));
            biases.push(if desc.transformer.is_some() {
                ["attn_q.bias", "attn_k.bias", "attn_v.bias"].map(|name| t(name).ok())
            } else {
                [None; 3]
            });
            residual_norms.push(if desc.is_gemma() {
                ["post_attention_norm.weight", "post_ffw_norm.weight"].map(|name| t(name).ok())
            } else {
                [None; 2]
            });
            let mixer = match kind {
                LayerKind::Recurrent => Mixer::Recurrent {
                    qkv: t("attn_qkv.weight")?,
                    z: t("attn_gate.weight")?,
                    beta: t("ssm_beta.weight")?,
                    alpha: t("ssm_alpha.weight")?,
                    conv1d: t("ssm_conv1d.weight")?,
                    a: t("ssm_a")?,
                    dt_bias: t("ssm_dt.bias")?,
                    norm: t("ssm_norm.weight")?,
                    out: t("ssm_out.weight")?,
                },
                LayerKind::Attention => Mixer::Attention {
                    q: t("attn_q.weight")?,
                    gate: if desc.has_attn_gate && desc.attn_gate_separate {
                        Some(t("attn_gate.weight")?)
                    } else {
                        None
                    },
                    k: t("attn_k.weight")?,
                    v: t("attn_v.weight")?,
                    q_norm: if desc.has_qk_norm {
                        Some(t("attn_q_norm.weight")?)
                    } else {
                        None
                    },
                    k_norm: if desc.has_qk_norm {
                        Some(t("attn_k_norm.weight")?)
                    } else {
                        None
                    },
                    out: t("attn_output.weight")?,
                },
            };
            let ffn = if desc.layer_is_dense(il) {
                Ffn::Dense(DenseFfn {
                    gate: t("ffn_gate.weight")?,
                    up: t("ffn_up.weight")?,
                    down: t("ffn_down.weight")?,
                })
            } else {
                Ffn::Moe(MoeTensors {
                    router: t("ffn_gate_inp.weight")?,
                    exp_probs_b: if desc.has_exp_probs_b {
                        Some(t("exp_probs_b.bias")?)
                    } else {
                        None
                    },
                    shexp_gate: if desc.has_shexp_gate {
                        Some(t("ffn_gate_inp_shexp.weight")?)
                    } else {
                        None
                    },
                    gate_exps: t("ffn_gate_exps.weight")?,
                    up_exps: t("ffn_up_exps.weight")?,
                    down_exps: t("ffn_down_exps.weight")?,
                    gate_shexp: if desc.ff_shexp == 0 {
                        t("ffn_gate_exps.weight")?
                    } else {
                        t("ffn_gate_shexp.weight")?
                    },
                    up_shexp: if desc.ff_shexp == 0 {
                        t("ffn_up_exps.weight")?
                    } else {
                        t("ffn_up_shexp.weight")?
                    },
                    down_shexp: if desc.ff_shexp == 0 {
                        t("ffn_down_exps.weight")?
                    } else {
                        t("ffn_down_shexp.weight")?
                    },
                })
            };
            let post_norm = if desc.transformer.is_some()
                || desc.arch == "minicpm5_moe"
                || desc.arch == "nanbeige"
            {
                t("ffn_norm.weight")?
            } else {
                t("post_attention_norm.weight")?
            };
            layers.push(LayerTensors {
                attn_norm: t("attn_norm.weight")?,
                post_norm,
                mixer,
                ffn,
            });
        }
        let phases = Self::build_phases(desc, nthreads);
        Ok(Plan {
            biases,
            residual_norms,
            rope_factors: if desc.transformer.is_some() {
                [
                    "rope_freqs.weight",
                    "rope_factors_short.weight",
                    "rope_factors_long.weight",
                ]
                .map(|name| find(h, name).ok())
            } else {
                [None; 3]
            },
            desc: desc.clone(),
            nthreads,
            n_kv,
            layers,
            embd: find(h, "token_embd.weight")?,
            out_norm: find(h, "output_norm.weight")?,
            output: find(h, "output.weight")?,
            phases,
            head_chunk: 256,
        })
    }

    /// Build the static per-thread phase schedule for `desc` at thread count `nthreads`.
    /// Used by [`Plan::build`] and by `Engine`'s secondary `verify_team` schedule when
    /// wide speculative verify (`T >= 4`) unclamps onto the larger `prefill_pool`.
    #[expect(clippy::manual_is_multiple_of)]
    pub fn build_phases(desc: &ModelDesc, nthreads: usize) -> Vec<Phase> {
        assert!(nthreads >= 1);
        let n = nthreads;
        let d = desc;
        let mut phases = Vec::new();
        let kh_split = split(d.ssm_n_kheads, n);
        let qh_split = split(d.n_head, n);
        let units = d.n_expert_used * (d.ff_exp / kernels_sys::QK_K);
        let unit_split = split(units, n);
        for (il, kind) in d.layers.iter().enumerate() {
            match kind {
                LayerKind::Recurrent => {
                    let work = kh_split
                        .iter()
                        .map(|kh| Work::RecMix { kheads: kh.clone() })
                        .collect();
                    phases.push(Phase {
                        kind: PhaseKind::RecMix,
                        layer: il,
                        barrier_after: true,
                        work,
                    });
                    let work = split_rows(d.n_embd, n)
                        .into_iter()
                        .map(|rows| Work::RecOut { rows })
                        .collect();
                    phases.push(Phase {
                        kind: PhaseKind::RecOut,
                        layer: il,
                        barrier_after: true,
                        work,
                    });
                }
                LayerKind::Attention => {
                    let kv_rows = d.n_head_kv * d.head_dim;
                    let (ks, vs) = (split_rows(kv_rows, n), split_rows(kv_rows, n));
                    let work = if d.has_attn_gate && d.attn_gate_separate && d.n_head % n != 0 {
                        let qs = split_rows(d.n_head * d.head_dim, n);
                        (0..n)
                            .map(|t| Work::AttnQkvRowSplit {
                                qheads: qh_split[t].clone(),
                                q_rows: qs[t].clone(),
                                k_rows: ks[t].clone(),
                                v_rows: vs[n - 1 - t].clone(),
                            })
                            .collect()
                    } else {
                        (0..n)
                            .map(|t| Work::AttnQkv {
                                qheads: qh_split[t].clone(),
                                k_rows: ks[t].clone(),
                                v_rows: vs[n - 1 - t].clone(),
                            })
                            .collect()
                    };
                    phases.push(Phase {
                        kind: PhaseKind::AttnQkv,
                        layer: il,
                        barrier_after: true,
                        work,
                    });
                    let work = qh_split
                        .iter()
                        .map(|q| Work::AttnCore { qheads: q.clone() })
                        .collect();
                    phases.push(Phase {
                        kind: PhaseKind::AttnCore,
                        layer: il,
                        barrier_after: true,
                        work,
                    });
                    let work = split_rows(d.n_embd, n)
                        .into_iter()
                        .map(|rows| Work::AttnOut { rows })
                        .collect();
                    phases.push(Phase {
                        kind: PhaseKind::AttnOut,
                        layer: il,
                        barrier_after: true,
                        work,
                    });
                }
            }
            if d.layer_is_dense(il) {
                // gate/up in whole 256-row blocks: each thread quantises the h blocks it wrote
                // for the down projection before the barrier (one phase less than the MoE)
                let work = split(d.ff_dense / kernels_sys::QK_K, n)
                    .into_iter()
                    .map(|b| Work::DenseGateUp {
                        rows: b.start * kernels_sys::QK_K..b.end * kernels_sys::QK_K,
                    })
                    .collect();
                phases.push(Phase {
                    kind: PhaseKind::DenseGateUp,
                    layer: il,
                    barrier_after: true,
                    work,
                });
                let work = split_rows(d.n_embd, n)
                    .into_iter()
                    .map(|rows| Work::DenseDown { rows })
                    .collect();
                phases.push(Phase {
                    kind: PhaseKind::DenseDown,
                    layer: il,
                    barrier_after: true,
                    work,
                });
                continue;
            }
            let sh = split_rows(d.ff_shexp, n);
            let work = split(d.n_expert, n)
                .into_iter()
                .zip(sh)
                .map(|(rows, sh_rows)| Work::MoeRouter { rows, sh_rows })
                .collect();
            phases.push(Phase {
                kind: PhaseKind::MoeRouter,
                layer: il,
                barrier_after: true,
                work,
            });
            let work = unit_split
                .iter()
                .map(|u| Work::MoeGateUp { units: u.clone() })
                .collect();
            phases.push(Phase {
                kind: PhaseKind::MoeGateUp,
                layer: il,
                barrier_after: true,
                work,
            });
            let work = split_rows(d.n_embd, n)
                .into_iter()
                .map(|rows| Work::MoeDown { rows })
                .collect();
            phases.push(Phase {
                kind: PhaseKind::MoeDown,
                layer: il,
                barrier_after: true,
                work,
            });
        }
        let work = split_rows(d.n_vocab, n)
            .into_iter()
            .map(|rows| Work::Head { rows })
            .collect();
        // no barrier_after: the pool's join barrier ends the token
        phases.push(Phase {
            kind: PhaseKind::Head,
            layer: d.n_layer,
            barrier_after: false,
            work,
        });
        phases
    }

    /// True if any attention phase uses row-split `AttnQkvRowSplit`.
    pub fn has_row_split_qkv(&self) -> bool {
        self.phases
            .iter()
            .any(|p| matches!(p.work.first(), Some(Work::AttnQkvRowSplit { .. })))
    }

    /// Barriers per token: one per phase with `barrier_after`, plus the pool join.
    pub fn barriers_per_token(&self) -> usize {
        self.phases.iter().filter(|p| p.barrier_after).count() + 1
    }

    /// Every tensor the plan reads during decode.
    pub fn tensors(&self) -> Vec<Tid> {
        let mut v: Vec<Tid> = self.layers.iter().flat_map(|l| l.all()).collect();
        v.extend(self.biases.iter().flatten().flatten().copied());
        v.extend(self.residual_norms.iter().flatten().flatten().copied());
        v.extend(self.rope_factors.into_iter().flatten());
        v.extend([self.embd, self.out_norm, self.output]);
        v
    }

    /// Unique bytes per token from the tensor table (header) and the state/KV layout.
    pub fn budget(&self, tensors: &[TensorInfo]) -> Budget {
        let d = &self.desc;
        let mut b = Budget::default();
        for id in self.tensors() {
            let t = &tensors[id];
            match role(t, d) {
                Role::Dense => b.weights_dense += t.bytes(),
                Role::Expert => {
                    b.weights_expert += t.bytes() * d.n_expert_used as u64 / d.n_expert as u64
                }
                Role::Embedding => b.embedding_row += t.bytes() / t.shape[1],
                Role::Mtp => {}
            }
        }
        b.state_rw = 2 * (d.recurrent_state_bytes_per_layer() * d.n_recurrent()) as u64;
        b.kv_read = (d.kv_bytes_per_pos_per_layer() * d.n_attention() * self.n_kv) as u64;
        b.kv_write = (d.kv_bytes_per_pos_per_layer() * d.n_attention()) as u64;
        b
    }

    /// Check that every per-thread row/head partition covers its tensor exactly once
    /// (redundant beta/alpha groups excepted: those must cover, overlap allowed).
    pub fn check_coverage(&self) -> Result<(), String> {
        let d = &self.desc;
        fn exact(name: &str, ranges: &[Range<usize>], n: usize) -> Result<(), String> {
            let mut at = 0;
            for r in ranges {
                if r.start != at || r.end < r.start {
                    return Err(format!("{name}: gap or overlap at {at}"));
                }
                at = r.end;
            }
            if at != n {
                return Err(format!("{name}: covers {at} of {n}"));
            }
            Ok(())
        }
        for p in &self.phases {
            let name = format!("{} layer {}", p.kind.name(), p.layer);
            if p.work.len() != self.nthreads {
                return Err(format!(
                    "{name}: {} slices for {} threads",
                    p.work.len(),
                    self.nthreads
                ));
            }
            let ranges =
                |f: &dyn Fn(&Work) -> Range<usize>| p.work.iter().map(f).collect::<Vec<_>>();
            match p.kind {
                PhaseKind::RecMix => exact(
                    &name,
                    &ranges(&|w| match w {
                        Work::RecMix { kheads } => kheads.clone(),
                        _ => 0..0,
                    }),
                    d.ssm_n_kheads,
                )?,
                PhaseKind::RecOut => exact(
                    &name,
                    &ranges(&|w| match w {
                        Work::RecOut { rows } => rows.clone(),
                        _ => 0..0,
                    }),
                    d.n_embd,
                )?,
                PhaseKind::AttnQkv => {
                    exact(
                        &name,
                        &ranges(&|w| match w {
                            Work::AttnQkv { qheads, .. } | Work::AttnQkvRowSplit { qheads, .. } => {
                                qheads.clone()
                            }
                            _ => 0..0,
                        }),
                        d.n_head,
                    )?;
                    if matches!(p.work.first(), Some(Work::AttnQkvRowSplit { .. })) {
                        exact(
                            &name,
                            &ranges(&|w| match w {
                                Work::AttnQkvRowSplit { q_rows, .. } => q_rows.clone(),
                                _ => 0..0,
                            }),
                            d.n_head * d.head_dim,
                        )?;
                    }
                    let kv = d.n_head_kv * d.head_dim;
                    exact(
                        &name,
                        &ranges(&|w| match w {
                            Work::AttnQkv { k_rows, .. } | Work::AttnQkvRowSplit { k_rows, .. } => {
                                k_rows.clone()
                            }
                            _ => 0..0,
                        }),
                        kv,
                    )?;
                    let mut v = ranges(&|w| match w {
                        Work::AttnQkv { v_rows, .. } | Work::AttnQkvRowSplit { v_rows, .. } => {
                            v_rows.clone()
                        }
                        _ => 0..0,
                    });
                    v.sort_by_key(|r| (r.start, r.end));
                    exact(&name, &v, kv)?;
                }
                PhaseKind::AttnCore => exact(
                    &name,
                    &ranges(&|w| match w {
                        Work::AttnCore { qheads } => qheads.clone(),
                        _ => 0..0,
                    }),
                    d.n_head,
                )?,
                PhaseKind::AttnOut => exact(
                    &name,
                    &ranges(&|w| match w {
                        Work::AttnOut { rows } => rows.clone(),
                        _ => 0..0,
                    }),
                    d.n_embd,
                )?,
                PhaseKind::MoeRouter => {
                    exact(
                        &name,
                        &ranges(&|w| match w {
                            Work::MoeRouter { rows, .. } => rows.clone(),
                            _ => 0..0,
                        }),
                        d.n_expert,
                    )?;
                    exact(
                        &name,
                        &ranges(&|w| match w {
                            Work::MoeRouter { sh_rows, .. } => sh_rows.clone(),
                            _ => 0..0,
                        }),
                        d.ff_shexp,
                    )?;
                }
                PhaseKind::MoeGateUp => {
                    let units = d.n_expert_used * (d.ff_exp / kernels_sys::QK_K);
                    exact(
                        &name,
                        &ranges(&|w| match w {
                            Work::MoeGateUp { units } => units.clone(),
                            _ => 0..0,
                        }),
                        units,
                    )?
                }
                PhaseKind::MoeDown => exact(
                    &name,
                    &ranges(&|w| match w {
                        Work::MoeDown { rows } => rows.clone(),
                        _ => 0..0,
                    }),
                    d.n_embd,
                )?,
                PhaseKind::Head => exact(
                    &name,
                    &ranges(&|w| match w {
                        Work::Head { rows } => rows.clone(),
                        _ => 0..0,
                    }),
                    d.n_vocab,
                )?,
                PhaseKind::DenseGateUp => exact(
                    &name,
                    &ranges(&|w| match w {
                        Work::DenseGateUp { rows } => rows.clone(),
                        _ => 0..0,
                    }),
                    d.ff_dense,
                )?,
                PhaseKind::DenseDown => exact(
                    &name,
                    &ranges(&|w| match w {
                        Work::DenseDown { rows } => rows.clone(),
                        _ => 0..0,
                    }),
                    d.n_embd,
                )?,
            }
        }
        Ok(())
    }

    /// Human-readable phase table (for `m0-timing --print-plan`).
    pub fn describe(&self) -> String {
        let mut s = String::new();
        let rec = self.phases.iter().filter(|p| p.layer == 0).count();
        s += &format!(
            "plan: {} threads, {} layers ({} delta-net, {} attention), {} phases, {} barriers/token, n_kv {}\n",
            self.nthreads,
            self.desc.n_layer,
            self.desc.n_recurrent(),
            self.desc.n_attention(),
            self.phases.len(),
            self.barriers_per_token(),
            self.n_kv
        );
        let _ = rec;
        for p in self
            .phases
            .iter()
            .filter(|p| p.layer <= 3 || p.kind == PhaseKind::Head)
        {
            s += &format!(
                "  L{:<2} {:<13} {} {:?}\n",
                p.layer,
                p.kind.name(),
                if p.barrier_after { "B" } else { "-" },
                p.work[0]
            );
        }
        s
    }
}
