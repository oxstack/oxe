//! All name resolution and shape checks happen before a session can execute.
use super::*;
use fitq::{
    container_v1::Container,
    container_v2::{Folder, Shard},
    descriptor::MatrixPlan,
};
use serde_json::Value;
use std::borrow::Cow;

enum Mapping {
    V1(Container),
    V2(Folder, Vec<Shard>),
}
/// Backing files must remain immutable until the last session is dropped.
pub struct Checkpoint {
    map: Mapping,
    bytes: u64,
}
impl Checkpoint {
    /// Verify every tensor and shard. `available` is the caller's resident weight allowance.
    pub fn open(path: &Path, available: u64) -> Result<Self> {
        if path.is_dir() {
            let folder = Folder::open(path)?;
            let records = folder.manifest()["meta"]["shards"]
                .as_array()
                .ok_or_else(invalid)?;
            let bytes = records
                .iter()
                .try_fold(0u64, |s, v| s.checked_add(v["bytes"].as_u64()?))
                .ok_or_else(invalid)?;
            ensure(bytes <= available && folder.a8_block_size() == Some(128))?;
            let shards = (0..records.len())
                .map(|i| folder.load(i))
                .collect::<Result<_>>()?;
            Ok(Self {
                map: Mapping::V2(folder, shards),
                bytes,
            })
        } else {
            let mut bytes = 0;
            let file = Container::open_with_admission(path, |_, size| {
                bytes = size;
                ensure(size <= available)
            })?;
            Ok(Self {
                map: Mapping::V1(file),
                bytes,
            })
        }
    }
    pub fn budget(&self, context: usize) -> Result<Minicpm5FitqBudget> {
        Minicpm5FitqBudget::new(self.bytes, context)
    }
    fn root(&self) -> &Value {
        match &self.map {
            Mapping::V1(f) => f.header(),
            Mapping::V2(f, _) => f.manifest(),
        }
    }
    fn record(&self, name: &str) -> &Value {
        &self.root()["tensors"][name]
    }
    fn part(&self, name: &str, key: &str) -> Result<&[u8]> {
        match &self.map {
            Mapping::V1(f) => f.part(name, key),
            Mapping::V2(f, shards) => f
                .shard_for(name)
                .and_then(|i| shards.get(i))
                .and_then(|s| s.part(name, key)),
        }
        .ok_or_else(invalid)
    }
    fn exact(&self, name: &str, dims: &[usize]) -> Result<Exact<'_>> {
        let r = self.record(name);
        ensure(r["kind"] == "exact" && r["shape"] == serde_json::json!(dims))?;
        let data = self.part(name, "data")?;
        match r["dtype"].as_str() {
            Some("F32") => Ok(Exact::Float(data)),
            Some("BF16") => Ok(Exact::Brain(data)),
            Some("F16") => Ok(Exact::Half(data)),
            _ => Err(invalid()),
        }
    }
    fn vector(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        self.exact(name, &[n])?.row(0, n)
    }
    fn matrix(&self, name: &str, n: usize, k: usize) -> Result<Matrix<'_>> {
        let (plan, scales) = match &self.map {
            Mapping::V1(f) => {
                let plan = f.plan(name).ok_or_else(invalid)?;
                ensure((plan.n, plan.k) == (n, k))?;
                let mut scales = vec![0.; n];
                f.projection(name, &mut scales)?;
                (plan, Cow::Owned(scales))
            }
            Mapping::V2(f, shards) => {
                let s = f
                    .shard_for(name)
                    .and_then(|i| shards.get(i))
                    .ok_or_else(invalid)?;
                let p = s.projection(name)?;
                ensure((p.plan.n, p.plan.k) == (n, k))?;
                (p.plan, Cow::Borrowed(p.scales))
            }
        };
        let r = self.record(name);
        ensure(
            matches!(r["rot_in"].as_u64(), Some(1 | 128))
                && matches!(r["rot_out"].as_u64(), Some(1 | 128)),
        )?;
        let signs = match r["sign_in"].as_str() {
            Some(id) => self.part(id, "bits")?,
            None => &[],
        };
        ensure(signs.len() == if r["rot_in"] == 1 { 0 } else { k / 8 })?;
        let out_signs = if r["rot_out"] == 1 {
            None
        } else {
            Some(self.part(name, "out_signs")?)
        };
        let weights = self.part(
            name,
            if plan.code == CodeId::Plain8 {
                "u8"
            } else {
                "streams"
            },
        )?;
        Ok(Matrix {
            plan,
            weights,
            scales,
            signs,
            out_signs,
        })
    }
    fn expert(&self, p: &str, d: usize, ff: usize) -> Result<Expert<'_>> {
        Ok(Expert {
            gate: self.matrix(&format!("{p}.gate_proj.weight"), ff, d)?,
            up: self.matrix(&format!("{p}.up_proj.weight"), ff, d)?,
            down: self.matrix(&format!("{p}.down_proj.weight"), d, ff)?,
        })
    }
    pub(super) fn bind(&self, g: Geometry) -> Result<Weights<'_>> {
        let root = self.root();
        let meta = &root["meta"];
        for arch in [
            &meta["architecture"],
            &meta["model_type"],
            &meta["config"]["model_type"],
        ] {
            ensure(arch.is_null() || arch == "minicpm5_moe" || arch == "MiniCPM5MoEForCausalLM")?;
        }
        // The fixed target must not silently ignore extra layers, experts,
        // projections or biases. Signs can be shared by any number of matrices.
        let count = root["tensors"]
            .as_object()
            .ok_or_else(invalid)?
            .values()
            .filter(|r| r["kind"] != "signs")
            .count();
        let mtp = if root["tensors"].get("mtp.proj.weight").is_some() {
            Some(
                self.exact("mtp.proj.weight", &[g.hidden, 2 * g.hidden])?
                    .row(0, 2 * g.hidden * g.hidden)?,
            )
        } else {
            None
        };
        ensure(
            count
                == usize::from(mtp.is_some())
                    + 3
                    + 6 * g.layers
                    + 3
                    + (g.layers - 1) * (2 + 3 * (g.experts + 1)),
        )?;
        let d = g.hidden;
        let q = g.heads * HEAD;
        let kv = g.kv * HEAD;
        let embedding = self.exact("model.embed_tokens.weight", &[g.vocab, d])?;
        let head = self.matrix("lm_head.weight", g.vocab, d)?;
        let norm = self.vector("model.norm.weight", d)?;
        let mut layers = Vec::new();
        let mut experts = Vec::new();
        for i in 0..g.layers {
            let base = format!("model.layers.{i}");
            let mlp = format!("{base}.mlp");
            let att = |name: &str, n, k| {
                self.matrix(&format!("{base}.self_attn.{name}_proj.weight"), n, k)
            };
            let start = experts.len();
            let router = if i == 0 {
                experts.push(self.expert(&mlp, d, g.dense)?);
                None
            } else {
                for e in 0..g.experts {
                    experts.push(self.expert(&format!("{mlp}.experts.{e}"), d, g.ff)?);
                }
                experts.push(self.expert(&format!("{mlp}.shared_experts"), d, g.ff)?);
                let name = format!("{mlp}.gate.weight");
                let gate = if self.record(&name)["kind"] == "exact" {
                    let exact = self.exact(&name, &[g.experts, d])?;
                    Router::Exact(exact.row(0, g.experts * d)?)
                } else {
                    Router::Native(self.matrix(&name, g.experts, d)?)
                };
                Some((
                    gate,
                    self.vector(&format!("{mlp}.gate.e_score_correction_bias"), g.experts)?,
                ))
            };
            layers.push(Layer {
                input: self.vector(&format!("{base}.input_layernorm.weight"), d)?,
                post: self.vector(&format!("{base}.post_attention_layernorm.weight"), d)?,
                q: att("q", 2 * q, d)?,
                k: att("k", kv, d)?,
                v: att("v", kv, d)?,
                o: att("o", d, q)?,
                router,
                start,
            });
        }
        Ok(Weights {
            mtp,
            embedding,
            head,
            norm,
            layers,
            experts,
        })
    }
}
pub(super) enum Exact<'a> {
    Float(&'a [u8]),
    Brain(&'a [u8]),
    Half(&'a [u8]),
}
impl Exact<'_> {
    pub(super) fn row(&self, id: usize, n: usize) -> Result<Vec<f32>> {
        let mut values = Vec::with_capacity(n);
        self.append(id, n, &mut values)?;
        Ok(values)
    }
    pub(super) fn append(&self, id: usize, n: usize, values: &mut Vec<f32>) -> Result<()> {
        let start = values.len();
        match self {
            Self::Float(b) => values.extend(
                b.as_chunks::<4>().0[id * n..][..n]
                    .iter()
                    .map(|&x| f32::from_le_bytes(x)),
            ),
            Self::Brain(b) => values.extend(
                b.as_chunks::<2>().0[id * n..][..n]
                    .iter()
                    .map(|&x| f32::from_bits((u16::from_le_bytes(x) as u32) << 16)),
            ),
            Self::Half(b) => values.extend(
                b.as_chunks::<2>().0[id * n..][..n]
                    .iter()
                    .map(|&x| oxn::tiles::half_to_f32(u16::from_le_bytes(x))),
            ),
        };
        ensure(values[start..].iter().all(|x| x.is_finite()))
    }
}
#[repr(C, align(64))]
pub(super) struct Matrix<'a> {
    pub plan: MatrixPlan,
    pub weights: &'a [u8],
    pub scales: Cow<'a, [f32]>,
    pub signs: &'a [u8],
    pub out_signs: Option<&'a [u8]>,
}
#[repr(C, align(64))]
pub(super) struct Expert<'a> {
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
}
pub(super) enum Router<'a> {
    Exact(Vec<f32>),
    Native(Matrix<'a>),
}
#[repr(C, align(64))]
pub(super) struct Layer<'a> {
    pub input: Vec<f32>,
    pub post: Vec<f32>,
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub v: Matrix<'a>,
    pub o: Matrix<'a>,
    pub router: Option<(Router<'a>, Vec<f32>)>,
    pub start: usize,
}
pub(super) struct Weights<'a> {
    pub mtp: Option<Vec<f32>>,
    pub embedding: Exact<'a>,
    pub head: Matrix<'a>,
    pub norm: Vec<f32>,
    pub layers: Vec<Layer<'a>>,
    pub experts: Vec<Expert<'a>>,
}
