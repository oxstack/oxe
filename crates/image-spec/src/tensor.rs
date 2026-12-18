use crate::*;
pub use oxe_safetensors::Dtype as SafeDtype;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    ImageInput,
    TextInput,
    Time,
    Modulation,
    Normalization,
    Qkv,
    AttentionOutput,
    GateUp,
    MlpInput,
    MlpOutput,
    Output,
    Embedding,
    Bias,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Mapping {
    pub name: String,
    pub shape: Vec<u64>,
}
/// Exactly one representation must be present. Split pieces are in row order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TensorSpec {
    pub role: Role,
    pub primary: Mapping,
    pub aliases: Vec<String>,
    pub split: Vec<Mapping>,
}
impl TensorSpec {
    pub(crate) fn alias(&mut self, name: impl Into<String>) -> &mut Self {
        self.aliases.push(name.into());
        self
    }
    pub(crate) fn pieces<const N: usize>(&mut self, names: [String; N], rows: u64) -> &mut Self {
        self.split = names
            .into_iter()
            .map(|name| {
                let mut shape = self.primary.shape.clone();
                shape[0] = rows;
                Mapping { name, shape }
            })
            .collect();
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dtype {
    Safe(SafeDtype),
    Ggml(u32),
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tensor {
    /// Outer to inner, including for GGUF matrices.
    pub shape: Vec<u64>,
    pub dtype: Dtype,
    pub bytes: u64,
}
pub(crate) fn elements(shape: &[u64]) -> Result<u64> {
    if shape.is_empty() || shape.len() > 16 || shape.contains(&0) {
        return Err(Diagnostic::new(
            Problem::InvalidShape,
            format!("invalid dimensions {shape:?}"),
        ));
    }
    shape.iter().try_fold(1u64, |n, &d| {
        n.checked_mul(d).ok_or_else(Diagnostic::overflow)
    })
}
impl Tensor {
    pub fn new(shape: Vec<u64>, dtype: Dtype) -> Result<Self> {
        // A safetensors scalar has one element. Keep GGML and weight dimensions strict.
        if let ([], Dtype::Safe(t)) = (shape.as_slice(), &dtype) {
            let bytes = t.size() as u64;
            return Ok(Self {
                shape,
                dtype,
                bytes,
            });
        }
        let count = elements(&shape)?;
        let (block, size) = match &dtype {
            Dtype::Safe(s) => (
                1,
                u64::try_from(s.size()).map_err(|_| Diagnostic::overflow())?,
            ),
            Dtype::Ggml(id) => {
                let (_, block, size) = gguf::GgmlType(*id).info().ok_or_else(|| {
                    Diagnostic::new(Problem::InvalidType, format!("unknown GGML type {id}"))
                })?;
                (block, size)
            }
        };
        if shape.last().and_then(|d| d.checked_rem(block)) != Some(0) {
            return Err(Diagnostic::new(
                Problem::InvalidShape,
                format!("row must span whole blocks of {block}"),
            ));
        }
        let bytes = count
            .checked_div(block)
            .and_then(|n| n.checked_mul(size))
            .ok_or_else(Diagnostic::overflow)?;
        Ok(Self {
            shape,
            dtype,
            bytes,
        })
    }
    pub(crate) fn check(&self, name: &str) -> Result<()> {
        if self.dtype == Dtype::Safe(SafeDtype::I64)
            && !matches!(
                (name.rsplit('.').next(), self.shape.as_slice()),
                (Some("num_batches_tracked"), [] | [1]) | (Some("num_updates"), [])
            )
        {
            return Err(Diagnostic::new(
                Problem::InvalidType,
                format!("{name}: expected I64 only for scalar BatchNorm or EMA counters"),
            ));
        }
        if Self::new(self.shape.clone(), self.dtype.clone())?.bytes != self.bytes {
            return Err(Diagnostic::header(format!(
                "{name}: inconsistent byte count"
            )));
        }
        Ok(())
    }
}
