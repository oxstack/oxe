//! Header-only architecture inspection. No backend selection or tensor execution.
//! Use [detect()] for partial inventories and [validate()] for a complete transformer.
//! Text encoders and VAEs are external contracts, checked separately by [validate_pipeline].
//!
//! ```
//! use image_spec::{detect, families, validate, Variant, ExecutionStatus};
//! let inv = families::synthetic(Variant::ZImageTurbo)?;
//! let found = detect(&inv)?;
//! assert_eq!(found.execution, ExecutionStatus::RecognizedPending);
//! let profile = families::miniature(Variant::ZImageTurbo);
//! let verified = validate(&profile, &inv)?;
//! assert_eq!(verified.weight_bytes, profile.dense_bytes(2)?);
//! # Ok::<(), image_spec::Diagnostic>(())
//! ```
//!
//! For local checkpoints use [Inventory::open] and [families::spec]. Prefer
//! opening the pipeline directory to retain config and model index evidence.
//! An explicit `image_variant` in either JSON object can distinguish variants
//! sharing all tensor shapes. Validation never upgrades execution status.
//! Mappings describe names and shapes only, not numerical equivalence.
mod descriptor;
mod detect;
pub mod families;
mod inventory;
mod tensor;
mod validate;
pub use descriptor::*;
pub use detect::*;
pub use inventory::*;
use serde::{Deserialize, Serialize};
pub use tensor::*;
pub use validate::*;

pub type Result<T> = std::result::Result<T, Diagnostic>;
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Problem {
    InvalidHeader,
    Overflow,
    Duplicate,
    UnknownArchitecture,
    MixedArchitecture,
    MissingComponent,
    MissingTensor,
    UnexpectedTensor,
    InvalidShape,
    InvalidType,
    InvalidConfig,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub problem: Problem,
    pub message: String,
}
impl Diagnostic {
    pub(crate) fn new(problem: Problem, message: impl Into<String>) -> Self {
        Self {
            problem,
            message: message.into(),
        }
    }
    pub(crate) fn overflow() -> Self {
        Self::new(
            Problem::Overflow,
            "tensor size or memory estimate exceeds addressable range",
        )
    }
    pub(crate) fn header(e: impl std::fmt::Display) -> Self {
        Self::new(Problem::InvalidHeader, e.to_string())
    }
}
impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.problem, self.message)
    }
}
impl std::error::Error for Diagnostic {}
