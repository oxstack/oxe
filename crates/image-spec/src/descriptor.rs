use crate::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Family {
    Flux2Klein,
    Ideogram46,
    ZImage,
    Flux1,
    QwenImage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Variant {
    Klein4B,
    Ideogram46,
    ZImage,
    ZImageTurbo,
    Schnell,
    Dev,
    Kontext,
    QwenImage,
    QwenImageEdit,
}
impl Variant {
    pub const ALL: [Self; 9] = [
        Self::Klein4B,
        Self::Ideogram46,
        Self::ZImage,
        Self::ZImageTurbo,
        Self::Schnell,
        Self::Dev,
        Self::Kontext,
        Self::QwenImage,
        Self::QwenImageEdit,
    ];
    pub fn family(self) -> Family {
        match self {
            Self::Klein4B => Family::Flux2Klein,
            Self::Ideogram46 => Family::Ideogram46,
            Self::ZImage | Self::ZImageTurbo => Family::ZImage,
            Self::Schnell | Self::Dev | Self::Kontext => Family::Flux1,
            Self::QwenImage | Self::QwenImageEdit => Family::QwenImage,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Topology {
    DoubleSingleStream,
    RefinerJointStream,
    UnifiedDit,
    JointMmDit,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionStatus {
    ExecutionReady,
    RecognizedPending,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Certification {
    Recognized,
    InventoryVerified,
    ReferenceVerified,
    CheckpointVerified,
    Accelerated,
    Recommended,
}
/// Architectural capabilities. Always consult execution status before offering a run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capabilities {
    pub generate: bool,
    pub edit: bool,
    pub lora: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextEncoder {
    Qwen3_4B,
    IdeogramQwen,
    ClipAndT5,
    Qwen25Vl,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextContract {
    pub encoder: TextEncoder,
    pub context_width: u64,
    pub pooled_width: Option<u64>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Vae {
    Flux2,
    Ideogram46,
    Flux1,
    QwenImage,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeContract {
    pub model: Vae,
    pub packed_width: u64,
    pub reference_width: Option<u64>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ImageSpec {
    pub variant: Variant,
    pub family: Family,
    pub topology: Topology,
    pub execution: ExecutionStatus,
    pub certification: Certification,
    pub capabilities: Capabilities,
    pub text: TextContract,
    pub vae: VaeContract,
    pub hidden: u64,
    pub head_dim: u64,
    pub intermediate: u64,
    pub blocks: u32,
    pub single_blocks: u32,
    pub tensors: Vec<TensorSpec>,
}
impl ImageSpec {
    /// Dense weight storage only. Does not include activations or companion models.
    pub fn dense_bytes(&self, element_bytes: u64) -> Result<u64> {
        if element_bytes == 0 {
            return Err(Diagnostic::new(
                Problem::InvalidType,
                "zero bytes per element",
            ));
        }
        self.tensors.iter().try_fold(0u64, |total, t| {
            let n = elements(&t.primary.shape)?;
            n.checked_mul(element_bytes)
                .and_then(|n| total.checked_add(n))
                .ok_or_else(Diagnostic::overflow)
        })
    }
}

impl Family {
    pub fn execution(self) -> ExecutionStatus {
        match self {
            Self::Flux2Klein | Self::Ideogram46 => ExecutionStatus::ExecutionReady,
            Self::ZImage | Self::Flux1 | Self::QwenImage => ExecutionStatus::RecognizedPending,
        }
    }
}

/// Transformer architecture, including canonical roles and alternate layouts.
pub type ArchitectureSpec = ImageSpec;
