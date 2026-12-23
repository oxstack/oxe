//! OXF-3 v1 stores one independently disposable panel per file. Tensor
//! inventory is in name order. All byte ranges are half open.
use crate::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::fs::File;

pub type Digest = [u8; 32];
pub const MAGIC: [u8; 4] = *b"OXF3";
pub const VERSION: u16 = 1;
pub const ENDIAN: u16 = 0x1234;
pub(crate) const MAX_MANIFEST: usize = 1 << 20;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum SourceKind {
    Gguf,
    Safetensors,
    Oxe2,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Layout {
    HmxV73Tile,
    /// Q4_K blocks with aligned 128-byte values and 16-byte metadata planes.
    GpuVec4Aligned,
    /// Signed I8 row pairs interleaved at K=8, 16 bytes per SMMLA operand.
    OryonSmmla,
    Mxfp4PlusEmax,
    /// Paired 24-byte E2M3 blocks followed by an aligned E8M0 plane.
    Mxfp6Vec4,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Dtype {
    Q4K,
    Mxfp4,
    Mxfp6,
    F16,
    F32,
    I8,
    I32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Provenance {
    Reversible,
    Quantized { calibration: Digest },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Oxf3Variant {
    pub layout: Layout,
    pub isa_flags: u64,
    pub kernel_abi: u32,
    pub provenance: Provenance,
    pub working_set_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Tensor {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
    /// Experts, rows and columns. A dense matrix has one expert.
    pub shape: [u64; 3],
    pub dtype: Dtype,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Oxf3Extent {
    pub tensor: u32,
    pub expert: u64,
    pub first_row: u64,
    pub source_offset: u64,
    pub source_bytes: u64,
    pub logical_shape: [u64; 2],
    /// Row and block strides in bytes for each plane. For HmxV73Tile the first stride
    /// advances one eight-row strip. Logical rows must fill 32-row tiles.
    pub strides: [[u64; 2]; 2],
    pub storage: Dtype,
    pub accumulation: Dtype,
    pub permutation: [u8; 2],
    pub padding: [u32; 2],
    pub scale_block: [u32; 2],
    pub alignment: u32,
    pub byte_length: u64,
    /// Optional for legacy panels. BLAKE3 remains mandatory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crc32: Option<u32>,
    pub digest: Digest,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BreakEven {
    pub context: u32,
    pub pack_us: u64,
    pub saved_us_per_run: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Oxf3Companion {
    pub draft_vocab_map: Digest,
    pub hidden_tap: u32,
    pub head: Digest,
    pub svd_rank: Option<u32>,
    pub dflash_depth: Option<u32>,
    pub calibration: Digest,
    pub costs: Vec<BreakEven>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Oxf3Root {
    pub magic: [u8; 4],
    pub version: u16,
    pub endian: u16,
    pub source: SourceKind,
    pub source_digest: Digest,
    pub source_bytes: u64,
    pub graph_id: Digest,
    pub tokenizer_id: Digest,
    pub tensors: Vec<Tensor>,
    pub companions: Vec<Oxf3Companion>,
    pub variant: Oxf3Variant,
    pub extent: Oxf3Extent,
}

impl Oxf3Root {
    pub fn validate_inventory(&self) -> Result<()> {
        ensure(
            self.magic == MAGIC
                && self.version == VERSION
                && self.endian == ENDIAN
                && (1..=4096).contains(&self.tensors.len())
                && self.companions.len() <= 16
                && self.variant.kernel_abi != 0
                && self.variant.working_set_bytes > 0,
        )?;
        let mut previous = "";
        let mut ranges = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            ensure(
                t.name.as_str() > previous
                    && t.name.len() <= 256
                    && t.bytes != 0
                    && t.offset
                        .checked_add(t.bytes)
                        .is_some_and(|end| end <= self.source_bytes)
                    && !t.shape.contains(&0),
            )?;
            let (width, bytes) = match t.dtype {
                Dtype::Q4K => (256, 144),
                Dtype::Mxfp4 => (32, 17),
                Dtype::Mxfp6 => (32, 25),
                Dtype::F16 => (1, 2),
                Dtype::F32 | Dtype::I32 => (1, 4),
                Dtype::I8 => (1, 1),
            };
            let [experts, rows, cols] = t.shape;
            ensure(
                cols.is_multiple_of(width)
                    && experts
                        .checked_mul(rows)
                        .and_then(|n| n.checked_mul(cols / width))
                        .and_then(|n| n.checked_mul(bytes))
                        == Some(t.bytes),
            )?;
            ranges.push((t.offset, t.offset + t.bytes));
            previous = &t.name;
        }
        ranges.sort_unstable();
        ensure(ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0))?;
        for c in &self.companions {
            ensure(c.costs.len() <= 128 && c.svd_rank != Some(0) && c.dflash_depth != Some(0))?;
        }
        Ok(())
    }
}

/// Hash once for a batch of panels. The source inode must stay immutable.
pub struct Source {
    pub(crate) file: File,
    digest: Digest,
}

impl Source {
    pub fn bind(file: File) -> Result<Self> {
        Self::bind_idle(file, || Ok(()))
    }
    pub fn bind_idle(
        mut file: File,
        mut checkpoint: impl FnMut() -> std::io::Result<()>,
    ) -> Result<Self> {
        use std::io::Seek;
        file.rewind()?;
        let mut hash = blake3::Hasher::new();
        let mut buf = vec![0; 64 << 10];
        loop {
            checkpoint()?;
            let n = std::io::Read::read(&mut file, &mut buf)?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
        Ok(Self {
            file,
            digest: *hash.finalize().as_bytes(),
        })
    }

    pub fn digest(&self) -> Digest {
        self.digest
    }
}

impl Oxf3Extent {
    /// Select complete rows of one expert. The packer computes all
    /// physical fields from the source inventory and kernel ABI.
    pub fn rows(tensor: u32, expert: u64, first_row: u64, count: u64, alignment: u32) -> Self {
        Self {
            tensor,
            expert,
            first_row,
            alignment,
            source_offset: 0,
            source_bytes: 0,
            logical_shape: [count, 0],
            strides: [[0; 2]; 2],
            storage: Dtype::Q4K,
            accumulation: Dtype::F32,
            permutation: [0, 1],
            padding: [0; 2],
            scale_block: [0; 2],
            byte_length: 0,
            crc32: None,
            digest: [0; 32],
        }
    }
}
