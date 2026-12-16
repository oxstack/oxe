//! The Flash model as stored: 4 GGUF shards (header-only parse), tensor lookup by name across
//! shards, and the per-layer geometry the plan needs. Hyper-parameters are read from the
//! metadata and checked against the values this prototype was written for.

use crate::ffi::W;
use std::path::{Path, PathBuf};

pub const N_LAYER: usize = 48;
pub const N_EMBD: usize = 2560;
pub const N_HC: usize = 4; // hyper-connection streams
pub const HC_RANK: usize = 320;
pub const N_EXPERT: usize = 512;
pub const TOP_K: usize = 10;
pub const FF_EXP: usize = 640;
pub const N_VOCAB: usize = 248320;
// gated delta net
pub const SSM_INNER: usize = 6144; // 48 value heads x 128
pub const SSM_V_HEADS: usize = 48;
pub const SSM_K_HEADS: usize = 16;
pub const SSM_D: usize = 128;
pub const SSM_CONV: usize = 4;
pub const SSM_QKV: usize = 2 * SSM_K_HEADS * SSM_D + SSM_INNER; // 10240
                                                                // attention
pub const N_HEAD: usize = 24;
pub const N_HEAD_KV: usize = 2;
pub const HEAD_D: usize = 256;
pub const IDX_HEADS: usize = 4;
pub const IDX_D: usize = 128;
// per-layer embeddings (N-gram table)
pub const PLE_LAYER: usize = 1;
pub const PLE_HEADS: usize = 16;
pub const PLE_DIM: usize = 160; // values per stored row
pub const PLE_ROW_BYTES: usize = 90; // IQ4_NL, 5 blocks

#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub shard: usize,
    /// absolute byte offset in the shard file
    pub off: u64,
    pub bytes: u64,
    pub w: W,
    pub shape: Vec<u64>,
}

pub struct Shards {
    pub paths: Vec<PathBuf>,
    pub files: Vec<gguf::Gguf>,
    pub tensors: Vec<Tensor>,
}

impl Shards {
    /// Open every `*-0000N-of-0000M.gguf` in `dir` (or the shard set of the given first file).
    pub fn open(dir: &Path) -> Result<Shards, String> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "gguf").unwrap_or(false))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(format!("no .gguf in {}", dir.display()));
        }
        let mut files = Vec::new();
        let mut tensors = Vec::new();
        let mut trunk_paths = Vec::new();
        for p in &paths {
            let g = gguf::Gguf::open(p).map_err(|e| e.0)?;
            // A separate MTP GGUF may live next to the shards. Keep it out
            // of the expert-sidecar manifest and dense arena.
            if g.header
                .get("split.count")
                .and_then(gguf::Value::as_u64)
                .unwrap_or(1)
                <= 1
                && g.header.tensor(crate::mtp_head::HEAD_MARKER).is_some()
                && g.header
                    .tensors
                    .iter()
                    .all(|t| t.name.starts_with("blk.48."))
            {
                continue;
            }
            let i = files.len();
            trunk_paths.push(p.clone());
            for t in &g.header.tensors {
                if t.name.starts_with("blk.48.") {
                    continue; // mapped independently by HeadFile
                }
                let w = W::from_ggml(t.ty.0)
                    .ok_or_else(|| format!("{}: unsupported type {}", t.name, t.ty.0))?;
                validate_layout(t, w.block())?;
                tensors.push(Tensor {
                    name: t.name.clone(),
                    shard: i,
                    off: g.header.data_offset + t.offset,
                    bytes: t.bytes(),
                    w,
                    shape: t.shape.clone(),
                });
            }
            files.push(g);
        }
        let s = Shards {
            paths: trunk_paths,
            files,
            tensors,
        };
        s.check_hparams()?;
        Ok(s)
    }

    pub fn embedded_head(&self) -> Option<&Path> {
        self.files
            .iter()
            .find(|f| f.header.tensor(crate::mtp_head::HEAD_MARKER).is_some())
            .map(|f| f.path.as_path())
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
    pub fn req(&self, name: &str) -> &Tensor {
        self.get(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"))
    }

    fn meta_u64(&self, key: &str) -> Option<u64> {
        self.files
            .iter()
            .find_map(|f| f.header.get(key).and_then(|v| v.as_u64()))
    }

    fn check_hparams(&self) -> Result<(), String> {
        let arch = self
            .files
            .iter()
            .find_map(|f| f.header.architecture().map(|s| s.to_string()));
        if arch.as_deref() != Some("qwen4exp") {
            return Err(format!("architecture {arch:?}, expected qwen4exp"));
        }
        let want: [(&str, u64); 9] = [
            ("qwen4exp.block_count", N_LAYER as u64),
            ("qwen4exp.embedding_length", N_EMBD as u64),
            ("qwen4exp.expert_count", N_EXPERT as u64),
            ("qwen4exp.expert_used_count", TOP_K as u64),
            ("qwen4exp.expert_feed_forward_length", FF_EXP as u64),
            ("qwen4exp.ssm.inner_size", SSM_INNER as u64),
            ("qwen4exp.hyper_connection.count", N_HC as u64),
            ("qwen4exp.hyper_connection.low_rank", HC_RANK as u64),
            ("qwen4exp.attention.head_count", N_HEAD as u64),
        ];
        for (k, v) in want {
            if k == "qwen4exp.block_count"
                && self.meta_u64(k) == Some(v + 1)
                && self.embedded_head().is_some()
            {
                continue;
            }
            if self.meta_u64(k) != Some(v) {
                return Err(format!(
                    "{k} = {:?}, prototype written for {v}",
                    self.meta_u64(k)
                ));
            }
        }
        Ok(())
    }

    /// The PLE head offsets / vocab sizes (16 heads) from the metadata.
    pub fn ple_heads(&self) -> (Vec<u64>, Vec<u64>) {
        let arr = |key: &str| -> Vec<u64> {
            self.files
                .iter()
                .find_map(|f| match f.header.get(key) {
                    Some(gguf::Value::Array(v)) => {
                        Some(v.iter().filter_map(|x| x.as_u64()).collect())
                    }
                    _ => None,
                })
                .unwrap_or_default()
        };
        (
            arr("qwen4exp.ple.head_offsets"),
            arr("qwen4exp.ple.head_vocab_sizes"),
        )
    }

    pub fn meta_u64_pub(&self, key: &str) -> Option<u64> {
        self.meta_u64(key)
    }
    pub fn u64_array(&self, key: &str) -> Vec<u64> {
        self.files
            .iter()
            .find_map(|f| match f.header.get(key) {
                Some(gguf::Value::Array(v)) => Some(v.iter().filter_map(|x| x.as_u64()).collect()),
                _ => None,
            })
            .unwrap_or_default()
    }

    pub fn is_attn_layer(&self, l: usize) -> bool {
        self.get(&format!("blk.{l}.attn_q.weight")).is_some()
    }
}

/// Expert projection geometry of one layer.
#[derive(Clone, Copy, Debug)]
pub struct ExpertGeom {
    pub gate_w: W,
    pub down_w: W,
    pub gate_bytes: usize, // per expert, = up bytes
    pub down_bytes: usize,
    /// gate + up + down of one expert
    pub record: usize,
    /// record rounded up to 4 KiB (sidecar stride and cache slot size)
    pub slot: usize,
}

pub fn expert_geom(s: &Shards, l: usize) -> ExpertGeom {
    let g = s.req(&format!("blk.{l}.ffn_gate_exps.weight"));
    let u = s.req(&format!("blk.{l}.ffn_up_exps.weight"));
    let d = s.req(&format!("blk.{l}.ffn_down_exps.weight"));
    assert_eq!(g.w, u.w);
    assert_eq!(g.shape, vec![N_EMBD as u64, FF_EXP as u64, N_EXPERT as u64]);
    assert_eq!(d.shape, vec![FF_EXP as u64, N_EMBD as u64, N_EXPERT as u64]);
    let gate_bytes = g.w.row_bytes(N_EMBD) * FF_EXP;
    let down_bytes = d.w.row_bytes(FF_EXP) * N_EMBD;
    assert_eq!(g.bytes as usize, gate_bytes * N_EXPERT);
    assert_eq!(d.bytes as usize, down_bytes * N_EXPERT);
    let record = 2 * gate_bytes + down_bytes;
    ExpertGeom {
        gate_w: g.w,
        down_w: d.w,
        gate_bytes,
        down_bytes,
        record,
        slot: record.div_ceil(4096) * 4096,
    }
}

pub(crate) fn validate_layout(
    t: &gguf::TensorInfo,
    (block, bytes): (usize, usize),
) -> Result<(), String> {
    if t.shape.is_empty()
        || t.shape.len() > 4
        || t.shape.iter().any(|&x| x == 0 || x > i64::MAX as u64)
        || !t.shape[0].is_multiple_of(block as u64)
        || t.checked_elements()
            .filter(|&n| n <= i64::MAX as u64)
            .and_then(|n| (n / block as u64).checked_mul(bytes as u64))
            .is_none_or(|n| n != t.bytes() || n > isize::MAX as u64)
    {
        return Err(format!(
            "{}: invalid {} layout {:?}",
            t.name,
            t.ty.name(),
            t.shape
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn embedded_and_separate_heads_stay_out_of_trunk() {
        use crate::mtp_head::{HeadFile, HEAD_MARKER};
        fn string(buf: &mut Vec<u8>, s: &str) {
            buf.extend((s.len() as u64).to_le_bytes());
            buf.extend(s.as_bytes());
        }
        fn write(path: &Path, head: bool, trunk: bool) {
            let mut ts = Vec::new();
            if trunk {
                ts.extend([("blk.0.q", 6u32), ("blk.0.k", 7), ("blk.0.v", 16)]);
            }
            if head {
                ts.push((HEAD_MARKER, 6));
            }
            let meta = [
                ("block_count", if head && trunk { 49u32 } else { 48 }),
                ("embedding_length", 2560),
                ("expert_count", 512),
                ("expert_used_count", 10),
                ("expert_feed_forward_length", 640),
                ("ssm.inner_size", 6144),
                ("hyper_connection.count", 4),
                ("hyper_connection.low_rank", 320),
                ("attention.head_count", 24),
            ];
            let mut buf = b"GGUF".to_vec();
            buf.extend(3u32.to_le_bytes());
            buf.extend((ts.len() as u64).to_le_bytes());
            buf.extend((1 + meta.len() as u64).to_le_bytes());
            string(&mut buf, "general.architecture");
            buf.extend(8u32.to_le_bytes());
            string(&mut buf, "qwen4exp");
            for (key, value) in meta {
                string(&mut buf, &format!("qwen4exp.{key}"));
                buf.extend(4u32.to_le_bytes());
                buf.extend(value.to_le_bytes());
            }
            for (i, (name, id)) in ts.iter().enumerate() {
                string(&mut buf, name);
                buf.extend(1u32.to_le_bytes());
                buf.extend(256u64.to_le_bytes());
                buf.extend(id.to_le_bytes());
                buf.extend((256 * i as u64).to_le_bytes());
            }
            buf.resize(buf.len().next_multiple_of(32) + ts.len() * 256, 0);
            std::fs::write(path, buf).unwrap();
        }
        for embedded in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let trunk = dir.path().join("model.gguf");
            write(&trunk, embedded, true);
            let side = dir.path().join("head.gguf");
            if !embedded {
                write(&side, true, false);
            }
            let s = Shards::open(dir.path()).unwrap();
            assert_eq!(s.paths, vec![trunk.clone()]);
            assert_eq!(s.embedded_head(), embedded.then_some(trunk.as_path()));
            assert!(s.get(HEAD_MARKER).is_none());
            assert_eq!(
                s.tensors.iter().map(|t| t.bytes).collect::<Vec<_>>(),
                [176, 192, 66]
            );
            let head = HeadFile::open(s.embedded_head().unwrap_or(&side)).unwrap();
            assert_eq!(head.expert_bytes(), 0);
        }
    }

    #[test]
    fn unsloth_rows_must_be_individually_aligned() {
        for id in [6, 7, 16] {
            let w = W::from_ggml(id).unwrap();
            let mut t = gguf::TensorInfo {
                name: "test".into(),
                ty: gguf::GgmlType(id),
                offset: 0,
                shape: vec![2560, 640],
            };
            validate_layout(&t, w.block()).unwrap();
            t.shape = vec![w.block().0 as u64 / 2, 2];
            assert!(validate_layout(&t, w.block()).is_err());
            t.shape = vec![2560, u64::MAX];
            assert!(validate_layout(&t, w.block()).is_err());
        }
    }
}
