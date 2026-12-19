//! The text backbone of Qwen4-35B-A3B. Shards and tensor views are resolved
//! from headers. The n-gram table is accessed by row and stays file-backed.
use super::{GgmlType, Gguf, Header, TensorInfo, Value};
use std::collections::HashMap;
use std::path::Path;

/// Default bounded RAM hot-page Clock cache budget when NVMe QSA paging is enabled (`256 MiB`).
pub const DEFAULT_CACHE_BYTES: usize = 256 << 20;
/// Default auto-activation context threshold (`64K` tokens: normal `<= 64K` contexts stay in RAM).
pub const AUTO_ACTIVATE_MIN_CTX: usize = 65_536;
/// Activation policy parsed from `OXE_QWEN4_NVME_KV`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvmeKvMode {
    Off,
    On,
    Auto,
}

/// Parse `OXE_QWEN4_NVME_KV` (`0`/`off` = Off, `1`/`on`/`true` = On, `auto` = Auto above 64K).
pub fn parse_nvme_kv_mode(val: Option<&str>) -> NvmeKvMode {
    match val {
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => NvmeKvMode::On,
            "auto" => NvmeKvMode::Auto,
            _ => NvmeKvMode::Off,
        },
        None if cfg!(target_os = "linux") => NvmeKvMode::Auto,
        None => NvmeKvMode::Off,
    }
}

impl NvmeKvMode {
    pub fn active(self, context: usize) -> bool {
        self == Self::On || (self == Self::Auto && context > AUTO_ACTIVATE_MIN_CTX)
    }
}

pub fn nvme_cache_bytes(value: Option<&str>) -> usize {
    value
        .and_then(|s| s.trim().parse::<usize>().ok())
        .and_then(|mb| mb.max(1).checked_mul(1 << 20))
        .unwrap_or(DEFAULT_CACHE_BYTES)
}

pub fn is_35b(h: &Header) -> bool {
    h.architecture() == Some("qwen4exp")
        && h.get("qwen4exp.embedding_length").and_then(Value::as_u64) == Some(2048)
}

pub struct Weights {
    pub files: Vec<Gguf>,
    pub tensors: Vec<(usize, TensorInfo)>,
    pub mtp_tensors: Vec<(usize, TensorInfo)>,
    pub resident_bytes: u64,
    pub multipliers: [u64; 3],
    pub offsets: [u32; 16],
    pub vocab: [u32; 16],
    pub eos: i32,
}

fn array<T: TryFrom<u64>, const N: usize>(h: &Header, key: &str) -> Result<[T; N], String> {
    let Some(Value::Array(values)) = h.get(key) else {
        return Err(format!("missing {key}"));
    };
    values
        .iter()
        .map(|v| v.as_u64().and_then(|n| T::try_from(n).ok()))
        .collect::<Option<Vec<_>>>()
        .and_then(|v| v.try_into().ok())
        .ok_or_else(|| format!("invalid {key}"))
}

type TensorIndex = HashMap<String, (usize, TensorInfo)>;

fn take_tensor(
    table: &mut TensorIndex,
    name: &str,
    dims: &[u64],
) -> Result<(usize, TensorInfo), String> {
    let (shard, t) = table
        .remove(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    // Small elementwise weights are used by F32 graph ops. Matrix and
    // embedding rows may use the listed ggml CPU dot/gather formats.
    let supported = if name.ends_with("_norm.weight")
        || name.ends_with(".enorm.weight")
        || name.ends_with(".hnorm.weight")
        || name.contains(".ple_norm_")
        || name.ends_with(".ssm_dt.bias")
        || name.ends_with(".ssm_a")
        || name.ends_with(".ssm_conv1d.weight")
    {
        t.ty.0 == 0
    } else if name.ends_with(".ple_conv1d.weight") {
        matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
    } else {
        (t.ty.0 == 42 && name.ends_with("_exps.weight"))
            || matches!(t.ty.0,0..=3|6..=8|10..=14|16..=23|29|30)
    };
    if t.shape != dims || !supported || !dims[0].is_multiple_of(t.ty.info().unwrap().1) {
        return Err(format!("unsupported {name}: {:?} {}", t.shape, t.ty.name()));
    }
    Ok((shard, t))
}

// Combined projections concatenate complete quantized rows, with neither
// padding nor header between projections. Both views keep the GGUF mapping.
fn split_projection(t: TensorInfo, first: String, second: String, rows: u64) -> [TensorInfo; 2] {
    let mut left = t.clone();
    left.name = first;
    left.shape[1] = rows;
    let mut right = t;
    right.name = second;
    right.shape[1] -= rows;
    right.offset += left.bytes();
    [left, right]
}

pub fn has_mtp_head(h: &Header) -> Result<bool, String> {
    let mtp = h
        .get("qwen4exp.nextn_predict_layers")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if !matches!(mtp, 0 | 1)
        || h.get("qwen4exp.block_count").and_then(Value::as_u64) != Some(40 + mtp)
    {
        return Err("expected 40 Qwen4 backbone layers".into());
    }
    Ok(mtp == 1)
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self, String> {
        let first = Gguf::open(path).map_err(|e| e.0)?;
        let h = &first.header;
        if !is_35b(h) {
            return Err("expected Qwen4-35B-A3B GGUF".into());
        }
        for (key, expected) in [
            ("embedding_length", 2048),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("ssm.inner_size", 4096),
            ("ssm.time_step_rank", 32),
            ("ssm.group_count", 16),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("rope.dimension_count", 64),
            ("full_attention_interval", 4),
            ("embedding_length_per_layer_input", 128),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
        ] {
            if h.get(&format!("qwen4exp.{key}")).and_then(Value::as_u64) != Some(expected) {
                return Err(format!("unsupported Qwen4 {key}"));
            }
        }
        let has_mtp = has_mtp_head(h)?;
        if array::<u64, 4>(h, "qwen4exp.rope.dimension_sections")? != [11, 11, 10, 0]
            || array::<u64, 1>(h, "qwen4exp.ple.layers")? != [1]
            || h.get("qwen4exp.rope.freq_base").and_then(Value::as_f64) != Some(10_000_000.)
            || h.get("qwen4exp.attention.layer_norm_rms_epsilon")
                .and_then(Value::as_f64)
                .map(|x| x as f32)
                != Some(1e-6)
        {
            return Err("unsupported Qwen4 rotary, normalization or n-gram parameters".into());
        }
        let multipliers = array(h, "qwen4exp.ple.layer_multipliers")?;
        let offsets = array(h, "qwen4exp.ple.head_offsets")?;
        let vocab = array(h, "qwen4exp.ple.head_vocab_sizes")?;
        let eos = h
            .get("qwen4exp.ple.eos_token_id")
            .and_then(Value::as_u64)
            .and_then(|n| i32::try_from(n).ok())
            .ok_or("missing PLE eos")?;
        let count = h.get("split.count").and_then(Value::as_u64).unwrap_or(1);
        let mut files = vec![first];
        if count != 1 {
            let suffix = format!("-00001-of-{count:05}.gguf");
            let stem = path
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.strip_suffix(&suffix))
                .ok_or("select the first GGUF shard")?;
            if !(2..=99999).contains(&count)
                || files[0].header.get("split.no").and_then(Value::as_u64) != Some(0)
            {
                return Err("invalid first GGUF shard".into());
            }
            for i in 1..count {
                let f = Gguf::open(
                    path.with_file_name(format!("{stem}-{:05}-of-{count:05}.gguf", i + 1)),
                )
                .map_err(|e| e.0)?;
                if f.header.get("split.count").and_then(Value::as_u64) != Some(count)
                    || f.header.get("split.no").and_then(Value::as_u64) != Some(i)
                {
                    return Err(format!("unexpected GGUF shard {}", f.path.display()));
                }
                files.push(f);
            }
        }
        let mut table = HashMap::new();
        for (i, f) in files.iter().enumerate() {
            for t in &f.header.tensors {
                if table.insert(t.name.clone(), (i, t.clone())).is_some() {
                    return Err(format!("duplicate tensor {}", t.name));
                }
            }
        }
        let mut tensors = Vec::new();
        let mut take = |name: String, dims: &[u64], split: Option<(&str, &str, u64)>| {
            if let Some((first, second, rows)) = split {
                let prefix = name
                    .rsplitn(3, '.')
                    .nth(2)
                    .ok_or("invalid projection name")?;
                let first = format!("{prefix}.{first}.weight");
                let second = format!("{prefix}.{second}.weight");
                if table.contains_key(&name) {
                    let (shard, t) = take_tensor(&mut table, &name, dims)?;
                    let [left, right] = split_projection(t, first, second, rows);
                    tensors.extend([(shard, left), (shard, right)]);
                } else {
                    tensors.push(take_tensor(&mut table, &first, &[dims[0], rows])?);
                    tensors.push(take_tensor(
                        &mut table,
                        &second,
                        &[dims[0], dims[1] - rows],
                    )?);
                }
            } else {
                tensors.push(take_tensor(&mut table, &name, dims)?);
            }
            Ok::<_, String>(())
        };
        for (name, dims) in [
            ("token_embd.weight", &[2048, 248320][..]),
            ("output.weight", &[2048, 248320]),
            ("output_hc_norm.weight", &[8192]),
            ("output_hc_down.weight", &[8192, 256]),
            ("output_hc_up.weight", &[256, 8192]),
        ] {
            take(name.into(), dims, None)?
        }
        for i in 0..40 {
            let mut layer =
                |name: &str, dims: &[u64], split| take(format!("blk.{i}.{name}"), dims, split);
            for (kind, down, inject) in [
                ("attn", "hc_attn_down", "hc_attn_inject"),
                ("ffn", "hc_ffn_down", "hc_ffn_inject"),
            ] {
                layer(
                    &format!("hc_{kind}_down_inject.weight"),
                    &[8192, 260],
                    Some((down, inject, 256)),
                )?;
                layer(&format!("hc_{kind}_norm.weight"), &[8192], None)?;
                layer(&format!("hc_{kind}_up.weight"), &[256, 8192], None)?;
            }
            for (name, dims) in [
                ("ffn_gate_inp.weight", &[2048, 256][..]),
                ("ffn_gate_inp_shexp.weight", &[2048]),
                ("ffn_gate_exps.weight", &[2048, 512, 256]),
                ("ffn_up_exps.weight", &[2048, 512, 256]),
                ("ffn_down_exps.weight", &[512, 2048, 256]),
                ("ffn_gate_shexp.weight", &[2048, 512]),
                ("ffn_up_shexp.weight", &[2048, 512]),
                ("ffn_down_shexp.weight", &[512, 2048]),
            ] {
                layer(name, dims, None)?
            }
            if i % 4 == 3 {
                for (name, dims) in [
                    ("attn_q.weight", &[2048, 8192][..]),
                    ("attn_k.weight", &[2048, 512]),
                    ("attn_v.weight", &[2048, 512]),
                    ("attn_output.weight", &[4096, 2048]),
                    ("attn_q_norm.weight", &[256]),
                    ("attn_k_norm.weight", &[256]),
                    ("indexer.q_proj.weight", &[2048, 512]),
                    ("indexer.k_proj.weight", &[2048, 128]),
                    ("indexer.q_norm.weight", &[128]),
                    ("indexer.k_norm.weight", &[128]),
                ] {
                    layer(name, dims, None)?
                }
            } else {
                layer(
                    "attn_qkv_gate.weight",
                    &[2048, 12288],
                    Some(("attn_qkv", "attn_gate", 8192)),
                )?;
                layer(
                    "ssm_beta_alpha.weight",
                    &[2048, 64],
                    Some(("ssm_beta", "ssm_alpha", 32)),
                )?;
                for (name, dims) in [
                    ("ssm_conv1d.weight", &[4, 8192][..]),
                    ("ssm_dt.bias", &[32]),
                    ("ssm_a", &[32]),
                    ("ssm_norm.weight", &[128]),
                    ("ssm_out.weight", &[4096, 2048]),
                ] {
                    layer(name, dims, None)?
                }
            }
            if i == 1 {
                for (name, dims) in [
                    ("ple_key.weight", &[2048, 8192][..]),
                    ("ple_value.weight", &[2048, 2048]),
                    ("ple_norm_key.weight", &[8192]),
                    ("ple_norm_query.weight", &[8192]),
                    ("ple_norm_conv.weight", &[8192]),
                    ("ple_conv1d.weight", &[4, 8192]),
                ] {
                    layer(name, dims, None)?
                }
            }
        }
        let resident_bytes = tensors.iter().map(|(_, t)| t.bytes()).sum();
        let (shard, ple) = table
            .remove("per_layer_token_embd.weight")
            .ok_or("missing PLE table")?;
        if ple.shape.len() != 2
            || ple.shape[0] != 128
            || !matches!(ple.ty.0, 0 | 1 | 2 | 8 | 20 | 30)
            || vocab.iter().zip(offsets.iter()).any(|(&n, &off)| {
                n == 0
                    || u64::from(off) + u64::from(n) > ple.shape[1]
                    || u64::from(off) + u64::from(n) > i32::MAX as u64
            })
        {
            return Err("invalid PLE table".into());
        }
        tensors.push((shard, ple));
        let mut mtp_tensors = Vec::new();
        if has_mtp {
            let mut take_mtp = |name: &str,
                                dims: &[u64],
                                split: Option<(&str, &str, u64)>|
             -> Result<(), String> {
                let full = format!("blk.40.{name}");
                if let Some((first, second, rows)) = split {
                    let first = format!("blk.40.{first}.weight");
                    let second = format!("blk.40.{second}.weight");
                    if table.contains_key(&full) {
                        let (sh, t) = take_tensor(&mut table, &full, dims)?;
                        let [left, right] = split_projection(t, first, second, rows);
                        mtp_tensors.extend([(sh, left), (sh, right)]);
                    } else {
                        mtp_tensors.push(take_tensor(&mut table, &first, &[dims[0], rows])?);
                        mtp_tensors.push(take_tensor(
                            &mut table,
                            &second,
                            &[dims[0], dims[1] - rows],
                        )?);
                    }
                } else {
                    mtp_tensors.push(take_tensor(&mut table, &full, dims)?);
                }
                Ok(())
            };
            for (kind, down, inject) in [
                ("attn", "hc_attn_down", "hc_attn_inject"),
                ("ffn", "hc_ffn_down", "hc_ffn_inject"),
            ] {
                take_mtp(
                    &format!("hc_{kind}_down_inject.weight"),
                    &[8192, 260],
                    Some((down, inject, 256)),
                )?;
                take_mtp(&format!("hc_{kind}_norm.weight"), &[8192], None)?;
                take_mtp(&format!("hc_{kind}_up.weight"), &[256, 8192], None)?;
            }
            for (name, dims) in [
                ("attn_q.weight", &[2048, 8192][..]),
                ("attn_k.weight", &[2048, 512]),
                ("attn_v.weight", &[2048, 512]),
                ("attn_output.weight", &[4096, 2048]),
                ("attn_q_norm.weight", &[256]),
                ("attn_k_norm.weight", &[256]),
                ("indexer.q_proj.weight", &[2048, 512]),
                ("indexer.k_proj.weight", &[2048, 128]),
                ("indexer.q_norm.weight", &[128]),
                ("indexer.k_norm.weight", &[128]),
                ("ffn_gate_inp.weight", &[2048, 256]),
                ("ffn_gate_inp_shexp.weight", &[2048]),
                ("ffn_gate_exps.weight", &[2048, 512, 256]),
                ("ffn_up_exps.weight", &[2048, 512, 256]),
                ("ffn_down_exps.weight", &[512, 2048, 256]),
                ("ffn_gate_shexp.weight", &[2048, 512]),
                ("ffn_up_shexp.weight", &[2048, 512]),
                ("ffn_down_shexp.weight", &[512, 2048]),
                ("nextn.eh_proj.weight", &[4096, 2048]),
                ("nextn.enorm.weight", &[2048]),
                ("nextn.hnorm.weight", &[8192]),
                ("nextn.hc_head_norm.weight", &[8192]),
                ("nextn.hc_head_down.weight", &[8192, 256]),
                ("nextn.hc_head_up.weight", &[256, 8192]),
            ] {
                take_mtp(name, dims, None)?;
            }
        }
        Ok(Self {
            files,
            tensors,
            mtp_tensors,
            resident_bytes,
            multipliers,
            offsets,
            vocab,
            eos,
        })
    }

    /// Minimum resident weight bytes required at admission time.
    ///
    /// On aarch64, `Qwen4Experts` streams supported Q8_K-activation routed
    /// experts (`blk.0..39.ffn_{gate,up,down}_exps.weight`) through an
    /// auto-sized THP LFU cache with 32 packed slots per layer.
    /// All dense backbone tensors and any built-in `blk.40` MTP head tensors
    /// stay resident. On other targets or unsupported expert types, all
    /// backbone weights are counted as resident.
    pub fn admission_resident_bytes(&self) -> u64 {
        let mtp_bytes: u64 = self.mtp_tensors.iter().map(|(_, t)| t.bytes()).sum();
        if cfg!(target_arch = "aarch64") {
            if let Some((exp_bytes, min_cache)) = streamed_expert_bytes(&self.tensors) {
                let dense_bytes = self.resident_bytes.saturating_sub(exp_bytes);
                return dense_bytes
                    .saturating_add(mtp_bytes)
                    .saturating_add(min_cache);
            }
        }
        self.resident_bytes.saturating_add(mtp_bytes)
    }
}

fn is_streamed_expert_type(ty: u32) -> bool {
    matches!(ty, 10..=14 | 16 | 18 | 21..=23 | 42)
}

/// Physical bytes of a Qwen4 gate/up/down record, including sidecar page padding.
pub fn expert_slot_bytes(gate: GgmlType, down: GgmlType) -> Option<usize> {
    fn matrix(ty: GgmlType) -> Option<usize> {
        if !is_streamed_expert_type(ty.0) {
            return None;
        }
        // AArch64 transcodes IQ3_XXS, IQ3_S and IQ4_XS to block_lut4.
        let (_, block, bytes) = ty.info()?;
        let bytes = if cfg!(target_arch = "aarch64") && matches!(ty.0, 18 | 21 | 23) {
            140
        } else {
            bytes
        };
        usize::try_from(2048 * 512 / block * bytes).ok()
    }
    Some((2 * matrix(gate)? + matrix(down)?).div_ceil(4096) * 4096)
}

// Source bytes to subtract from resident weights and minimum packed arena to add.
fn streamed_expert_bytes(tensors: &[(usize, TensorInfo)]) -> Option<(u64, u64)> {
    let mut gate_ty = [None::<u32>; 40];
    let mut up_ty = [None::<u32>; 40];
    let mut down_ty = [None::<u32>; 40];
    let mut total = 0u64;
    for (_, t) in tensors {
        let Some(rest) = t.name.strip_prefix("blk.") else {
            continue;
        };
        let Some((idx_s, suffix)) = rest.split_once('.') else {
            continue;
        };
        let Ok(layer) = idx_s.parse::<usize>() else {
            continue;
        };
        if layer >= 40 {
            continue;
        }
        match suffix {
            "ffn_gate_exps.weight" => {
                gate_ty[layer] = Some(t.ty.0);
                total = total.checked_add(t.bytes())?;
            }
            "ffn_up_exps.weight" => {
                up_ty[layer] = Some(t.ty.0);
                total = total.checked_add(t.bytes())?;
            }
            "ffn_down_exps.weight" => {
                down_ty[layer] = Some(t.ty.0);
                total = total.checked_add(t.bytes())?;
            }
            _ => {}
        }
    }
    let mut slots = 0u64;
    for l in 0..40 {
        let g = gate_ty[l]?;
        let u = up_ty[l]?;
        let d = down_ty[l]?;
        if g != u {
            return None;
        }
        slots += expert_slot_bytes(GgmlType(g), GgmlType(d))? as u64;
    }
    Some((total, (32 * slots).div_ceil(2 << 20) * (2 << 20)))
}

/// Staging, snapshots, emulated KV and full verify rows plus the idle QAT worker.
pub fn draft_budget(pack: bool, mode: Option<&str>) -> u64 {
    if !pack {
        return 0;
    }
    (48 + if matches!(mode, Some("1" | "auto")) {
        192
    } else {
        0
    }) << 20
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn community_backbone_weights_keep_their_storage_types() {
        use GgmlType as T;
        for (name, shape, ty) in [
            ("blk.1.ple_conv1d.weight", [4, 8192], T::BF16),
            ("blk.1.ple_conv1d.weight", [4, 8192], T::F16),
            ("blk.1.ple_conv1d.weight", [4, 8192], T::F32),
            ("blk.1.ple_key.weight", [2048, 8192], T::Q8_0),
            ("blk.1.ple_value.weight", [2048, 2048], T::Q8_0),
            ("blk.1.hc_ffn_down_inject.weight", [8192, 260], T::BF16),
            ("blk.1.hc_ffn_up.weight", [256, 8192], T::BF16),
            ("blk.1.ssm_beta_alpha.weight", [2048, 64], T::BF16),
            ("output_hc_down.weight", [8192, 256], T::BF16),
            ("output_hc_up.weight", [256, 8192], T::BF16),
            ("output.weight", [2048, 248320], T::Q8_0),
            ("token_embd.weight", [2048, 248320], T::Q8_0),
        ] {
            let t = TensorInfo {
                name: name.into(),
                shape: shape.to_vec(),
                ty,
                offset: 4096,
            };
            let mut table = TensorIndex::from([(name.into(), (1, t))]);
            let (shard, loaded) = take_tensor(&mut table, name, &shape).unwrap();
            assert_eq!((shard, loaded.ty, loaded.offset), (1, ty, 4096));
        }
    }

    #[test]
    fn backbone_without_nextn_skips_mtp_tensor_lookup() {
        let mut h = Header {
            version: 3,
            metadata: vec![("qwen4exp.block_count".into(), Value::U32(40))],
            tensors: vec![],
            data_offset: 0,
            header_bytes_read: 0,
        };
        assert!(!has_mtp_head(&h).unwrap());
        h.metadata
            .push(("qwen4exp.nextn_predict_layers".into(), Value::U32(1)));
        assert!(has_mtp_head(&h).is_err());
        h.metadata[0].1 = Value::U32(41);
        assert!(has_mtp_head(&h).unwrap());
    }

    #[test]
    fn packed_projections_split_on_quantized_row_boundaries() {
        let t = TensorInfo {
            name: "packed".into(),
            shape: vec![2048, 260],
            ty: GgmlType::Q8_0,
            offset: 4096,
        };
        let end = t.offset + t.bytes();
        let [down, inject] = split_projection(t, "down".into(), "inject".into(), 256);
        assert_eq!(down.shape, [2048, 256]);
        assert_eq!(inject.shape, [2048, 4]);
        assert_eq!(inject.offset, 4096 + 256 * (2048 / 32) * 34);
        assert_eq!(inject.offset + inject.bytes(), end);
    }

    #[test]
    fn streamed_expert_detection_matches_mixed_types() {
        let mut tensors = Vec::new();
        for l in 0..40 {
            let g_ty = if l < 8 { GgmlType(23) } else { GgmlType(12) };
            let d_ty = GgmlType(13);
            for (suffix, shape, ty) in [
                ("ffn_gate_exps.weight", vec![2048, 512, 256], g_ty),
                ("ffn_up_exps.weight", vec![2048, 512, 256], g_ty),
                ("ffn_down_exps.weight", vec![512, 2048, 256], d_ty),
            ] {
                tensors.push((
                    0,
                    TensorInfo {
                        name: format!("blk.{l}.{suffix}"),
                        shape,
                        ty,
                        offset: 0,
                    },
                ));
            }
        }
        let (exp, cache) =
            streamed_expert_bytes(&tensors).expect("Q4_K/Q5_K/IQ4_XS experts stream");
        let iq = if cfg!(target_arch = "aarch64") {
            140u64
        } else {
            136
        };
        let packed = 32 * (8 * (2 * iq + 176) + 32 * (2 * 144 + 176)) * 4096;
        assert_eq!(cache, packed.div_ceil(2 << 20) * (2 << 20));
        assert!(exp > (16u64 << 30), "expected ~18 GiB, got {exp}");

        for gate in [10, 11, 12, 13, 14, 16, 18, 21, 22, 23, 42] {
            for down in [10, 11, 12, 13, 14, 16, 18, 21, 22, 23, 42] {
                tensors[0].1.ty = GgmlType(gate);
                tensors[1].1.ty = GgmlType(gate);
                tensors[2].1.ty = GgmlType(down);
                assert!(streamed_expert_bytes(&tensors).is_some());
            }
        }
        tensors[0].1.ty = GgmlType(23);
        // Gate/up type mismatch disables streaming detection.
        tensors[1].1.ty = GgmlType(14);
        assert!(streamed_expert_bytes(&tensors).is_none());
        tensors[1].1.ty = GgmlType(23);

        // Non-Q8_K expert type (Q8_0) disables streaming detection.
        tensors[2].1.ty = GgmlType::Q8_0;
        assert!(streamed_expert_bytes(&tensors).is_none());
    }
}
