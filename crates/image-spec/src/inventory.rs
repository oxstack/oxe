use crate::*;
use serde::{
    de::{Error, MapAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use serde_json::Value;
use std::io::Read;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

const HEADER_LIMIT: usize = 16 << 20;
#[derive(Default, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inventory {
    pub tensors: BTreeMap<String, Tensor>,
    pub config: Value,
    pub model_index: Value,
}
impl Inventory {
    pub fn insert(&mut self, name: String, tensor: Tensor) -> Result<()> {
        if name.trim().is_empty() || name.len() > 4096 || self.tensors.len() >= 100_000 {
            return Err(Diagnostic::header("invalid name or excessive tensor count"));
        }
        tensor.check(&name)?;
        match self.tensors.entry(name) {
            std::collections::btree_map::Entry::Occupied(e) => Err(Diagnostic::new(
                Problem::Duplicate,
                format!("duplicate tensor {}", e.key()),
            )),
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(tensor);
                Ok(())
            }
        }
    }
    /// Total encoded weight bytes without container overhead.
    pub fn weight_bytes(&self) -> Result<u64> {
        self.tensors.iter().try_fold(0u64, |total, (name, t)| {
            t.check(name)?;
            total.checked_add(t.bytes).ok_or_else(Diagnostic::overflow)
        })
    }
    /// Open a tensor file, shard index, metadata JSON or Diffusers directory.
    /// Directory selection rejects ambiguous weights and never scans companion trees.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let mut inv = Self::default();
        if p.is_dir() {
            let model = p.join("model_index.json");
            if model.exists() {
                inv.model_index = metadata(&model)?;
            }
            let dir = if p.join("transformer").is_dir() {
                p.join("transformer")
            } else {
                p.to_owned()
            };
            let config = dir.join("config.json");
            if config.exists() {
                inv.config = metadata(&config)?;
            }
            let mut index = None;
            let mut weights = None;
            let mut multiple = false;
            for entry in fs::read_dir(&dir).map_err(Diagnostic::header)? {
                let file = entry.map_err(Diagnostic::header)?.path();
                let name = filename(&file)?;
                if name.ends_with(".safetensors.index.json") {
                    if index.replace(file).is_some() {
                        return Err(Diagnostic::header("multiple shard indexes"));
                    }
                } else if name.ends_with(".safetensors") || name.ends_with(".gguf") {
                    multiple |= weights.replace(file).is_some();
                }
            }
            if index.is_none() && multiple {
                return Err(Diagnostic::header(
                    "ambiguous weights, specify a file or shard index",
                ));
            }
            let source = index.or(weights).ok_or_else(|| {
                Diagnostic::new(Problem::MissingComponent, "no transformer weights")
            })?;
            inv.read_weights(&source)?;
        } else {
            match filename(p)? {
                "model_index.json" => inv.model_index = metadata(p)?,
                "config.json" => inv.config = metadata(p)?,
                _ => inv.read_weights(p)?,
            }
        }
        Ok(inv)
    }
    fn read_weights(&mut self, path: &Path) -> Result<()> {
        let indexed = filename(path)?.ends_with(".safetensors.index.json");
        let dir = path
            .with_file_name(".")
            .canonicalize()
            .map_err(Diagnostic::header)?;
        self.read_from(path, |p| {
            let target = p.canonicalize()?;
            if indexed && p != path && !target.starts_with(&dir) {
                // Hub snapshots may nest components below snapshots/<revision>.
                let blob = dir
                    .ancestors()
                    .find(|a| a.ends_with("snapshots"))
                    .and_then(Path::parent)
                    .is_some_and(|repo| target.parent() == Some(repo.join("blobs").as_path()));
                if !blob {
                    return Err(std::io::Error::other("shard outside checkpoint"));
                }
            }
            if !target.is_file() {
                return Err(std::io::Error::other("expected regular checkpoint file"));
            }
            let f = fs::File::open(target)?;
            let length = f.metadata()?.len();
            Ok((f, length))
        })
    }
    /// Inspect one object or a shard set. The opener supplies a sequential
    /// reader and the full object length, even for range-backed streams.
    pub fn read_from<R: Read>(
        &mut self,
        path: &Path,
        mut open: impl FnMut(&Path) -> std::io::Result<(R, u64)>,
    ) -> Result<()> {
        let name = filename(path)?;
        let mut budget = HEADER_LIMIT;
        if name.ends_with(".gguf") {
            let header = gguf_header(open(path).map_err(Diagnostic::header)?)?;
            if let Some(arch) = header.architecture() {
                if self.config.is_null() {
                    self.config = serde_json::json!({});
                }
                if !self.config.is_object() {
                    return Err(Diagnostic::header("expected config object"));
                }
                self.config["gguf_architecture"] = Value::String(arch.into());
                if arch == "qwen3" {
                    for field in [
                        "embedding_length",
                        "block_count",
                        "attention.head_count",
                        "attention.head_count_kv",
                        "attention.key_length",
                        "feed_forward_length",
                    ] {
                        let key = format!("qwen3.{field}");
                        if let Some(value) = header.get(&key).and_then(|v| v.as_u64()) {
                            self.config[key] = Value::from(value);
                        }
                    }
                    for key in [
                        "qwen3.rope.freq_base",
                        "qwen3.attention.layer_norm_rms_epsilon",
                    ] {
                        if let Some(value) = header.get(key).and_then(|v| v.as_f64()) {
                            if !value.is_finite() {
                                return Err(Diagnostic::header(format!("non-finite {key}")));
                            }
                            self.config[key] = Value::from(value);
                        }
                    }
                    for key in ["tokenizer.ggml.model", "tokenizer.ggml.pre"] {
                        if let Some(value) = header.get(key).and_then(|v| v.as_str()) {
                            self.config[key] = Value::String(value.into());
                        }
                    }
                    if let Some(count) = match header.get("tokenizer.ggml.tokens") {
                        Some(gguf::Value::Array(items))
                            if items.iter().all(|v| v.as_str().is_some()) =>
                        {
                            Some(items.len() as u64)
                        }
                        Some(gguf::Value::LongArray { item_type: 8, len }) => Some(*len),
                        _ => None,
                    } {
                        self.config["tokenizer.ggml.token_count"] = Value::from(count);
                    }
                }
            }
            let mut ranges = Vec::new();
            for t in &header.tensors {
                let bytes = t.checked_bytes().ok_or_else(Diagnostic::overflow)?;
                ranges.push((
                    t.offset,
                    t.offset
                        .checked_add(bytes)
                        .ok_or_else(Diagnostic::overflow)?,
                ));
                self.insert(
                    t.name.clone(),
                    Tensor {
                        shape: t.shape.iter().rev().copied().collect(),
                        dtype: Dtype::Ggml(t.ty.0),
                        bytes,
                    },
                )?;
            }
            ranges.sort_unstable();
            if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
                return Err(Diagnostic::header("overlapping GGUF tensors"));
            }
        } else if name.ends_with(".safetensors.index.json") {
            let index = ShardIndex::read(open(path).map_err(Diagnostic::header)?.0)?;
            let map = &index.weight_map;
            let mut shards = BTreeSet::new();
            for v in map.values() {
                let file = v.as_str();
                if !file.ends_with(".safetensors")
                    || file.contains(['/', '\\', ':'])
                    || file.len() > 255
                {
                    return Err(Diagnostic::header("invalid shard path"));
                }
                shards.insert(file);
                if shards.len() > 1024 {
                    return Err(Diagnostic::header("too many shards"));
                }
            }
            for file in shards {
                let shard = path.with_file_name(file);

                self.shard(
                    open(&shard).map_err(Diagnostic::header)?,
                    &shard,
                    &mut budget,
                    Some(map),
                )?;
            }
            if self.tensors.len() != map.len() {
                return Err(Diagnostic::header("missing indexed tensor"));
            }
            if let Some(total) = index.metadata.get("total_size") {
                if total.as_u64() != Some(self.weight_bytes()?) {
                    return Err(Diagnostic::header("index total_size mismatch"));
                }
            }
        } else if name.ends_with(".safetensors") {
            self.shard(
                open(path).map_err(Diagnostic::header)?,
                path,
                &mut budget,
                None,
            )?;
        } else {
            return Err(Diagnostic::header("unsupported inventory format"));
        }
        if self.tensors.is_empty() {
            return Err(Diagnostic::header("empty tensor inventory"));
        }
        Ok(())
    }
    fn shard(
        &mut self,
        (reader, length): (impl Read, u64),
        path: &Path,
        budget: &mut usize,
        map: Option<&BTreeMap<String, String>>,
    ) -> Result<()> {
        let file = filename(path)?;
        for t in oxe_safetensors::inspect_reader(reader, length, budget)
            .map_err(|e| Diagnostic::header(format!("{file}: {e}")))?
        {
            if map.is_some_and(|m| m.get(&t.name).map(String::as_str) != Some(file)) {
                return Err(Diagnostic::header(format!("wrong shard for {}", t.name)));
            }
            let convert = |v| u64::try_from(v).map_err(|_| Diagnostic::overflow());
            self.insert(
                t.name,
                Tensor {
                    shape: t.shape.into_iter().map(convert).collect::<Result<_>>()?,
                    dtype: Dtype::Safe(t.dtype),
                    bytes: convert(t.bytes)?,
                },
            )?;
        }
        Ok(())
    }
}
fn filename(p: &Path) -> Result<&str> {
    p.file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| Diagnostic::header("invalid filename"))
}
fn metadata(p: &Path) -> Result<Value> {
    let value = oxe_safetensors::json(p, HEADER_LIMIT).map_err(Diagnostic::header)?;
    if !value.is_object() {
        return Err(Diagnostic::header(format!(
            "{}: expected JSON object",
            p.display()
        )));
    }
    Ok(value)
}

// Deserializing weight_map into Value directly would silently discard duplicate keys.
#[derive(Deserialize)]
struct ShardIndex {
    #[serde(default)]
    metadata: Value,
    #[serde(deserialize_with = "unique_map")]
    weight_map: BTreeMap<String, String>,
}
impl ShardIndex {
    fn read(file: impl Read) -> Result<Self> {
        let limit = u64::try_from(HEADER_LIMIT).map_err(|_| Diagnostic::overflow())?;
        let mut data = Vec::new();
        file.take(limit.checked_add(1).ok_or_else(Diagnostic::overflow)?)
            .read_to_end(&mut data)
            .map_err(Diagnostic::header)?;
        if data.len() > HEADER_LIMIT {
            return Err(Diagnostic::header("oversize shard index"));
        }
        serde_json::from_slice(&data).map_err(Diagnostic::header)
    }
}
fn unique_map<'de, D: Deserializer<'de>>(
    d: D,
) -> std::result::Result<BTreeMap<String, String>, D::Error> {
    struct Unique;
    impl<'de> Visitor<'de> for Unique {
        type Value = BTreeMap<String, String>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("tensor to shard map")
        }
        fn visit_map<A: MapAccess<'de>>(
            self,
            mut entries: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut map = BTreeMap::new();
            while let Some((key, value)) = entries.next_entry::<String, String>()? {
                if map.len() >= 100_000 {
                    return Err(A::Error::custom("too many indexed tensors"));
                }
                if map.insert(key, value).is_some() {
                    return Err(A::Error::custom("duplicate indexed tensor"));
                }
            }
            Ok(map)
        }
    }
    d.deserialize_map(Unique)
}

// Check both table counts before parse_header can reserve memory. Grow the
// prefix geometrically so small headers need only one bounded read-ahead.
// Offsets are always validated against the actual file, not the prefix.
fn gguf_header((mut file, length): (impl Read, u64)) -> Result<gguf::Header> {
    if length < 24 {
        return Err(Diagnostic::header("short GGUF header"));
    }
    let mut fixed = [0u8; 24];
    file.read_exact(&mut fixed).map_err(Diagnostic::header)?;
    let count = |bytes: &[u8]| -> Result<u64> {
        Ok(u64::from_le_bytes(
            bytes.try_into().map_err(Diagnostic::header)?,
        ))
    };
    let declared = count(&fixed[8..16])?;
    if declared > 100_000 || count(&fixed[16..])? > 16_384 {
        return Err(Diagnostic::header(
            "GGUF tensor or metadata count exceeds inventory limit",
        ));
    }
    let limit = usize::try_from(
        length.min(u64::try_from(HEADER_LIMIT).map_err(|_| Diagnostic::overflow())?),
    )
    .map_err(|_| Diagnostic::overflow())?;
    let mut prefix = fixed.to_vec();
    let mut next = 64 * 1024usize;
    loop {
        let start = prefix.len();
        prefix.resize(next.min(limit), 0);
        file.read_exact(&mut prefix[start..])
            .map_err(Diagnostic::header)?;
        match gguf::parse_header(&prefix) {
            Ok(mut header) => {
                // parse_header appends a virtual output.weight for tied Qwen3
                // embeddings. Count and check only physical tensor entries.
                if header.architecture() == Some("qwen3")
                    && header.tensors.len() as u64 == declared + 1
                    && header
                        .tensors
                        .last()
                        .is_some_and(|t| t.name == gguf::OUTPUT_HEAD)
                {
                    header.tensors.pop();
                }
                gguf::check_bounds(&header, length).map_err(Diagnostic::header)?;
                return Ok(header);
            }
            Err(e) if prefix.len() == limit => {
                return Err(Diagnostic::header(format!(
                    "invalid or oversized GGUF header: {e}"
                )))
            }
            Err(_) => next = next.checked_mul(2).ok_or_else(Diagnostic::overflow)?,
        }
    }
}

pub(crate) const COMFY: &str = "model.diffusion_model.";

impl Inventory {
    // Keep the raw index intact for shard checks and physical tensor lookups.
    pub(crate) fn comfy_view(&self) -> Result<Option<Self>> {
        if !self.tensors.keys().any(|k| k.starts_with(COMFY)) {
            return Ok(None);
        }
        let mut view = Self {
            config: self.config.clone(),
            model_index: self.model_index.clone(),
            ..Self::default()
        };
        for (key, tensor) in &self.tensors {
            let name = key.strip_prefix(COMFY).unwrap_or(key);
            if name.starts_with(COMFY) || name.starts_with('.') {
                return Err(Diagnostic::header("invalid ComfyUI tensor prefix"));
            }
            view.insert(name.into(), tensor.clone())?;
        }
        Ok(Some(view))
    }
}
