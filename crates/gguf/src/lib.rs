//! Narrow GGUF v2/v3 reader: mmap the file, parse header, metadata and tensor-info table.
//!
//! A port of the built-in parser in `tools/model_inspect.py` (lab repository)
//! (`parse_builtin`), including its handling of long arrays (> 4096 items are counted,
//! not stored) and the data-section alignment rule. Tensor payloads are never read here.

pub mod oxe2;
pub mod qwen4;
use memmap2::Mmap;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Arrays longer than this are kept as a length only (same bound as model_inspect.py).
pub const LONG_ARRAY: u64 = 4096;
/// GGML_MAX_DIMS
pub const MAX_DIMS: u32 = 4;

#[derive(Debug)]
pub struct Error(pub String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}

/// ggml type ids (ggml.h at the pinned commit) with block size and block bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GgmlType(pub u32);

impl GgmlType {
    pub const F32: GgmlType = GgmlType(0);
    pub const F16: GgmlType = GgmlType(1);
    pub const Q8_0: GgmlType = GgmlType(8);
    pub const Q2_K: GgmlType = GgmlType(10);
    pub const IQ2_XXS: GgmlType = GgmlType(16);
    pub const IQ2_XS: GgmlType = GgmlType(17);
    pub const IQ3_XXS: GgmlType = GgmlType(18);
    pub const IQ1_S: GgmlType = GgmlType(19);
    pub const IQ3_S: GgmlType = GgmlType(21);
    pub const IQ2_S: GgmlType = GgmlType(22);
    pub const Q3_K: GgmlType = GgmlType(11);
    pub const Q4_K: GgmlType = GgmlType(12);
    pub const Q5_K: GgmlType = GgmlType(13);
    pub const Q6_K: GgmlType = GgmlType(14);
    pub const BF16: GgmlType = GgmlType(30);

    /// (name, block elements, block bytes); same table as model_inspect.py GGML_TYPES.
    pub fn info(self) -> Option<(&'static str, u64, u64)> {
        Some(match self.0 {
            0 => ("F32", 1, 4),
            1 => ("F16", 1, 2),
            2 => ("Q4_0", 32, 18),
            3 => ("Q4_1", 32, 20),
            6 => ("Q5_0", 32, 22),
            7 => ("Q5_1", 32, 24),
            8 => ("Q8_0", 32, 34),
            9 => ("Q8_1", 32, 36),
            10 => ("Q2_K", 256, 84),
            11 => ("Q3_K", 256, 110),
            12 => ("Q4_K", 256, 144),
            13 => ("Q5_K", 256, 176),
            14 => ("Q6_K", 256, 210),
            15 => ("Q8_K", 256, 292),
            16 => ("IQ2_XXS", 256, 66),
            17 => ("IQ2_XS", 256, 74),
            18 => ("IQ3_XXS", 256, 98),
            19 => ("IQ1_S", 256, 50),
            20 => ("IQ4_NL", 32, 18),
            21 => ("IQ3_S", 256, 110),
            22 => ("IQ2_S", 256, 82),
            23 => ("IQ4_XS", 256, 136),
            24 => ("I8", 1, 1),
            25 => ("I16", 1, 2),
            26 => ("I32", 1, 4),
            27 => ("I64", 1, 8),
            28 => ("F64", 1, 8),
            29 => ("IQ1_M", 256, 56),
            30 => ("BF16", 1, 2),
            34 => ("TQ1_0", 256, 54),
            35 => ("TQ2_0", 256, 66),
            39 => ("MXFP4", 32, 17),
            40 => ("NVFP4", 64, 36),
            41 => ("Q1_0", 128, 18),
            42 => ("Q2_0", 64, 18),
            43 => ("F8_E4M3", 1, 1),
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        self.info().map(|i| i.0).unwrap_or("UNKNOWN")
    }
    pub fn from_name(name: &str) -> Option<GgmlType> {
        (0..64)
            .map(GgmlType)
            .find(|t| t.info().map(|i| i.0) == Some(name))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
    /// An array longer than [`LONG_ARRAY`]: only its item type and length are kept.
    LongArray {
        item_type: u32,
        len: u64,
    },
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::U64(v) => v,
            Value::I8(v) if v >= 0 => v as u64,
            Value::I16(v) if v >= 0 => v as u64,
            Value::I32(v) if v >= 0 => v as u64,
            Value::I64(v) if v >= 0 => v as u64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        Some(match *self {
            Value::F32(v) => v as f64,
            Value::F64(v) => v,
            _ => return self.as_u64().map(|v| v as f64),
        })
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: shape[0] is the contiguous (row) dimension.
    pub shape: Vec<u64>,
    pub ty: GgmlType,
    /// Offset relative to the start of the data section.
    pub offset: u64,
}

impl TensorInfo {
    /// Element count, `None` on u64 overflow (a crafted header).
    pub fn checked_elements(&self) -> Option<u64> {
        self.shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d))
    }
    /// Data size in bytes, `None` on overflow or an unknown type.
    pub fn checked_bytes(&self) -> Option<u64> {
        let (_, blk, size) = self.ty.info()?;
        (self.checked_elements()? / blk).checked_mul(size)
    }
    /// [`parse_header`] guarantees these do not overflow; a hand-built header that does gets
    /// `u64::MAX`, which fails every bounds check (REVIEW-v0.1.1 S1).
    pub fn elements(&self) -> u64 {
        self.checked_elements().unwrap_or(u64::MAX)
    }
    pub fn bytes(&self) -> u64 {
        self.checked_bytes().unwrap_or(u64::MAX)
    }
}

/// Parsed header; independent of the mmap so it can also be built from fixtures.
#[derive(Clone, Debug, Default)]
pub struct Header {
    pub version: u32,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
    pub header_bytes_read: u64,
}

impl Header {
    // Row slices share the validated source extent. Split before packing so all
    // consumers (including accelerator loaders) see ordinary projections.
    fn split_phi3(&mut self) -> Result<()> {
        let dim = |key: &str| self.get(key).and_then(Value::as_u64);
        let heads = dim("phi3.attention.head_count").unwrap_or(0);
        let hd = dim("phi3.attention.key_length")
            .or_else(|| dim("phi3.embedding_length")?.checked_div(heads));
        let q = hd.and_then(|d| d.checked_mul(heads));
        let mut tensors = Vec::new();
        for t in &self.tensors {
            let (prefix, parts) = if let Some(prefix) = t.name.strip_suffix(".attn_qkv.weight") {
                let q = q.ok_or_else(|| Error("bad Phi Q width".into()))?;
                let kv = hd
                    .and_then(|d| {
                        d.checked_mul(dim("phi3.attention.head_count_kv").unwrap_or(heads))
                    })
                    .ok_or_else(|| Error("bad Phi KV width".into()))?;
                (prefix, vec![("attn_q", q), ("attn_k", kv), ("attn_v", kv)])
            } else if let Some(prefix) = t.name.strip_suffix(".ffn_up.weight") {
                if self.tensor(&format!("{prefix}.ffn_gate.weight")).is_some() {
                    tensors.push(t.clone());
                    continue;
                }
                let ff = dim("phi3.feed_forward_length")
                    .ok_or_else(|| Error("bad Phi FFN width".into()))?;
                (prefix, vec![("ffn_gate", ff), ("ffn_up", ff)])
            } else {
                tensors.push(t.clone());
                continue;
            };
            let bad = || Error(format!("invalid fused shape for {}", t.name));
            if t.shape.len() != 2
                || parts
                    .iter()
                    .try_fold(0u64, |sum, (_, n)| sum.checked_add(*n))
                    != Some(t.shape[1])
            {
                return Err(bad());
            }
            let mut offset = t.offset;
            for (suffix, n) in parts {
                let view = TensorInfo {
                    name: format!("{prefix}.{suffix}.weight"),
                    shape: vec![t.shape[0], n],
                    ty: t.ty,
                    offset,
                };
                offset = offset
                    .checked_add(view.checked_bytes().ok_or_else(bad)?)
                    .ok_or_else(bad)?;
                tensors.push(view);
            }
            if offset.checked_sub(t.offset) != t.checked_bytes() {
                return Err(bad());
            }
        }
        self.tensors = tensors;
        Ok(())
    }
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture").and_then(|v| v.as_str())
    }
    /// A tied output head as its own entry: for an architecture of [`TIED_HEAD_ARCHES`] without
    /// `output.weight`, append `output.weight` with the shape, type and data range of
    /// `token_embd.weight` (llama.cpp loads the embedding as the head then). A loader that keys
    /// tensors by name then repacks the head like any other matrix, while the embedding keeps
    /// its own row layout. Returns whether the alias was added, or an error when the embedding is
    /// not a two-dimensional `[embedding_length, vocabulary]` matrix.
    pub fn tie_output_head(&mut self) -> Result<bool> {
        let Some(arch) = self.architecture().filter(|a| TIED_HEAD_ARCHES.contains(a)) else {
            return Ok(false);
        };
        if self.tensor(OUTPUT_HEAD).is_some() {
            return Ok(false);
        }
        let Some(embd) = self.tensor("token_embd.weight") else {
            return Ok(false);
        };
        let embedding_length = self
            .get(&format!("{arch}.embedding_length"))
            .and_then(Value::as_u64)
            .ok_or_else(|| Error(format!("missing {arch}.embedding_length")))?;
        if embd.shape.len() != 2 || embd.shape[0] != embedding_length {
            return err(format!(
                "token_embd.weight: tied embedding shape {:?}, expected [{embedding_length}, vocabulary]",
                embd.shape
            ));
        }
        let head = TensorInfo {
            name: OUTPUT_HEAD.to_string(),
            ..embd.clone()
        };
        self.tensors.push(head);
        Ok(true)
    }
}

/// Name of the output head tensor.
pub const OUTPUT_HEAD: &str = "output.weight";
/// Architectures whose files may omit `output.weight` and reuse `token_embd.weight` as the head
/// (the dense Qwen3.5 small models, MiniCPM5 MoE, Nanbeige). See [`Header::tie_output_head`].
pub const TIED_HEAD_ARCHES: [&str; 11] = [
    "llama",
    "mixtral",
    "qwen2",
    "qwen3",
    "qwen3moe",
    "gemma2",
    "gemma3",
    "phi3",
    "qwen35",
    "minicpm5_moe",
    "nanbeige",
];

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos.checked_add(n).is_none_or(|e| e > self.buf.len()) {
            return err("truncated GGUF header");
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

fn scalar_size(vtype: u32) -> Option<usize> {
    Some(match vtype {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

fn value(c: &mut Cursor, vtype: u32, depth: u8) -> Result<Value> {
    if depth > 32 {
        return err("GGUF metadata array nesting exceeds 32");
    }
    fn b<'a>(c: &mut Cursor<'a>, n: usize) -> Result<&'a [u8]> {
        c.take(n)
    }
    Ok(match vtype {
        0 => Value::U8(b(c, 1)?[0]),
        1 => Value::I8(b(c, 1)?[0] as i8),
        2 => Value::U16(u16::from_le_bytes(b(c, 2)?.try_into().unwrap())),
        3 => Value::I16(i16::from_le_bytes(b(c, 2)?.try_into().unwrap())),
        4 => Value::U32(c.u32()?),
        5 => Value::I32(c.u32()? as i32),
        6 => Value::F32(f32::from_le_bytes(b(c, 4)?.try_into().unwrap())),
        7 => Value::Bool(b(c, 1)?[0] != 0),
        8 => Value::Str(c.string()?),
        9 => {
            if depth >= 16 {
                return err("metadata array nesting exceeds 16");
            }
            let item = c.u32()?;
            let n = c.u64()?;
            if n > LONG_ARRAY {
                if let Some(sz) = scalar_size(item) {
                    let len = usize::try_from(n)
                        .ok()
                        .and_then(|n| n.checked_mul(sz))
                        .ok_or_else(|| Error("metadata array too long".into()))?;
                    c.take(len)?;
                } else {
                    for _ in 0..n {
                        value(c, item, depth + 1)?;
                    }
                }
                Value::LongArray {
                    item_type: item,
                    len: n,
                }
            } else {
                Value::Array(
                    (0..n)
                        .map(|_| value(c, item, depth + 1))
                        .collect::<Result<_>>()?,
                )
            }
        }
        10 => Value::U64(c.u64()?),
        11 => Value::I64(c.u64()? as i64),
        12 => Value::F64(f64::from_le_bytes(b(c, 8)?.try_into().unwrap())),
        t => return err(format!("unknown metadata value type {t}")),
    })
}

/// Parse a GGUF header from the start of a file image.
pub fn parse_header(buf: &[u8]) -> Result<Header> {
    let mut c = Cursor { buf, pos: 0 };
    if c.take(4)? != b"GGUF" {
        return err("not a GGUF file");
    }
    let version = c.u32()?;
    if version != 2 && version != 3 {
        return err(format!("unsupported GGUF version {version}"));
    }
    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;
    // counts come from the file: never reserve more than the bytes left could hold (a key/value
    // takes >= 12 bytes, a tensor entry >= 24), so a crafted count cannot abort the allocation
    let left = (buf.len() - c.pos) as u64;
    if n_kv > left / 12 || n_tensors > left / 24 {
        return err(format!(
            "GGUF header claims {n_kv} keys / {n_tensors} tensors, more than its {left} bytes hold"
        ));
    }
    let mut metadata = Vec::with_capacity(n_kv as usize);
    for _ in 0..n_kv {
        let key = c.string()?;
        let vt = c.u32()?;
        metadata.push((key, value(&mut c, vt, 0)?));
    }
    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = c.string()?;
        let nd = c.u32()?;
        if nd > MAX_DIMS {
            return err(format!(
                "{name}: {nd} dimensions (ggml has at most {MAX_DIMS})"
            ));
        }
        let shape = (0..nd).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
        // ggml keeps ne as int64
        if shape.iter().any(|&d| d > i64::MAX as u64) {
            return err(format!("{name}: dimension above 2^63"));
        }
        let ty = GgmlType(c.u32()?);
        let offset = c.u64()?;
        let (tname, blk, _) = match ty.info() {
            Some(i) => i,
            None => return err(format!("{name}: unknown ggml type id {}", ty.0)),
        };
        let t = TensorInfo {
            name,
            shape,
            ty,
            offset,
        };
        let Some(n) = t.checked_elements().filter(|&n| n <= i64::MAX as u64) else {
            return err(format!(
                "{}: element count overflows (shape {:?})",
                t.name, t.shape
            ));
        };
        if n % blk != 0 {
            return err(format!(
                "{}: {n} elements not a multiple of {tname} block {blk}",
                t.name
            ));
        }
        if t.checked_bytes().is_none() {
            return err(format!("{}: byte size overflows", t.name));
        }
        tensors.push(t);
    }
    let mut h = Header {
        version,
        metadata,
        tensors,
        data_offset: 0,
        header_bytes_read: c.pos as u64,
    };
    let align = h
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(32);
    if align == 0 || !align.is_power_of_two() {
        return err(format!("general.alignment {align} is not a power of two"));
    }
    h.data_offset = (c.pos as u64).div_ceil(align) * align;
    if h.architecture() == Some("phi3") {
        h.split_phi3()?;
    }
    h.tie_output_head()?;
    Ok(h)
}

/// Every tensor's data range lies inside a file of `file_bytes` bytes, with checked arithmetic
/// (REVIEW-v0.1.1 S1: plain u64 adds wrapped for an offset near 2^64 and passed the check).
/// After this, `data_offset + offset + bytes` fits in u64 and in the mapping for every tensor.
pub fn check_bounds(h: &Header, file_bytes: u64) -> Result<()> {
    for t in &h.tensors {
        let end = t
            .checked_bytes()
            .and_then(|b| h.data_offset.checked_add(t.offset)?.checked_add(b));
        match end {
            Some(e) if e <= file_bytes => {}
            _ => return err(format!("{}: data beyond end of file", t.name)),
        }
    }
    Ok(())
}

/// An mmapped GGUF file plus its parsed header.
pub struct Gguf {
    pub path: PathBuf,
    pub header: Header,
    pub file_bytes: u64,
    mmap: Mmap,
    file: File,
}

impl Gguf {
    /// The read-only file whose header and tensor extents were validated.
    pub fn file(&self) -> &File {
        &self.file
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Gguf> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        // SAFETY: read-only private mapping of a model file we do not modify; concurrent
        // truncation by another process would be a user error (same as llama.cpp).
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| Error(format!("mmap {}: {e}", path.display())))?;
        let header = parse_header(&mmap)?;
        let file_bytes = mmap.len() as u64;
        check_bounds(&header, file_bytes)?;
        Ok(Gguf {
            path,
            header,
            file_bytes,
            mmap,
            file,
        })
    }

    /// Another read-only mapping of the same open file, not a reopen by path.
    /// Used by bounded row-streaming reference helpers after a loader drops its view.
    pub fn remap(&self) -> Result<Gguf> {
        let file = self.file.try_clone().map_err(|e| Error(e.to_string()))?;
        // SAFETY: same immutable file and bounds contract as the original mapping.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| Error(e.to_string()))?;
        if mmap.len() as u64 != self.file_bytes {
            return err("source size changed before remap");
        }
        Ok(Gguf {
            path: self.path.clone(),
            header: self.header.clone(),
            file_bytes: self.file_bytes,
            mmap,
            file,
        })
    }

    /// The raw bytes of a tensor (touches only the pages actually read by the caller).
    pub fn tensor_data(&self, t: &TensorInfo) -> &[u8] {
        let start = (self.header.data_offset + t.offset) as usize;
        &self.mmap[start..start + t.bytes() as usize]
    }

    /// Unmap (MADV_DONTNEED) the pages of `len` bytes at `off` inside a tensor's data from this
    /// process (the page cache keeps them until [`Gguf::drop_cache`]); page-aligned inward.
    pub fn release_range(&self, t: &TensorInfo, off: usize, len: usize) {
        #[cfg(target_os = "macos")]
        let page = 16384;
        #[cfg(not(target_os = "macos"))]
        let page = rustix::param::page_size();
        let Some(start) = self
            .header
            .data_offset
            .checked_add(t.offset)
            .and_then(|n| usize::try_from(n).ok())
            .and_then(|n| n.checked_add(off))
        else {
            return;
        };
        let Some(end) = start.checked_add(len).filter(|&n| n <= self.mmap.len()) else {
            return;
        };
        let a = self.mmap.as_ptr() as usize + start.div_ceil(page) * page;
        let b = self.mmap.as_ptr() as usize + end / page * page;
        if b > a {
            // SAFETY: advisory on pages of our own read-only mapping; nothing keeps references
            // into them across this call (the caller has finished reading the range).
            unsafe {
                madvise(a as *mut u8, b - a, 4 /* MADV_DONTNEED */)
            };
        }
    }

    /// Advise the kernel that a tensor's file pages can be dropped from the page cache.
    #[cfg(target_os = "macos")]
    pub fn drop_cache(&self, t: &TensorInfo) {
        self.release_range(t, 0, t.bytes() as usize)
    }
    #[cfg(target_os = "linux")]
    pub fn drop_cache(&self, t: &TensorInfo) {
        if let Some(start) = self.header.data_offset.checked_add(t.offset) {
            advise_copied_range(&self.file, start, t.bytes());
        }
    }
}

extern "C" {
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
}

#[cfg(target_os = "linux")]
fn whole_pages(off: u64, len: u64, page: u64) -> Option<std::ops::Range<u64>> {
    let end = off.checked_add(len).filter(|&n| n <= i64::MAX as u64)? / page * page;
    let start = off.div_ceil(page) * page;
    (start < end).then_some(start..end)
}

/// Best effort for completed, read-only copies only. Keep boundary pages
/// shared with adjacent tensors and never pass a zero (through EOF) length.
#[cfg(target_os = "linux")]
pub fn advise_copied_range(file: &File, off: u64, len: u64) {
    use rustix::fs::{fadvise, Advice};
    let Some(mut range) = whole_pages(off, len, rustix::param::page_size() as u64) else {
        return;
    };
    while range.start < range.end {
        let n = (range.end - range.start).min(64 << 20);
        let _ = fadvise(
            file,
            range.start,
            std::num::NonZeroU64::new(n),
            Advice::DontNeed,
        );
        range.start += n;
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn copied_pages_keep_neighbours() {
    for p in [4096, 16384, 65536] {
        assert_eq!(whole_pages(1, 3 * p, p), Some(p..3 * p));
        assert_eq!(whole_pages(p, p, p), Some(p..2 * p));
        assert_eq!(whole_pages(1, p, p), None);
        assert_eq!(whole_pages(p, 0, p), None);
        assert_eq!(whole_pages(u64::MAX, p, p), None);
    }
}

#[cfg(test)]
mod tests;

/// NextN blocks are separate from the autoregressive backbone. Some exporters
/// count them in block_count, others append them after the advertised depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NextN {
    pub first: usize,
    pub count: usize,
}

impl Header {
    /// Architecture-independent discovery (including deepseek2/3 and glm4moe).
    /// This does not imply the target backend implements the attention variant.
    pub fn nextn(&self) -> std::result::Result<Option<NextN>, String> {
        let Some(arch) = self.architecture() else {
            return Ok(None);
        };
        let read = |key: &str| {
            self.get(&format!("{arch}.{key}"))
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| format!("invalid {arch}.{key}"))
                })
                .transpose()
        };
        let Some(blocks) = read("block_count")? else {
            return Ok(None);
        };
        let mut declared = None;
        for key in [
            "nextn_predict_layers",
            "num_nextn_predict_layers",
            "mtp_num_hidden_layers",
        ] {
            if let Some(n) = read(key)? {
                if declared.replace(n).is_some_and(|old| old != n) {
                    return Err("conflicting NextN counts".into());
                }
            }
        }
        let first = self
            .tensors
            .iter()
            .filter_map(|t| {
                let (i, name) = t
                    .name
                    .strip_prefix("blk.")
                    .or_else(|| t.name.strip_prefix("model.layers."))?
                    .split_once('.')?;
                matches!(name, "nextn.eh_proj.weight" | "eh_proj.weight")
                    .then(|| i.parse::<usize>().ok())
                    .flatten()
            })
            .min();
        if first.is_none() && declared.unwrap_or(0) == 0 {
            return Ok(None);
        }
        let count = declared.unwrap_or_else(|| blocks.saturating_sub(first.unwrap()).max(1));
        let first = first
            .or_else(|| blocks.checked_sub(count))
            .ok_or("invalid NextN count")?;
        if count == 0
            || count > 1024
            || first == 0
            || first > 1024
            || (first != blocks && first + count != blocks)
        {
            return Err("NextN blocks disagree with block_count".into());
        }
        Ok(Some(NextN { first, count }))
    }
}

#[test]
fn nextn_architecture_metadata() {
    for arch in ["deepseek2", "deepseek3", "glm4moe", "qwen35", "qwen35moe"] {
        let mut h = Header::default();
        h.metadata
            .push(("general.architecture".into(), Value::Str(arch.into())));
        h.metadata
            .push((format!("{arch}.block_count"), Value::U32(62)));
        h.metadata
            .push((format!("{arch}.nextn_predict_layers"), Value::U32(1)));
        assert_eq!(
            h.nextn().unwrap(),
            Some(NextN {
                first: 61,
                count: 1
            })
        );
        h.metadata[2].1 = Value::U32(63);
        assert!(h.nextn().is_err());
    }
}
