//! Read-only, little-endian safetensors. Checkpoint files must stay immutable while mapped.
use memmap2::Mmap;
use serde::{
    de::{Error, MapAccess, Visitor},
    Deserialize, Deserializer,
};
use std::{
    collections::{BTreeSet, HashMap},
    fmt,
    fs::File,
    io::Read,
    path::Path,
};
pub mod affine;
type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, Copy, Deserialize, serde::Serialize, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    U32,
    I32,
    I64,
    U64,
    F64,
    I16,
    U16,
    BOOL,
    #[serde(rename = "F8_E4M3")]
    F8E4M3,
    #[serde(rename = "F8_E5M2")]
    F8E5M2,
    #[serde(rename = "F8_E8M0", alias = "UE8M0")]
    F8E8M0,
    #[serde(alias = "FP4")]
    F4,
    U8,
    I8,
}
impl Dtype {
    /// Storage unit in bytes. F4 stores two elements per unit.
    pub fn size(self) -> usize {
        match self {
            Self::F4
            | Self::F8E8M0
            | Self::U8
            | Self::I8
            | Self::BOOL
            | Self::F8E4M3
            | Self::F8E5M2 => 1,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::I64 | Self::U64 | Self::F64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
        }
    }
    pub fn storage_bytes(self, elements: usize) -> Option<usize> {
        if self == Self::F4 {
            // Safetensors requires byte-aligned tensor boundaries.
            elements.is_multiple_of(2).then_some(elements / 2)
        } else {
            elements.checked_mul(self.size())
        }
    }
    pub fn float(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F32)
    }
}
#[derive(Deserialize)]
struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}
#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}
impl Tensor<'_> {
    pub fn value(self, i: usize) -> f32 {
        let p = i * self.dtype.size();
        match self.dtype {
            Dtype::F32 => f32::from_le_bytes(self.data[p..p + 4].try_into().unwrap()),
            Dtype::F16 => half::f16::from_le_bytes([self.data[p], self.data[p + 1]]).to_f32(),
            Dtype::BF16 => half::bf16::from_le_bytes([self.data[p], self.data[p + 1]]).to_f32(),
            _ => panic!("expected float tensor"),
        }
    }
}
pub struct Checkpoint {
    files: Vec<Mmap>,
    entries: HashMap<String, (usize, Entry)>,
}
const LIMIT: usize = 16 << 20;
pub fn json(path: &Path, limit: usize) -> Result<serde_json::Value> {
    let b = read(path, limit)?;
    serde_json::from_slice(&b).map_err(|e| e.to_string())
}
fn read(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    File::open(path)
        .and_then(|f| f.take(limit as u64 + 1).read_to_end(&mut b))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() > limit {
        return Err("oversize JSON".into());
    }
    Ok(b)
}
// Reject duplicate tensor names before a JSON object can overwrite them.
struct Header(HashMap<String, Entry>);
impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = Header;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("tensor table")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Header, A::Error> {
                let mut m = HashMap::new();
                while let Some(k) = a.next_key::<String>()? {
                    if k == "__metadata__" {
                        a.next_value::<HashMap<String, String>>()?;
                    } else if m.insert(k, a.next_value()?).is_some() {
                        return Err(A::Error::custom("duplicate tensor"));
                    }
                }
                Ok(Header(m))
            }
        }
        d.deserialize_map(Fields)
    }
}
fn parse(b: &[u8], remaining: &mut usize) -> Result<Header> {
    let n = usize::try_from(u64::from_le_bytes(
        b.get(..8).ok_or("short file")?.try_into().unwrap(),
    ))
    .map_err(|_| "header overflow")?;
    *remaining = remaining.checked_sub(n).ok_or("oversize header")?;
    let start = n.checked_add(8).ok_or("header overflow")?;
    validate_header(
        b.get(8..start).ok_or("short header")?,
        b.len().checked_sub(start).ok_or("short header")?,
    )
}

/// Inspect a single file without mapping or reading tensor payloads.
/// The caller can share a header budget across multiple shards.
pub fn inspect_header(path: &Path, remaining: &mut usize) -> Result<Vec<TensorMetadata>> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let length = file.metadata().map_err(|e| e.to_string())?.len();
    inspect_reader(&mut file, length, remaining)
}

/// Inspect a bounded stream using the original object length for offset validation.
pub fn inspect_reader(
    mut file: impl Read,
    length: u64,
    remaining: &mut usize,
) -> Result<Vec<TensorMetadata>> {
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix).map_err(|e| e.to_string())?;
    let n = usize::try_from(u64::from_le_bytes(prefix)).map_err(|_| "header overflow")?;
    if n > LIMIT {
        return Err("oversize header".into());
    }
    *remaining = remaining.checked_sub(n).ok_or("oversize headers")?;
    let len = usize::try_from(length).map_err(|_| "file too large")?;
    let payload = len
        .checked_sub(8)
        .and_then(|v| v.checked_sub(n))
        .ok_or("short header")?;
    let mut header = vec![0; n];
    file.read_exact(&mut header).map_err(|e| e.to_string())?;
    validate_header(&header, payload)?
        .0
        .into_iter()
        .map(|(name, entry)| {
            let [lo, hi] = entry.data_offsets;
            Ok(TensorMetadata {
                name,
                dtype: entry.dtype,
                shape: entry.shape,
                bytes: hi.checked_sub(lo).ok_or("invalid tensor range")?,
            })
        })
        .collect()
}

pub struct TensorMetadata {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: usize,
}

fn validate_header(json: &[u8], payload: usize) -> Result<Header> {
    let h: Header = serde_json::from_slice(json).map_err(|e| e.to_string())?;
    let mut ranges = Vec::new();
    for t in h.0.values() {
        let [lo, hi] = t.data_offsets;
        // Older MLX writers omit JSON padding. Our readers operate on bytes
        // (including packed U32 weights), never on aligned typed references.

        if t.shape.len() > 16
            || t.shape
                .iter()
                .try_fold(1usize, |s, &d| s.checked_mul(d))
                .and_then(|n| t.dtype.storage_bytes(n))
                .and_then(|s| s.checked_add(lo))
                != Some(hi)
            || hi > payload
        {
            return Err("invalid tensor range".into());
        }
        ranges.push((lo, hi));
    }
    ranges.sort_unstable();
    let mut pos = 0;
    for (lo, hi) in ranges {
        if pos != lo {
            return Err("overlap or gap".into());
        }
        pos = hi;
    }
    if pos != payload {
        return Err("trailing bytes".into());
    }
    Ok(h)
}
impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let mut shards = BTreeSet::new();
        let index = if index.try_exists().map_err(|e| e.to_string())? {
            let obj = json(&index, LIMIT)?;
            let map = obj["weight_map"].as_object().ok_or("missing weight_map")?;
            for v in map.values() {
                let s = v.as_str().ok_or("invalid shard")?;
                if !s.ends_with(".safetensors") || s.contains(['/', '\\']) {
                    return Err("invalid shard name/count".into());
                }
                shards.insert(s.to_owned());
                if shards.len() > 1024 {
                    return Err("too many shards".into());
                }
            }
            Some(obj)
        } else {
            shards.insert("model.safetensors".to_owned());
            None
        };
        let mut files = Vec::new();
        let mut entries = HashMap::new();
        let mut remaining = LIMIT;
        for name in shards {
            let file = File::open(dir.join(&name)).map_err(|e| format!("{name}: {e}"))?;
            // SAFETY: read-only mapping of a checkpoint assumed immutable for its lifetime,
            // like GGUF weights. No typed pointers or references outlive the mapping.
            let bytes = unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?;
            let before = remaining;
            let h = parse(&bytes, &mut remaining)?;
            for (k, mut t) in h.0 {
                if index.as_ref().is_some_and(|i| {
                    i["weight_map"].get(&k).and_then(|v| v.as_str()) != Some(&name)
                }) {
                    return Err(format!("wrong shard for {k}"));
                }
                for off in &mut t.data_offsets {
                    *off += 8 + before - remaining;
                }
                if entries.insert(k, (files.len(), t)).is_some() {
                    return Err("duplicate tensor".into());
                }
            }
            files.push(bytes);
        }
        if entries.is_empty()
            || index.is_some_and(|i| i["weight_map"].as_object().unwrap().len() != entries.len())
        {
            return Err("missing indexed tensors".into());
        }
        Ok(Self { files, entries })
    }
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }
    pub fn get(&self, name: &str) -> Option<Tensor<'_>> {
        let (i, t) = self.entries.get(name)?;
        let [a, b] = t.data_offsets;
        Some(Tensor {
            shape: &t.shape,
            dtype: t.dtype,
            data: &self.files[*i][a..b],
        })
    }
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|x| x.len() as u64).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inspection_types_have_exact_widths() {
        for (name, size) in [
            ("F8_E4M3", 1),
            ("F8_E5M2", 1),
            ("F8_E8M0", 1),
            ("U8", 1),
            ("BOOL", 1),
            ("I16", 2),
            ("U16", 2),
            ("I64", 8),
            ("U64", 8),
            ("F64", 8),
        ] {
            let h = serde_json::json!({"w":{"dtype":name,"shape":[2],"data_offsets":[0,2*size]}})
                .to_string();
            let bytes = [
                (h.len() as u64).to_le_bytes().as_slice(),
                h.as_bytes(),
                &vec![0; 2 * size],
            ]
            .concat();
            let mut budget = LIMIT;
            let dtype = parse(&bytes, &mut budget).unwrap().0["w"].dtype;
            assert_eq!(dtype.size(), size);
            assert!(!dtype.float());
            assert_eq!(serde_json::to_value(dtype).unwrap(), name);
        }
    }
    #[test]
    fn packed_widths() {
        for name in ["F4", "FP4", "U8"] {
            let valid = |n, bytes| {
                let h =
                    serde_json::json!({"w":{"dtype":name,"shape":[n],"data_offsets":[0,bytes]}});
                validate_header(h.to_string().as_bytes(), bytes).is_ok()
            };
            assert!(valid(if name == "U8" { 16 } else { 32 }, 16));
            assert!(!valid(31, 16));
            assert!(!valid(32, 15));
        }
        let h = serde_json::json!({"w":{"dtype":"F4","shape":[usize::MAX,2],"data_offsets":[0,0]}});
        assert!(validate_header(h.to_string().as_bytes(), 0).is_err());
    }
    #[test]
    fn unpadded_mlx_header() {
        let mut h = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#.to_vec();
        while h.len() % 4 != 2 {
            h.push(b' ');
        }
        let bytes = [h.len().to_le_bytes().as_slice(), &h, &1f32.to_le_bytes()].concat();
        let mut budget = LIMIT;
        assert!(parse(&bytes, &mut budget).is_ok());
    }
    #[test]
    fn corrupt_headers() {
        for bytes in [&[][..], &u64::MAX.to_le_bytes(), &64u64.to_le_bytes()] {
            let mut limit = LIMIT;
            assert!(parse(bytes, &mut limit).is_err());
        }
        for (shape, offsets) in [
            ("18446744073709551615", "0,4"),
            ("1", "1,5"),
            ("2", "0,8"),
            ("1", "4,0"),
            ("1", "18446744073709551615,3"),
        ] {
            let mut h = format!(
                r#"{{"w":{{"dtype":"F32","shape":[{shape}],"data_offsets":[{offsets}]}}}}"#
            )
            .into_bytes();
            h.resize(h.len().next_multiple_of(8), b' ');
            let b = [h.len().to_le_bytes().as_slice(), &h, &[0; 4]].concat();
            let mut limit = LIMIT;
            assert!(parse(&b, &mut limit).is_err());
        }
    }
    #[test]
    fn dense_and_dtype_ranges() {
        for dtype in [
            Dtype::F32,
            Dtype::F16,
            Dtype::BF16,
            Dtype::U32,
            Dtype::I32,
            Dtype::I64,
            Dtype::U8,
            Dtype::I8,
        ] {
            let len = 4 * dtype.size();
            let mut h = format!(
                r#"{{"w":{{"dtype":"{dtype:?}","shape":[2,2],"data_offsets":[0,{len}]}}}}"#
            )
            .into_bytes();
            h.resize(h.len().next_multiple_of(8), b' ');
            let mut bytes = [h.len().to_le_bytes().as_slice(), &h].concat();
            let data = match dtype {
                Dtype::F32 => 1f32.to_le_bytes().repeat(4),
                Dtype::F16 => half::f16::ONE.to_le_bytes().repeat(4),
                Dtype::BF16 => half::bf16::ONE.to_le_bytes().repeat(4),
                _ => vec![0; len],
            };
            bytes.extend_from_slice(&data);
            let mut limit = LIMIT;
            let table = parse(&bytes, &mut limit).unwrap();
            let t = Tensor {
                shape: &table.0["w"].shape,
                dtype,
                data: &data,
            };
            let w = affine::Matrix::new(t, None, 2, 2, 0, 0);
            if dtype.float() {
                assert_eq!(w.unwrap().mul(&[1., 2., 3., 4.]), [3., 3., 7., 7.]);
            } else {
                assert!(w.is_err());
            }
        }
    }
    #[test]
    fn affine_parity() {
        for bits in [4, 8] {
            for group in [32, 64, 128] {
                for dtype in [Dtype::F16, Dtype::BF16] {
                    let data: Vec<_> = (0..3 * 256 * bits / 8)
                        .map(|i| (i * 73 + 17) as u8)
                        .collect();
                    let w = Tensor {
                        data: &data,
                        shape: &[3, 256 * bits / 32],
                        dtype: Dtype::U32,
                    };
                    let params = |x: f32| -> Vec<u8> {
                        (0..3 * 256 / group)
                            .flat_map(|i| {
                                let v = x * (i + 1) as f32;
                                if dtype == Dtype::F16 {
                                    half::f16::from_f32(v).to_le_bytes()
                                } else {
                                    half::bf16::from_f32(v).to_le_bytes()
                                }
                            })
                            .collect()
                    };
                    let (s, b) = (params(0.0013), params(-0.013));
                    let scales = Tensor {
                        data: &s,
                        shape: &[3, 256 / group],
                        dtype,
                    };
                    let a = affine::Matrix::new(
                        w,
                        Some((scales, Tensor { data: &b, ..scales })),
                        3,
                        256,
                        bits,
                        group,
                    )
                    .unwrap();
                    for m in [1, 3, 4, 8, 15, 16] {
                        let x: Vec<_> = (0..m * 256).map(|i| (i as f32 * 0.37).cos()).collect();
                        let expected = affine::mlx_affine_matmul_ref(&a, &x);
                        assert_eq!(a.mul(&x), expected);
                        assert_eq!(a.portable(&x), expected);
                        assert_eq!(
                            a.mul_rows(&x, 1..3),
                            expected
                                .as_chunks::<3>()
                                .0
                                .iter()
                                .flat_map(|r| r[1..].iter().copied())
                                .collect::<Vec<_>>()
                        );
                        let small: Vec<_> = x.iter().map(|v| v / 64.).collect();
                        for (v, w) in a
                            .mul_grouped(&small)
                            .iter()
                            .zip(affine::mlx_affine_matmul_ref(&a, &small))
                        {
                            assert!((v - w).abs() < 1e-5);
                        }
                    }
                }
            }
        }
    }
}
