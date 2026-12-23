//! Stock EAGLE-3 overlay. Keep blk.40 routed experts and the ninth DSA
//! KV layer live. The overlay payload is additive (+209.47 MiB).
use rayon::prelude::*;
use serde::{
    de::{Error, MapAccess, Visitor},
    Deserialize, Deserializer,
};
use std::{borrow::Cow, collections::BTreeMap, fs::File, io::Read, ops::Range, path::Path};
pub const PAYLOAD: usize = 219_649_536;
pub const DIM: usize = 3072;
const TAPS: [usize; 3] = [0, 19, 39];
const MAX_HEADER: usize = 65536;
const META: [(&str, &str); 9] = [
    ("base_model", "NemoChonk-Nano-95B-A7B-Preview"),
    ("n_taps", "3"),
    ("use_3tap", "True"),
    ("method", "eagle3_v7_3tap_hass_onpolicy"),
    ("version", "v7"),
    ("opt_step", "2426"),
    ("val_E_L_K3", "2.4468"),
    ("val_E_L_K4", "2.6837"),
    ("val_E_L_K5", "2.8648"),
];
type Result<T> = std::result::Result<T, &'static str>;

fn schema(mut add: impl FnMut(&str, &str, &[usize])) {
    for (base, r, c) in [
        ("mtp_layers.0.attention.wk", 256, DIM),
        ("mtp_layers.0.attention.wv", 256, DIM),
        ("mtp_layers.0.attention.wo", DIM, 4096),
        ("mtp_layers.0.attention.wq", 4096, DIM),
        ("mtp_layers.0.shared_experts.w1", 4096, DIM),
        ("mtp_layers.0.shared_experts.w2", DIM, 4096),
        ("mtp_linear", DIM, 6144),
    ] {
        add(&format!("{base}.qscale_weight"), "F32", &[r, c / 32]);
        add(&format!("{base}.weight"), "BF16", &[r, c]);
    }
    add("mtp_fc_3tap.weight", "BF16", &[DIM, 3 * DIM]);
    for (name, shape) in [
        ("attention_norm", &[DIM][..]),
        ("ffn_norm", &[DIM]),
        ("gate", &[512, DIM]),
        ("routed_expert_down_proj", &[768, DIM]),
        ("routed_expert_up_proj", &[DIM, 768]),
        ("routed_expert_norm", &[768]),
        ("shortcut_moe_pre_norm", &[DIM]),
    ] {
        add(&format!("mtp_layers.0.{name}.weight"), "BF16", shape);
    }
    for name in ["mtp_norm", "mtp_norm_e", "mtp_norm_h"] {
        add(&format!("{name}.weight"), "BF16", &[DIM]);
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tensor<'a> {
    dtype: &'a str,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}
#[derive(Default)]
struct Header<'a>(BTreeMap<&'a str, Tensor<'a>>);
// Reject duplicate metadata keys too, even if the last value matches.
struct Metadata;
impl<'de> Deserialize<'de> for Metadata {
    fn deserialize<D: Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        de.deserialize_map(Metadata)
    }
}
impl<'de> Visitor<'de> for Metadata {
    type Value = Self;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("stock metadata")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self, A::Error> {
        let mut remaining = BTreeMap::from(META);
        while let Some((k, v)) = map.next_entry::<&str, &str>()? {
            if remaining.remove(k) != Some(v) {
                return Err(A::Error::custom("metadata mismatch"));
            }
        }
        if !remaining.is_empty() {
            return Err(A::Error::custom("missing metadata"));
        }
        Ok(self)
    }
}
struct Parse;
impl<'a> Visitor<'a> for Parse {
    type Value = Header<'a>;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("stock overlay")
    }
    fn visit_map<A: MapAccess<'a>>(self, mut map: A) -> std::result::Result<Self::Value, A::Error> {
        let mut header = Header::default();
        let mut metadata = false;
        while let Some(name) = map.next_key::<&str>()? {
            if name == "__metadata__" {
                if metadata {
                    return Err(A::Error::custom("metadata mismatch"));
                }
                map.next_value::<Metadata>()?;
                metadata = true;
            } else if header.0.insert(name, map.next_value()?).is_some() {
                return Err(A::Error::custom("duplicate tensor"));
            }
        }
        if !metadata || header.0.len() != 25 {
            return Err(A::Error::custom("incomplete overlay"));
        }
        Ok(header)
    }
}

pub struct Eagle3Graft<'a> {
    taps: [usize; 3],
    bytes: Cow<'a, [u8]>,
    tensors: BTreeMap<String, Range<usize>>,
    projection: Range<usize>,
    width: usize,
}

impl Eagle3Graft<'static> {
    pub fn open(path: &Path) -> crate::Result<Self> {
        let mut file = File::open(path).map_err(|e| format!("open EAGLE-3 overlay: {e}"))?;
        let metadata = file.metadata().map_err(|e| e.to_string())?;
        if !metadata.is_file() {
            return Err("EAGLE-3 overlay must be a regular file".into());
        }
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)
            .map_err(|e| format!("read EAGLE-3 overlay prefix: {e}"))?;
        let header = u64::from_le_bytes(prefix);
        if !(1..=MAX_HEADER as u64).contains(&header)
            || metadata.len() != 8 + header + PAYLOAD as u64
        {
            return Err("invalid EAGLE-3 overlay length".into());
        }
        let mut bytes = vec![0; 8 + header as usize + PAYLOAD];
        bytes[..8].copy_from_slice(&prefix);
        file.read_exact(&mut bytes[8..])
            .map_err(|e| format!("read EAGLE-3 overlay: {e}"))?;
        let graft = Eagle3Graft::from_bytes(Cow::Owned(bytes), TAPS)?;
        if graft.bytes[graft.projection.clone()]
            .as_chunks::<2>()
            .0
            .par_iter()
            .any(|&w| !half::bf16::from_le_bytes(w).is_finite())
        {
            return Err("nonfinite EAGLE-3 projection weight".into());
        }
        Ok(graft)
    }

    pub(crate) fn fingerprint(&self) -> blake3::Hash {
        blake3::hash(&self.bytes)
    }

    #[cfg(test)]
    pub(crate) fn synthetic(width: usize) -> Self {
        let mut bytes = vec![0; 6 * width * width];
        for row in 0..width {
            for tap in 0..3 {
                let i = 2 * (row * 3 * width + tap * width + row);
                let w = half::bf16::from_f32((tap + 1) as f32 * 0.25);
                bytes[i..i + 2].copy_from_slice(&w.to_le_bytes());
            }
        }
        Self {
            taps: TAPS,
            projection: 0..bytes.len(),
            tensors: BTreeMap::new(),
            bytes: Cow::Owned(bytes),
            width,
        }
    }
}

impl<'a> Eagle3Graft<'a> {
    pub const PAYLOAD: usize = PAYLOAD;
    pub const RETAINED_EXPERT_BLOCK: usize = 40;
    pub const RETAINED_DSA_LAYERS: usize = 9;
    pub fn load(file: &'a [u8], taps: [usize; 3]) -> Result<Self> {
        Self::from_bytes(Cow::Borrowed(file), taps)
    }

    fn from_bytes(file: Cow<'a, [u8]>, taps: [usize; 3]) -> Result<Self> {
        if !(taps[0] < taps[1] && taps[1] < taps[2] && taps[2] < 40) {
            return Err("invalid trunk taps");
        }
        let n = u64::from_le_bytes(file.get(..8).ok_or("short prefix")?.try_into().unwrap());
        if !(1..=MAX_HEADER as u64).contains(&n)
            || file.len() != 8 + n as usize + PAYLOAD
            || file[8] != b'{'
        {
            return Err("invalid overlay length or prefix");
        }
        let offset = 8 + n as usize;
        let mut de = serde_json::Deserializer::from_slice(&file[8..offset]);
        let header = (&mut de)
            .deserialize_map(Parse)
            .map_err(|_| "invalid header")?;
        de.end().map_err(|_| "trailing header bytes")?;
        let mut valid = true;
        schema(|name, dtype, shape| {
            valid &= header.0.get(name).is_some_and(|t| {
                let [a, b] = t.data_offsets;
                t.dtype == dtype
                    && t.shape == shape
                    && b.checked_sub(a)
                        == Some(
                            shape.iter().product::<usize>() * if dtype == "F32" { 4 } else { 2 },
                        )
            });
        });
        let mut ranges: Vec<_> = header.0.values().map(|t| t.data_offsets).collect();
        ranges.sort_unstable();
        let mut end = 0;
        for [a, b] in ranges {
            if a != end || b > PAYLOAD {
                return Err("gap or overlap");
            }
            end = b;
        }
        if !valid || end != PAYLOAD {
            return Err("wrong tensor layout");
        }
        let [a, b] = header.0["mtp_fc_3tap.weight"].data_offsets;
        let tensors = header
            .0
            .into_iter()
            .map(|(name, t)| {
                let [start, end] = t.data_offsets;
                (name.to_owned(), offset + start..offset + end)
            })
            .collect();
        Ok(Self {
            taps,
            bytes: file,
            tensors,
            projection: offset + a..offset + b,
            width: DIM,
        })
    }
    pub fn taps(&self) -> [usize; 3] {
        self.taps
    }
    pub fn tensor(&self, name: &str) -> Option<&[u8]> {
        Some(&self.bytes[self.tensors.get(name)?.clone()])
    }
    /// Hidden states in taps() order. No concatenation buffer.
    pub fn project(&self, h: [&[f32]; 3], out: &mut [f32]) -> Result<()> {
        if out.len() != self.width || h.iter().any(|v| v.len() != self.width) {
            return Err("wrong hidden size");
        }
        out.par_iter_mut()
            .zip(self.bytes[self.projection.clone()].par_chunks_exact(6 * self.width))
            .for_each(|(y, row)| *y = dot(row, h));
        if out.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite EAGLE-3 projection output");
        }
        Ok(())
    }
}
fn dot(row: &[u8], h: [&[f32]; 3]) -> f32 {
    // Independent lanes let the compiler vectorize the BF16 expansion and
    // FP64 multiply/accumulate. Accumulating in FP64 also protects against
    // cancellation across the three taps.
    let mut sums = [0.; 4];
    let mut rest = 0.;
    let mut row = row;
    for x in h {
        let (weights, next) = row.split_at(2 * x.len());
        row = next;
        let (blocks, tail) = x.as_chunks::<4>();
        let (weights, trailing) = weights.as_chunks::<8>();
        for (w, x) in weights.iter().zip(blocks) {
            for i in 0..4 {
                let bits = u16::from_le_bytes([w[2 * i], w[2 * i + 1]]);
                sums[i] += f64::from(f32::from_bits(u32::from(bits) << 16)) * f64::from(x[i]);
            }
        }
        for (&w, &x) in trailing.as_chunks::<2>().0.iter().zip(tail) {
            rest += half::bf16::from_le_bytes(w).to_f64() * f64::from(x);
        }
    }
    (sums.into_iter().sum::<f64>() + rest) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn stock_layout() {
        let mut header = json!({"__metadata__":BTreeMap::from(META)});
        let mut end = 0;
        schema(|name, dtype, shape| {
            let start = end;
            end += shape.iter().product::<usize>() * if dtype == "F32" { 4 } else { 2 };
            header[name] = json!({"dtype":dtype,"shape":shape,"data_offsets":[start,end]});
        });
        assert_eq!(end, PAYLOAD);
        let mut file = vec![0; PAYLOAD + 65544];
        fn build<'a>(file: &'a mut [u8], header: &serde_json::Value) -> &'a [u8] {
            let j = header.to_string();
            file[..8].copy_from_slice(&(j.len() as u64).to_le_bytes());
            file[8..8 + j.len()].copy_from_slice(j.as_bytes());
            &file[..8 + j.len() + PAYLOAD]
        }
        // Give each output row a distinct coordinate in each tap.
        let start = 8
            + header.to_string().len()
            + header["mtp_fc_3tap.weight"]["data_offsets"][0]
                .as_u64()
                .unwrap() as usize;
        let mut input = vec![0.; 3 * DIM];
        let mut expected = vec![0f64; DIM];
        for (r, y) in expected.iter_mut().enumerate() {
            for t in 0..3 {
                let col = t * DIM + r;
                let pos = start + 2 * (3 * DIM * r + col);
                let w = half::bf16::from_f32((t + 1) as f32 / 7.);
                file[pos..pos + 2].copy_from_slice(&w.to_le_bytes());
                input[col] = (col % 113) as f32 / 113.;
                *y += w.to_f64() * input[col] as f64;
            }
        }
        let f = build(&mut file, &header);
        let g = Eagle3Graft::load(f, [0, 19, 39]).unwrap();
        let mut out = vec![0.; DIM];
        g.project(
            [&input[..DIM], &input[DIM..2 * DIM], &input[2 * DIM..]],
            &mut out,
        )
        .unwrap();
        let worst = out
            .iter()
            .zip(expected)
            .map(|(&x, y)| (x as f64 - y).abs())
            .fold(0., f64::max);
        eprintln!("full projection max_abs={worst}");
        assert!(worst < 1e-6);
        assert_eq!(g.tensor("mtp_linear.weight").unwrap().len(), DIM * 6144 * 2);
        for taps in [[1, 1, 3], [2, 1, 3], [1, 2, 40]] {
            assert!(Eagle3Graft::load(f, taps).is_err())
        }
        assert!(Eagle3Graft::load(&f[1..], [0, 1, 2]).is_err());
        for (field, value) in [
            ("dtype", json!("F16")),
            ("shape", json!([9216, 3072])),
            ("data_offsets", json!([0, 56623104])),
        ] {
            let mut bad = header.clone();
            bad["mtp_fc_3tap.weight"][field] = value;
            assert!(Eagle3Graft::load(build(&mut file, &bad), [0, 1, 2]).is_err());
        }
    }
    #[test]
    fn projection_fp64() {
        let x: Vec<_> = (0..3 * DIM)
            .map(|i| ((i * 37 % 71) as f32 - 35.) / 128.)
            .collect();
        let mut w = Vec::new();
        let mut reference = 0.;
        for (i, &v) in x.iter().enumerate() {
            let b = half::bf16::from_f32((i % 19) as f32 / 19.);
            w.extend(b.to_le_bytes());
            reference += b.to_f64() * v as f64;
        }
        let err = (dot(&w, [&x[..DIM], &x[DIM..2 * DIM], &x[2 * DIM..]]) as f64 - reference).abs();
        eprintln!("projection abs error {err}");
        assert!(err < 1e-4);
    }

    #[test]
    fn projection_rejects_overflow() {
        let graft = Eagle3Graft::synthetic(1);
        assert!(graft.project([&[f32::MAX]; 3], &mut [0.]).is_err());
    }
}
