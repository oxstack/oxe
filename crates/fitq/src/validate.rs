// SPDX-License-Identifier: MIT
use crate::{
    check,
    code::CodeId,
    descriptor::{MatrixPlan, TileOrder},
    invalid, Result,
};
use memmap2::Mmap;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt::Write, fs::File, path::Path};

pub(crate) const MAX_HEADER: usize = 64 << 20;
pub(crate) fn map(path: &Path) -> Result<Mmap> {
    let mut options = File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(not(unix))]
    check(!path.symlink_metadata()?.is_symlink())?;
    let f = options.open(path)?;
    check(f.metadata()?.is_file())?;
    // SAFETY: read-only mappings; callers must keep checkpoint files immutable.
    unsafe { Mmap::map(&f) }
}
pub(crate) fn obj(v: &Value) -> Result<&Map<String, Value>> {
    v.as_object().ok_or_else(invalid)
}
pub(crate) fn string(v: &Value) -> Result<&str> {
    v.as_str().filter(|s| !s.is_empty()).ok_or_else(invalid)
}
pub(crate) fn num(v: &Value) -> Result<usize> {
    v.as_u64()
        .and_then(|v| v.try_into().ok())
        .ok_or_else(invalid)
}
pub(crate) fn shape(v: &Value) -> Result<Vec<usize>> {
    let a = v.as_array().ok_or_else(invalid)?;
    check(a.len() <= 64)?;
    a.iter()
        .map(|x| {
            let n = num(x)?;
            check(n > 0)?;
            Ok(n)
        })
        .collect()
}
pub(crate) fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(invalid)
}
pub(crate) fn bytes(dtype: &str, dims: &[usize]) -> Result<usize> {
    let item = match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "I32" | "U32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => return Err(invalid()),
    };
    dims.iter().try_fold(item, |n, &d| mul(n, d))
}
pub(crate) fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
pub(crate) fn hash(v: &Value) -> Result<&str> {
    let s = string(v)?;
    check(
        s.len() == 64
            && s.bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
    )?;
    Ok(s)
}
pub(crate) fn filename(s: &str) -> Result<()> {
    check(
        !s.is_empty()
            && !matches!(s, "." | "..")
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c)),
    )
}
// A syntactically valid JSON object contains exactly one colon outside strings
// per member. Comparing with the parsed tree also detects escaped duplicates.
pub(crate) fn parse(data: &[u8]) -> Result<Value> {
    check(data.len() <= MAX_HEADER)?;
    let v: Value = serde_json::from_slice(data)?;
    fn count(v: &Value) -> usize {
        match v {
            Value::Object(m) => m.len() + m.values().map(count).sum::<usize>(),
            Value::Array(a) => a.iter().map(count).sum(),
            _ => 0,
        }
    }
    let (mut quoted, mut escape, mut keys) = (false, false, 0);
    for &b in data {
        if escape {
            escape = false;
        } else if b == b'\\' {
            escape = true;
        } else if b == b'"' {
            quoted = !quoted;
        } else if !quoted && b == b':' {
            keys += 1;
        }
    }
    check(count(&v) == keys)?;
    Ok(v)
}
/// Python-compatible compact, sorted ASCII JSON for the weight identity.
pub(crate) fn canon(v: &Value) -> String {
    fn emit(v: &Value, s: &mut String) {
        match v {
            Value::Object(m) => {
                s.push('{');
                for (i, (k, x)) in m.iter().collect::<BTreeMap<_, _>>().into_iter().enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    emit(&Value::String(k.clone()), s);
                    s.push(':');
                    emit(x, s);
                }
                s.push('}');
            }
            Value::Array(a) => {
                s.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    emit(x, s);
                }
                s.push(']');
            }
            Value::String(_) => {
                for u in v.to_string().encode_utf16() {
                    if u < 127 {
                        s.push(u as u8 as char);
                    } else {
                        write!(s, "\\u{u:04x}").unwrap();
                    }
                }
            }
            Value::Number(n) if n.is_f64() => {
                let x = n.as_f64().unwrap();
                if x != 0. && !(1e-4..1e16).contains(&x.abs()) {
                    let z = format!("{x:e}");
                    let (m, e) = z.split_once('e').unwrap();
                    write!(s, "{m}e{:+03}", e.parse::<i32>().unwrap()).unwrap();
                } else {
                    write!(s, "{x:?}").unwrap();
                }
            }
            _ => s.push_str(&v.to_string()),
        }
    }
    let mut out = String::new();
    emit(v, &mut out);
    out
}
pub(crate) fn identity(root: &Value, v2: bool) -> Result<String> {
    let mut records = root["tensors"].clone();
    if v2 {
        for r in records.as_object_mut().ok_or_else(invalid)?.values_mut() {
            let m = r.as_object_mut().ok_or_else(invalid)?;
            m.remove("parts");
            m.remove("shard");
            if let Some(u) = m.get_mut("unit") {
                *u = json!(format!("{:08x}", unit(u)?.to_bits()));
            }
        }
    }
    Ok(sha(canon(
        &json!({"tensor_sha256":root["meta"]["tensor_sha256"],"tensors":records}),
    )
    .as_bytes()))
}
pub(crate) fn header(data: &[u8], v2: bool) -> Result<Value> {
    let root = parse(data)?;
    let meta = &root["meta"];
    let records = obj(&root["tensors"])?;
    check(obj(&root)?.len() == if v2 { 5 } else { 4 })?;
    check(
        root["format"] == "FITQ"
            && root["version"] == if v2 { 2 } else { 1 }
            && !records.is_empty()
            && (!v2 || root["tile_order"] == "input_major"),
    )?;
    check(obj(&meta["names"])?.len() == 4)?;
    for k in ["head", "layers", "experts", "embedding"] {
        string(&meta["names"][k])?;
    }
    let hashes = obj(&meta["tensor_sha256"])?;
    check(hashes.len() == records.len())?;
    for k in records.keys() {
        check(!k.is_empty())?;
        hash(&meta["tensor_sha256"][k])?;
    }
    let sig = hash(&meta["signature"])?;
    let text = std::str::from_utf8(data).map_err(|_| invalid())?;
    check(canon(&root) == text)?;
    let mut matches = text.match_indices("\"signature\":\"");
    let start = matches.next().ok_or_else(invalid)?.0 + 13;
    check(matches.next().is_none() && text.get(start..start + 64) == Some(sig))?;
    let mut h = Sha256::new();
    h.update(&data[..start]);
    h.update([b'0'; 64]);
    h.update(&data[start + 64..]);
    check(
        format!("{:x}", h.finalize()) == sig
            && identity(&root, v2)? == hash(&meta["weights_sha256"])?,
    )?;
    Ok(root)
}
fn unit(v: &Value) -> Result<f32> {
    let x = v.as_f64().ok_or_else(invalid)?;
    let f = x as f32;
    check(f.is_normal() && f > 0. && f64::from(f) == x)?;
    Ok(f)
}
#[derive(Debug)]
pub(crate) struct Layout {
    pub plan: Option<MatrixPlan>,
    pub parts: BTreeMap<String, (String, Vec<usize>)>,
}
fn rotation(v: &Value, n: usize) -> Result<usize> {
    let b = num(v)?;
    check(b.is_power_of_two() && n.is_multiple_of(b))?;
    Ok(b)
}
pub(crate) fn layout(root: &Value, r: &Value, v2: bool) -> Result<Layout> {
    let kind = string(&r["kind"])?;
    let dims = shape(&r["shape"])?;
    string(&r["role"])?;
    check(r["layer"].is_i64())?;
    let mut parts = BTreeMap::new();
    let mut add = |key: &str, dt: &str, d: Vec<usize>| {
        parts.insert(key.to_owned(), (dt.to_owned(), d));
    };
    let mut plan = None;
    let mut keys = vec!["kind", "layer", "role", "shape", "parts"];
    if v2 {
        keys.push("shard");
    }
    match kind {
        "exact" => {
            keys.push("dtype");
            add("data", string(&r["dtype"])?, dims);
        }
        "signs" => {
            keys.extend(["n", "block"]);
            let n = num(&r["n"])?;
            check(dims == [n])?;
            rotation(&r["block"], n)?;
            add("bits", "U32", vec![n.div_ceil(32)]);
        }
        "packed" | "plain8" | "packedrow" | "int8row" => {
            let &[n, k] = dims.as_slice() else {
                return Err(invalid());
            };
            let row = kind.ends_with("row");
            let packed = kind.starts_with("packed");
            check(!row || !v2)?;
            let code = if packed {
                keys.extend(["code", "effort", "unit"]);
                string(&r["effort"])?;
                let id: CodeId = string(&r["code"])?.parse()?;
                check(
                    id != CodeId::Plain8
                        && (id == CodeId::T1p5 || id.name().starts_with('t') != v2),
                )?;
                id
            } else {
                CodeId::Plain8
            };
            let c = code.spec();
            let u = if packed {
                if !v2 {
                    keys.extend(["centre", "L", "kS", "V"]);
                    check(
                        r["centre"].is_f64()
                            && r["centre"].as_f64() == Some(c.centre.into())
                            && num(&r["L"])? == c.l
                            && num(&r["kS"])? == c.b + 4 * c.fine
                            && r["V"] == 4
                            && r["unit"].is_f64(),
                    )?;
                } else {
                    keys.push("tile_order");
                    check(r["tile_order"] == "input_major")?;
                }
                if v2 && r.get("unit").is_none() {
                    c.unit
                } else {
                    unit(&r["unit"])?
                }
            } else {
                1.
            };
            if row {
                add("scale", "F16", vec![n]);
                if packed {
                    check(k.is_multiple_of(32))?;
                    let words = mul(k / 4, c.b + 4 * c.fine)?.div_ceil(32);
                    add("streams", "U32", vec![n, words]);
                }
            } else {
                keys.extend(["rot_in", "rot_out", "sign_in"]);
                let ri = rotation(&r["rot_in"], k)?;
                let ro = rotation(&r["rot_out"], n)?;
                let sign = r.get("sign_in").ok_or_else(invalid)?;
                if ri == 1 {
                    check(sign.is_null())?;
                } else {
                    let sr = &root["tensors"][string(sign)?];
                    check(
                        sr["kind"] == "signs" && num(&sr["n"])? == k && num(&sr["block"])? == ri,
                    )?;
                }
                if ro > 1 {
                    add("out_signs", "U32", vec![n.div_ceil(32)]);
                }
                let p = MatrixPlan {
                    code,
                    n,
                    k,
                    unit: u,
                    order: if v2 {
                        TileOrder::InputMajor
                    } else {
                        TileOrder::OutputMajor
                    },
                };
                p.bytes()?;
                plan = Some(p);
                add("s_row", if v2 { "F32" } else { "F16" }, vec![n]);
                if packed {
                    add(
                        "streams",
                        "U32",
                        if v2 {
                            vec![k / 16, n / 16, c.tile_bytes / 4]
                        } else {
                            vec![n / 16, k / 16, c.tile_bytes / 4]
                        },
                    );
                }
            }
            if !packed {
                add("u8", "U8", vec![n, k]);
            }
        }
        _ => return Err(invalid()),
    }
    check(
        obj(r)?.keys().all(|k| keys.contains(&k.as_str()))
            && obj(&r["parts"])?.len() == parts.len(),
    )?;
    for (name, (dt, d)) in &parts {
        bytes(dt, d)?;
        check(r["parts"].get(name).is_some())?;
    }
    Ok(Layout { plan, parts })
}
pub(crate) fn payload(r: &Value, key: &str, data: &[u8], v2: bool) -> Result<()> {
    match key {
        "s_row" | "scale" if v2 => check(data.as_chunks::<4>().0.iter().all(|x| {
            let f = f32::from_le_bytes(*x);
            f.is_normal() && f.is_sign_positive()
        })),
        "s_row" | "scale" => check(data.as_chunks::<2>().0.iter().all(|x| {
            let h = u16::from_le_bytes(*x);
            (0x0400..0x7c00).contains(&h)
        })),
        "bits" | "out_signs" => {
            let n = num(&r["shape"][0])?;
            let last = u32::from_le_bytes(data.last_chunk().ok_or_else(invalid)?.to_owned());
            check(n % 32 == 0 || last >> (n % 32) == 0)
        }
        "data" if r["dtype"] == "BOOL" => check(data.iter().all(|&x| x <= 1)),
        "streams" if r["kind"] == "packedrow" => {
            let k = num(&r["shape"][1])?;
            let id: CodeId = string(&r["code"])?.parse()?;
            let c = id.spec();
            let tail = k % 256 / 4 * c.b;
            let pad = tail.div_ceil(32) * 32 - tail;
            if pad > 0 {
                let end = mul(k / 256, c.tile_bytes)?
                    .checked_add(tail.div_ceil(32) * 4)
                    .ok_or_else(invalid)?;
                let stride = data.len() / num(&r["shape"][0])?;
                for row in data.chunks_exact(stride) {
                    let word = u32::from_le_bytes(row[end - 4..end].try_into().unwrap());
                    check(word & ((1 << pad) - 1) == 0)?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[test]
fn strict_metadata_and_scales() {
    assert!(filename("").is_err());
    assert!(unit(&json!(f64::from(f32::from_bits(1)))).is_err());
    assert_eq!(canon(&json!("\u{7f}")), r#""\u007f""#);
    for raw in [0x3ffu16, 0xbc00, 0x7c00] {
        assert!(payload(&Value::Null, "s_row", &raw.to_le_bytes(), false).is_err());
    }
    assert!(payload(&Value::Null, "scale", &0x400u16.to_le_bytes(), false).is_ok());
}

#[cfg(unix)]
#[test]
fn reject_link_and_fifo() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("file");
    let link = dir.path().join("link");
    std::fs::write(&file, b"{}").unwrap();
    std::os::unix::fs::symlink(file, &link).unwrap();
    assert!(map(&link).is_err());
    let fifo = dir.path().join("pipe");
    assert!(std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap()
        .success());
    assert!(map(&fifo).is_err());
}

#[cfg(target_arch = "aarch64")]
#[test]
fn inverse_without_signs_is_identity() {
    unsafe extern "C" {
        fn fitq_inverse(x: *mut f32, signs: *const u8);
    }
    let mut block = [1f32; 132];
    // SAFETY: writable block with four guard elements and identity signs.
    unsafe { fitq_inverse(block.as_mut_ptr(), std::ptr::null()) };
    assert_eq!(block, [1.; 132]);
}
