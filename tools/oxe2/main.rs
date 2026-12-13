//! Streaming offline compiler. All record extents come from checked GGUF
//! shapes, even when reading a malicious, correctly re-hashed companion.
use gguf::{check_bounds, parse_header, TensorInfo};
use oxe2::{Expert, MAX_MATRIX, PAGE};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Groups = BTreeMap<(u32, u32), [Option<Tensor>; 3]>;
const KINDS: [&str; 3] = ["", "_exps", "_shexp"];

struct Tensor {
    shard: usize,
    info: TensorInfo,
    start: u64,
}

fn component(name: &str) -> Result<Option<(u32, u32, usize)>> {
    let Some(rest) = name.strip_prefix("blk.") else {
        return Ok(None);
    };
    let Some((layer, suffix)) = rest.split_once('.') else {
        return Ok(None);
    };
    for (kind, ending) in KINDS.iter().enumerate() {
        for (index, part) in ["gate", "up", "down"].iter().enumerate() {
            let base = format!("ffn_{part}{ending}");
            if suffix == format!("{base}.weight") {
                return Ok(Some((layer.parse()?, kind as u32, index)));
            }
            if suffix == format!("{base}.bias") || suffix.starts_with("ffn_gate_up") {
                return Err(format!("unsupported biased or fused FFN: {name}").into());
            }
        }
    }
    Ok(None)
}

fn directory(files: &[File]) -> Result<Groups> {
    let mut groups = Groups::new();
    let mut names = BTreeSet::new();
    let mut total = 0;
    for (shard, f) in files.iter().enumerate() {
        let len = f.metadata()?.len();
        if !f.metadata()?.is_file() || len > 1 << 40 {
            return Err("expected a regular GGUF shard of at most 1 TiB".into());
        }
        let mut buf = vec![0; len.min(32 << 20) as usize];
        f.read_exact_at(&mut buf, 0)?;
        if buf.len() < 24
            || u64::from_le_bytes(buf[8..16].try_into()?) > 100000
            || u64::from_le_bytes(buf[16..24].try_into()?) > 100000
        {
            return Err("truncated or excessive GGUF directory".into());
        }
        let h = parse_header(&buf)?;
        check_bounds(&h, len)?;
        for (key, expected) in [("split.count", files.len()), ("split.no", shard)] {
            if let Some(v) = h.get(key) {
                if v.as_u64() != Some(expected as u64) {
                    return Err(format!("wrong {key}, supply all shards in order").into());
                }
            } else if files.len() > 1 {
                return Err(format!("missing {key}").into());
            }
        }
        let mut keys = BTreeSet::new();
        if h.metadata.iter().any(|(k, _)| !keys.insert(k)) {
            return Err("duplicate GGUF metadata key".into());
        }
        let mut ranges = Vec::new();
        for t in h.tensors {
            total += 1;
            if total > 100000
                || t.name.len() > 512
                || t.name.contains('\u{fffd}')
                || t.name.contains('\0')
            {
                return Err("excessive tensor directory or invalid name".into());
            }
            if !names.insert(t.name.clone()) {
                return Err(format!("duplicate {}", t.name).into());
            }
            let start = h.data_offset + t.offset; // checked by check_bounds
            let component = component(&t.name)?;
            ranges.push((start, start + t.bytes(), component.is_some()));
            if let Some((layer, kind, j)) = component {
                let slot = &mut groups.entry((layer, kind)).or_default()[j];
                if slot.is_some() {
                    return Err("duplicate FFN component".into());
                }
                *slot = Some(Tensor {
                    shard,
                    info: t,
                    start,
                });
            }
        }
        ranges.sort_unstable();
        let (mut end, mut ffn_end) = (0, 0);
        for (start, stop, ffn) in ranges {
            if start < ffn_end || (ffn && start < end) {
                return Err("overlapping FFN extent".into());
            }
            end = end.max(stop);
            if ffn {
                ffn_end = stop;
            }
        }
    }
    if groups.is_empty() {
        return Err("no SwiGLU triplets".into());
    }
    Ok(groups)
}

fn source_hash(files: &[File]) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    for file in files {
        let length = file.metadata()?.len();
        if files.len() > 1 {
            hash.update(length.to_le_bytes());
        }
        let mut pos = 0;
        while pos < length {
            let n = (length - pos).min(buf.len() as u64) as usize;
            file.read_exact_at(&mut buf[..n], pos)?;
            hash.update(&buf[..n]);
            pos += n as u64;
        }
    }
    Ok(hash.finalize().into())
}

fn header(source: [u8; 32], body: [u8; 32], size: u64, count: u64) -> [u8; PAGE] {
    let mut h = [0; PAGE];
    h[..4].copy_from_slice(b"OXE2");
    h[4..8].copy_from_slice(&2u32.to_le_bytes());
    h[8..16].copy_from_slice(&size.to_le_bytes());
    h[16..24].copy_from_slice(&count.to_le_bytes());
    h[24..56].copy_from_slice(&source);
    h[56..88].copy_from_slice(&body);
    let mut crc = !0u32;
    for byte in &h[..PAGE - 4] {
        crc ^= *byte as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb88320 } else { 0 };
        }
    }
    h[PAGE - 4..].copy_from_slice(&(!crc).to_le_bytes());
    h
}

#[derive(Default)]
struct Stats {
    rows: u64,
    silent: u64,
    raw: u64,
    pair: u64,
    saved: u64,
    down: u64,
    packed: u64,
}

fn process(files: &[File], mode: &str, path: &Path) -> Result<()> {
    let groups = directory(files)?;
    let mut image = match mode {
        "scan" => None,
        "compile" => {
            let mut f = File::create_new(path)?;
            f.write_all(&[0; PAGE])?;
            Some(f)
        }
        "verify" => {
            let mut f = File::open(path)?;
            f.seek(SeekFrom::Start(PAGE as u64))?;
            Some(f)
        }
        _ => return Err("expected scan, compile or verify".into()),
    };
    let source = source_hash(files)?;
    let mut body = Sha256::new();
    let mut size = PAGE as u64;
    let mut stats = Stats::default();
    for ((layer, kind), triple) in groups {
        let [Some(g), Some(u), Some(d)] = triple else {
            return Err(format!("incomplete FFN layer {layer} kind {kind}").into());
        };
        let gs = &g.info.shape;
        if gs.len() != if kind == 1 { 3 } else { 2 } || gs != &u.info.shape || gs.contains(&0) {
            return Err(format!("gate/up shape {}", g.info.name).into());
        }
        let mut expected = gs.clone();
        expected.swap(0, 1);
        if expected != d.info.shape {
            return Err(format!("down shape {}", d.info.name).into());
        }
        let experts = gs.get(2).copied().unwrap_or(1);
        if experts > 65536 {
            return Err("expert count exceeds limit".into());
        }
        let tensors = [&g, &u, &d];
        let types = tensors.map(|t| t.info.ty.0);
        let mut data: [Vec<u8>; 3] = Default::default();
        for (v, t) in data.iter_mut().zip(tensors) {
            let bytes = t.info.bytes() / experts;
            if bytes > MAX_MATRIX as u64 || t.info.shape[0] % t.info.ty.info().unwrap().1 != 0 {
                return Err(format!("matrix budget or partial row {}", t.info.name).into());
            }
            v.resize(bytes as usize, 0);
        }
        let before = stats.silent;
        for expert in 0..experts {
            for (v, t) in data.iter_mut().zip(tensors) {
                let start = t.start + expert * v.len() as u64;
                files[t.shard].read_exact_at(v, start)?;
            }
            let e = Expert::new(
                gs[0].try_into()?,
                gs[1].try_into()?,
                types,
                data.each_ref().map(Vec::as_slice),
            )?;
            let id = [layer, kind, expert as u32];
            let plan = e.scan();
            let mut record = match mode {
                "verify" => vec![0; plan.record_len()],
                _ => e.pack(id),
            };
            if let Some(f) = &mut image {
                if mode == "verify" {
                    f.read_exact(&mut record)?;
                } else {
                    f.write_all(&record)?;
                }
            }
            let verified = e.verify(id, &record)?;
            let down = verified.down_bytes_skipped() as u64;
            if !record.is_empty() {
                stats.packed += 1;
                stats.saved += (plan.raw - record.len()) as u64;
            }
            stats.down += down;
            stats.rows += gs[1];
            stats.silent += plan.silent as u64;
            stats.pair += plan.raw as u64;
            stats.raw += plan.raw as u64 + data[2].len() as u64;
            size += record.len() as u64;
            body.update(&record);
        }
        if mode != "compile" {
            println!(
                "layer={layer} kind=ffn{} types={types:?} experts={experts} silent={} rows={}",
                KINDS[kind as usize],
                stats.silent - before,
                gs[1] * experts
            );
        }
    }
    let expected = header(source, body.finalize().into(), size, stats.packed);
    if let Some(mut f) = image {
        f.rewind()?;
        if mode == "verify" {
            let mut h = [0; PAGE];
            f.read_exact(&mut h)?;
            if h != expected || f.metadata()?.len() != size {
                return Err("header, digest, source or length mismatch".into());
            }
        } else {
            f.write_all(&expected)?;
            f.sync_all()?;
            return Ok(());
        }
    }
    let saved = stats.saved + stats.down;
    let sha = source
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    println!("{mode} source_sha256={sha} rows={} silent={} packed={} image_bytes={size} pair_bytes={} pair_saved={} down_saved={} ffn_bytes={} saved_bytes={saved} saved_MB={:.6} saved_pct={:.6}",
        stats.rows,stats.silent,stats.packed,stats.pair,stats.saved,stats.down,stats.raw,saved as f64/1e6,100.0*saved as f64/stats.raw as f64);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(3..=130).contains(&args.len()) {
        return Err("usage: oxe2 scan|compile|verify IMAGE GGUF...".into());
    }
    let files = args[2..]
        .iter()
        .map(File::open)
        .collect::<io::Result<Vec<_>>>()?;
    process(&files, args[0].to_str().ok_or("mode")?, args[1].as_ref())
}
