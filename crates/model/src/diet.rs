//! Preserve the serialized metadata verbatim, rewriting only the tensor directory
//! and aligned payloads. Work in fixed-size batches independent of model size.
use crate::dflash::{f16_bits_to_f32, f32_to_f16_bits};
use gguf::{GgmlType as Ty, Gguf};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn pack(src: &Path, dst: &Path, head: bool, router: bool) -> Result<()> {
    let g = Gguf::open(src)?;
    let h = &g.header;
    if h.architecture() != Some("minicpm5_moe") {
        return Err("expected minicpm5_moe".into());
    }
    let align = h
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(32);
    if align > 1048576 {
        return Err("excessive GGUF alignment".into());
    }
    let mut input = g.file();
    let mut prefix = [0; 16];
    input.read_exact(&mut prefix)?;
    let count = usize::try_from(u64::from_le_bytes(prefix[8..].try_into()?))?;
    // The reader may append a synthetic tied output. Never serialize that alias.
    let tensors = h.tensors.get(..count).ok_or("invalid tensor count")?;
    let mut start = h.header_bytes_read;
    let mut offset = 0u64;
    let mut layout = Vec::with_capacity(count);
    for t in tensors {
        if t.name.contains('\u{fffd}') || t.shape.is_empty() || t.shape.contains(&0) {
            return Err("invalid tensor".into());
        }
        start = start
            .checked_sub(24 + t.name.len() as u64 + 8 * t.shape.len() as u64)
            .ok_or("invalid directory")?;
        let ty = match t.ty {
            Ty::Q6_K
                if t.name.ends_with(".ffn_down_exps.weight")
                    || (head && t.name == "output.weight") =>
            {
                Ty::Q4_K
            }
            Ty::F32 if router && t.name.ends_with(".ffn_gate_inp.weight") => Ty::Q8_0,
            other => other,
        };
        let (_, block, size) = ty.info().ok_or("unknown type")?;
        if t.shape[0] % block != 0 {
            return Err("incomplete row".into());
        }
        layout.push((ty, offset));
        let bytes = (t.elements() / block)
            .checked_mul(size)
            .ok_or("size overflow")?;
        offset = offset
            .checked_add(bytes)
            .and_then(|n| n.checked_next_multiple_of(align))
            .ok_or("offset overflow")?;
    }
    h.data_offset
        .checked_add(offset)
        .ok_or("file size overflow")?;
    input.rewind()?;
    let mut out = File::create_new(dst)?;
    if io::copy(&mut input.take(start), &mut out)? != start {
        return Err("short header".into());
    }
    for (t, &(ty, off)) in tensors.iter().zip(&layout) {
        out.write_all(&(t.name.len() as u64).to_le_bytes())?;
        out.write_all(t.name.as_bytes())?;
        out.write_all(&(t.shape.len() as u32).to_le_bytes())?;
        for dim in &t.shape {
            out.write_all(&dim.to_le_bytes())?
        }
        out.write_all(&ty.0.to_le_bytes())?;
        out.write_all(&off.to_le_bytes())?;
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    for (t, (ty, off)) in tensors.iter().zip(layout) {
        out.seek(SeekFrom::Start(h.data_offset + off))?;
        let data = g.tensor_data(t);
        if ty == t.ty {
            out.write_all(data)?
        } else {
            let (ib, ob) = if ty == Ty::Q4_K {
                (210, 144)
            } else {
                (128, 34)
            };
            const BLOCKS: usize = 4096;
            for batch in data.chunks(ib * BLOCKS * workers) {
                let mut buf = vec![0; batch.len() / ib * ob];
                std::thread::scope(|scope| {
                    for (x, y) in batch.chunks(ib * BLOCKS).zip(buf.chunks_mut(ob * BLOCKS)) {
                        scope.spawn(move || {
                            for (a, b) in x.chunks_exact(ib).zip(y.chunks_exact_mut(ob)) {
                                convert_block(ty, a, b);
                            }
                        });
                    }
                });
                out.write_all(&buf)?;
            }
        }
        g.drop_cache(t);
    }
    out.sync_all()?;
    Gguf::open(dst)?;
    Ok(())
}

fn convert_block(ty: Ty, a: &[u8], b: &mut [u8]) {
    if ty == Ty::Q4_K {
        let mut row = [0.; 256];
        // Q6_K stores two halves, each with four groups of 32
        // codes. The high two bits share a byte across the four groups.
        let d = f16_bits_to_f32(u16::from_le_bytes([a[208], a[209]]));
        for (i, v) in row.iter_mut().enumerate() {
            let group = i / 32 % 4;
            let lo = (a[i / 128 * 64 + i % 64] >> (4 * (group / 2))) & 15;
            let hi = (a[128 + i / 128 * 32 + i % 32] >> (2 * group)) & 3;
            *v = d * (a[192 + i / 16] as i8 as f32) * ((lo + 16 * hi) as f32 - 32.);
        }
        crate::dflash::quantize_row_q4_k(&row, b);
    } else {
        let row: [f32; 32] =
            std::array::from_fn(|i| f32::from_le_bytes(a[4 * i..4 * i + 4].try_into().unwrap()));
        let d = row.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
        b[..2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        for (q, v) in b[2..].iter_mut().zip(row) {
            *q = if d == 0. {
                0
            } else {
                (v / d).round() as i8 as u8
            };
        }
    }
}
