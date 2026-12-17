//! Skip tokenizer arrays without materializing the GGUF metadata.
use super::*;
use std::io::SeekFrom;
type Reader = BufReader<File>;
fn word<const N: usize>(r: &mut Reader) -> Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn small(r: &mut Reader) -> Result<u32> {
    Ok(u32::from_le_bytes(word(r)?))
}

fn big(r: &mut Reader) -> Result<u64> {
    Ok(u64::from_le_bytes(word(r)?))
}

fn string(r: &mut Reader) -> Result<String> {
    let n = big(r)?;
    ensure(n <= 4096)?;
    let mut b = vec![0; n as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8(b)?)
}

fn skip(r: &mut Reader, ty: u32, n: u64, depth: u8) -> Result<()> {
    ensure(depth < 8)?;
    let size = match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 | 9 => {
            ensure(n <= 16_777_216)?;
            for _ in 0..n {
                let sub = if ty == 9 { small(r)? } else { 0 };
                let len = big(r)?;
                skip(r, sub, len, depth + 1)?;
            }
            return Ok(());
        }
        _ => return Err("unknown GGUF value".into()),
    };
    let len = n.checked_mul(size).ok_or("array overflow")?;
    r.seek(SeekFrom::Current(len.try_into()?))?;
    Ok(())
}

pub(super) fn read(file: &File) -> Result<(Vec<Entry>, Activity)> {
    let mut r = BufReader::new(file.try_clone()?);
    r.rewind()?;
    ensure(&word::<4>(&mut r)? == b"GGUF" && matches!(small(&mut r)?, 2 | 3))?;
    let count = big(&mut r)?;
    let keys = big(&mut r)?;
    ensure(count <= LIMIT && keys <= 1_000_000)?;
    let mut alignment = 32;
    let mut used = Activity::default();
    for _ in 0..keys {
        let key = string(&mut r)?;
        let ty = small(&mut r)?;
        if key == "general.alignment" && ty == 4 {
            alignment = small(&mut r)? as u64;
            ensure(alignment.is_power_of_two())?;
        } else if key.ends_with(".expert_used_count") && matches!(ty, 4 | 5 | 10 | 11) {
            used.experts = if ty <= 5 {
                small(&mut r)? as u64
            } else {
                big(&mut r)?
            };
        } else if key.ends_with("ple.head_vocab_sizes") && ty == 9 {
            let sub = small(&mut r)?;
            used.ple = big(&mut r)?;
            skip(&mut r, sub, used.ple, 1)?;
        } else {
            skip(&mut r, ty, 1, 0)?;
        }
    }
    let mut entries = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let name = string(&mut r)?;
        ensure(!name.is_empty() && name.len() <= 127 && !name.contains('\0'))?;
        let rank = small(&mut r)?;
        ensure((1..=4).contains(&rank))?;
        let mut dims = [1; 4];
        for d in &mut dims[..rank as usize] {
            *d = big(&mut r)?;
        }
        let ty = small(&mut r)?;
        let offset = big(&mut r)?;
        ensure(offset % alignment == 0)?;
        entries.push(Entry {
            name,
            dims,
            ty,
            offset,
            layout: Layout::Raw,
        });
    }
    let start = r
        .stream_position()?
        .checked_next_multiple_of(alignment)
        .ok_or("alignment overflow")?;
    let len = file.metadata()?.len();
    for e in &mut entries {
        e.offset = add(start, e.offset)?;
        ensure(add(e.offset, e.bytes()?)? <= len)?;
    }
    unique(&entries)?;
    Ok((entries, used))
}
