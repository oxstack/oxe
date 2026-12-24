//! Byte-renormalized rANS. State i owns symbols i, i+32, ... . Refills
//! occur in ascending lane order, with one shared cursor for all 32 lanes.
use super::{invalid, io, Read};
const LANES: usize = 32;
const LOG: u32 = 12;
const TOTAL: u32 = 1 << LOG;
const LOW: u32 = 1 << 23;
pub fn encode(data: &[u8], out: &mut Vec<u8>) {
    let start = out.len();
    let mut freq = [0u32; 256];
    for &b in data {
        freq[b as usize] += 1
    }
    let used = freq.iter().filter(|&&f| f != 0).count() as u32;
    if used == 1 {
        out.extend([1, data[0]]);
        return;
    }
    if data.len() > 128 + 3 * used as usize + 6 {
        out.push(2);
        out.extend((used as u16).to_le_bytes());
        let mut base = [0u32; 256];
        let mut cumulative = 0;
        let mut assigned = 0;
        for (b, f) in freq.iter_mut().enumerate() {
            if *f == 0 {
                continue;
            }
            cumulative += *f;
            base[b] = assigned;
            let end = cumulative * (TOTAL - used) / data.len() as u32;
            *f = 1 + end - (cumulative - *f) * (TOTAL - used) / data.len() as u32;
            assigned += *f;
            out.push(b as u8);
            out.extend((*f as u16).to_le_bytes());
        }
        let header = out.len();
        out.resize(header + 4 + 4 * LANES, 0);
        let payload = out.len();
        let mut states = [LOW; LANES];
        for (i, &b) in data.iter().enumerate().rev() {
            let x = &mut states[i % LANES];
            let f = freq[b as usize];
            while *x >= ((LOW >> LOG) << 8) * f {
                out.push(*x as u8);
                *x >>= 8
            }
            *x = ((*x / f) << LOG) + *x % f + base[b as usize];
        }
        if out.len() - start < data.len() + 1 {
            out[payload..].reverse();
            let len = (out.len() - payload) as u32;
            out[header..header + 4].copy_from_slice(&len.to_le_bytes());
            for (dst, x) in out[header + 4..payload]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(states)
            {
                dst.copy_from_slice(&x.to_le_bytes())
            }
            return;
        }
        out.truncate(start);
    }
    out.push(0);
    out.extend(data);
}
fn take<const N: usize>(r: &mut &[u8]) -> io::Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
pub fn decode(r: &mut &[u8], len: usize) -> io::Result<Vec<u8>> {
    match take::<1>(r)?[0] {
        0 => {
            let mut out = vec![0; len];
            r.read_exact(&mut out)?;
            return Ok(out);
        }
        1 => return Ok(vec![take::<1>(r)?[0]; len]),
        2 => (),
        _ => return Err(invalid()),
    }
    let used = u16::from_le_bytes(take(r)?);
    if !(2..=256).contains(&used) {
        return Err(invalid());
    }
    let mut lut = vec![(0u8, 0u16, 0u16); TOTAL as usize];
    let mut offset = 0;
    let mut last = None;
    for _ in 0..used {
        let b = take::<1>(r)?[0];
        let f = u16::from_le_bytes(take(r)?);
        let end = offset + f as usize;
        if last.is_some_and(|v| v >= b) || f == 0 || end > lut.len() {
            return Err(invalid());
        }
        last = Some(b);
        lut[offset..end].fill((b, f, offset as u16));
        offset = end;
    }
    if offset != lut.len() {
        return Err(invalid());
    }
    let size = u32::from_le_bytes(take(r)?) as usize;
    let mut states = [0; LANES];
    for x in &mut states {
        *x = u32::from_le_bytes(take(r)?);
        if !(LOW..LOW * 256).contains(x) {
            return Err(invalid());
        }
    }
    let (mut bytes, rest) = r.split_at_checked(size).ok_or_else(invalid)?;
    *r = rest;
    let mut out = vec![0; len];
    for batch in out.chunks_mut(LANES) {
        for (dst, x) in batch.iter_mut().zip(&mut states) {
            let slot = *x & (TOTAL - 1);
            let (b, f, base) = lut[slot as usize];
            *dst = b;
            *x = (*x >> LOG) * f as u32 + slot - base as u32;
        }
        for x in &mut states[..batch.len()] {
            while *x < LOW {
                *x = (*x << 8) | take::<1>(&mut bytes)?[0] as u32
            }
        }
    }
    if !bytes.is_empty() || states != [LOW; LANES] {
        return Err(invalid());
    }
    Ok(out)
}
