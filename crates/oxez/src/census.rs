//! Streaming GGUF v2/v3 census. Unknown tensor types pass through with their
//! entire physical extent. Header and alignment gaps count in the file total.
use super::{decode, encode, invalid, Kind};
use std::io::{self, Read, Seek, SeekFrom};
use std::time::{Duration, Instant};
fn num<R: Read, const N: usize>(r: &mut R) -> io::Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b[..N])?;
    Ok(u64::from_le_bytes(b))
}
fn string(r: &mut impl Read) -> io::Result<String> {
    let n = num::<_, 8>(r)?;
    if n > 4096 {
        return Err(invalid());
    }
    let mut b = vec![0; n as usize];
    r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(|_| invalid())
}
fn skip(
    r: &mut (impl Read + Seek),
    ty: u64,
    n: u64,
    end: u64,
    remaining: &mut u64,
) -> io::Result<()> {
    let width = match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            *remaining = remaining.checked_sub(n).ok_or_else(invalid)?;
            if n > end.saturating_sub(r.stream_position()?) / 8 {
                return Err(invalid());
            }
            for _ in 0..n {
                let len = num::<_, 8>(r)?;
                advance(r, len, end)?
            }
            return Ok(());
        }
        _ => return Err(invalid()),
    };
    advance(r, n.checked_mul(width).ok_or_else(invalid)?, end)
}
fn advance(r: &mut impl Seek, len: u64, end: u64) -> io::Result<()> {
    if len > end.saturating_sub(r.stream_position()?) {
        return Err(invalid());
    }
    r.seek_relative(i64::try_from(len).map_err(|_| invalid())?)
}
#[derive(Debug)]
pub struct Tensor {
    pub name: String,
    pub id: u32,
    pub weights: u64,
    pub offset: u64,
    pub size: u64,
}
pub fn directory(r: &mut (impl Read + Seek)) -> io::Result<Vec<Tensor>> {
    let end = r.seek(SeekFrom::End(0))?;
    let mut remaining = 1 << 22;
    r.rewind()?;
    if num::<_, 4>(r)? != u32::from_le_bytes(*b"GGUF") as u64 || !matches!(num::<_, 4>(r)?, 2 | 3) {
        return Err(invalid());
    }
    let nt = num::<_, 8>(r)?;
    let nm = num::<_, 8>(r)?;
    if nt == 0 || nt > 262144 || nm > 1 << 20 {
        return Err(invalid());
    }
    let mut align = 32;
    for _ in 0..nm {
        let key = string(r)?;
        let ty = num::<_, 4>(r)?;
        if key == "general.alignment" {
            if ty != 4 {
                return Err(invalid());
            }
            align = num::<_, 4>(r)?;
            if !align.is_power_of_two() {
                return Err(invalid());
            }
        } else if ty == 9 {
            let t = num::<_, 4>(r)?;
            let n = num::<_, 8>(r)?;
            skip(r, t, n, end, &mut remaining)?
        } else {
            skip(r, ty, 1, end, &mut remaining)?
        }
    }
    let mut ts = Vec::new();
    let mut budget = 32 << 20;
    for _ in 0..nt {
        let name = string(r)?;
        if name.len() > budget {
            return Err(invalid());
        }
        budget -= name.len();
        let dims = num::<_, 4>(r)?;
        if !(1..=4).contains(&dims) {
            return Err(invalid());
        }
        let row = num::<_, 8>(r)?;
        let mut weights = row;
        for _ in 1..dims {
            weights = weights.checked_mul(num::<_, 8>(r)?).ok_or_else(invalid)?
        }
        let id = num::<_, 4>(r)? as u32;
        let offset = num::<_, 8>(r)?;
        if weights == 0
            || offset % align != 0
            || (id == 20 && !row.is_multiple_of(32))
            || (matches!(id, 13 | 23) && !row.is_multiple_of(256))
            || Kind::from_ggml(id).is_some_and(|k| !row.is_multiple_of(k.weights() as u64))
        {
            return Err(invalid());
        }
        ts.push(Tensor {
            name,
            id,
            weights,
            offset,
            size: 0,
        });
    }
    let base = r
        .stream_position()?
        .checked_next_multiple_of(align)
        .ok_or_else(invalid)?;
    let mut end = end;
    ts.sort_by_key(|t| t.offset);
    for t in ts.iter_mut().rev() {
        t.offset = t.offset.checked_add(base).ok_or_else(invalid)?;
        let extent = end.checked_sub(t.offset).ok_or_else(invalid)?;
        t.size = if let Some(k) = Kind::from_ggml(t.id) {
            (t.weights / k.weights() as u64)
                .checked_mul(k.bytes() as u64)
                .ok_or_else(invalid)?
        } else {
            match t.id {
                0 | 26 => t.weights.checked_mul(4),
                1 | 25 => t.weights.checked_mul(2),
                24 => Some(t.weights),
                13 => (t.weights / 256).checked_mul(176), // Q5_K
                20 => (t.weights / 32).checked_mul(18),   // IQ4_NL
                23 => (t.weights / 256).checked_mul(136), // IQ4_XS
                27 | 28 => t.weights.checked_mul(8),
                _ => Some(extent),
            }
            .ok_or_else(invalid)?
        };
        if t.size > extent || t.size == 0 {
            return Err(invalid());
        }
        end = t.offset;
    }
    Ok(ts)
}
#[derive(Default, Debug)]
pub struct Stats {
    pub raw: u64,
    pub packed: u64,
    pub weights: u64,
    pub decoded: u64,
    pub elapsed: Duration,
    /// Includes scanned passthrough tensors. Only decoded bytes count towards throughput.
    pub scanned: u64,
    pub entropy_bits: f64,
}
impl Stats {
    pub fn ratio(&self) -> f64 {
        self.raw as f64 / self.packed as f64
    }
    pub fn bpw(&self) -> f64 {
        self.packed as f64 * 8. / self.weights as f64
    }
    pub fn saved(&self) -> f64 {
        100. * (1. - self.packed as f64 / self.raw as f64)
    }
    pub fn gb_s(&self) -> f64 {
        self.decoded as f64 / self.elapsed.as_nanos().max(1) as f64
    }
}
pub fn measure(
    r: &mut (impl Read + Seek),
    threads: usize,
    mut report: impl FnMut(&Tensor, &Stats),
) -> io::Result<Stats> {
    if !(1..=32).contains(&threads) {
        return Err(invalid());
    }
    let ts = directory(r)?;
    let raw = r.seek(SeekFrom::End(0))?;
    let mut total = Stats {
        raw,
        packed: raw,
        ..Stats::default()
    };
    for t in ts {
        let mut s = Stats {
            raw: t.size,
            weights: t.weights,
            packed: t.size,
            ..Stats::default()
        };
        let mut histogram = [0u64; 256];
        if let Some(k) = Kind::from_ggml(t.id) {
            r.seek(SeekFrom::Start(t.offset))?;
            s.packed = 0;
            let page = k.page_blocks() * k.bytes();
            let mut buf =
                vec![0; (page * threads * 2).min(usize::try_from(t.size).unwrap_or(usize::MAX))];

            while s.decoded < t.size {
                let n = (t.size - s.decoded).min(buf.len() as u64) as usize;
                let data = &mut buf[..n];
                r.read_exact(data)?;
                for &b in data.iter() {
                    histogram[b as usize] += 1
                }
                let mut pages = vec![Vec::new(); n.div_ceil(page)];
                let batch = pages.len().div_ceil(threads);
                std::thread::scope(|scope| -> io::Result<()> {
                    let mut workers = Vec::new();
                    for (src, dst) in data.chunks(page * batch).zip(pages.chunks_mut(batch)) {
                        workers.push(std::thread::Builder::new().spawn_scoped(
                            scope,
                            move || -> io::Result<()> {
                                for (bytes, p) in src.chunks(page).zip(dst) {
                                    *p = encode(k, bytes)?;
                                }
                                Ok(())
                            },
                        )?);
                    }
                    for h in workers {
                        h.join().map_err(|_| invalid())??
                    }
                    Ok(())
                })?;
                s.packed += pages.iter().map(|v| v.len() as u64).sum::<u64>();
                let start = Instant::now();
                std::thread::scope(|scope| -> io::Result<()> {
                    let jobs = pages.chunks(batch).zip(data.chunks(batch * page));
                    let mut handles = Vec::new();
                    for (group, original) in jobs {
                        handles.push(std::thread::Builder::new().spawn_scoped(
                            scope,
                            move || -> io::Result<()> {
                                for (p, src) in group.iter().zip(original.chunks(page)) {
                                    let (kind, out) = decode(p)?;
                                    if kind != k || out != src {
                                        return Err(invalid());
                                    }
                                }
                                Ok(())
                            },
                        )?);
                    }
                    for h in handles {
                        h.join().map_err(|_| invalid())??
                    }
                    Ok(())
                })?;
                s.elapsed += start.elapsed();
                s.decoded += n as u64;
            }
            s.scanned = s.decoded;
        } else if matches!(t.id, 13 | 20 | 23) {
            r.seek(SeekFrom::Start(t.offset))?;
            let mut buf = vec![0; 256 * 1024];
            while s.scanned < t.size {
                let n = (t.size - s.scanned).min(buf.len() as u64) as usize;
                r.read_exact(&mut buf[..n])?;
                for &b in &buf[..n] {
                    histogram[b as usize] += 1;
                }
                s.scanned += n as u64;
            }
        }
        if s.scanned > 0 {
            total.scanned += s.scanned;
            s.entropy_bits = histogram
                .iter()
                .filter(|&&x| x != 0)
                .map(|&x| x as f64 * (t.size as f64 / x as f64).log2())
                .sum();
            total.entropy_bits += s.entropy_bits;
        }

        total.weights = total.weights.checked_add(s.weights).ok_or_else(invalid)?;
        total.packed = (total.packed - s.raw)
            .checked_add(s.packed)
            .ok_or_else(invalid)?;
        total.decoded += s.decoded;
        total.elapsed += s.elapsed;
        report(&t, &s);
    }
    Ok(total)
}

#[test]
fn bounded_strings_and_bf16_tail() {
    use std::io::Cursor;
    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    f.extend(1u64.to_le_bytes().repeat(2));
    f.extend(0u64.to_le_bytes());
    f.extend(9u32.to_le_bytes());
    f.extend(8u32.to_le_bytes());
    f.extend(1u64.to_le_bytes());
    f.extend(0u64.to_le_bytes().repeat(2));
    f.extend(1u32.to_le_bytes());
    f.extend(32769u64.to_le_bytes());
    f.extend(30u32.to_le_bytes());
    f.extend(0u64.to_le_bytes());
    f.resize(f.len().next_multiple_of(32) + 65538, 0);
    let stats = measure(&mut Cursor::new(&f), 2, |t, s| {
        assert_eq!(t.id, 30);
        assert_eq!(s.decoded, 65538);
    })
    .unwrap();
    assert!(stats.saved() > 49.);
    for offset in [40, 48] {
        let mut bad = f.clone();
        bad[offset..offset + 8].fill(255);
        assert!(directory(&mut Cursor::new(bad)).is_err());
    }
}
