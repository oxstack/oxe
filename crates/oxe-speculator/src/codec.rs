//! B32 frame: magic, mode, little endian u32 element count, then either raw
//! words or low bytes, 256 frequencies, 32 states and interleaved u16 digits.
//! Each state stays in [2^16, 2^32), so at most one digit per symbol is needed.
const SHARDS: usize = 8;
const PARALLEL: usize = 1 << 20;
const LANES: usize = 32;
const SCALE: u32 = 4096;
const L: u32 = 65536;
const HEADER: usize = 8;
type Error = &'static str;

fn frequencies(src: &[u16]) -> [u32; 256] {
    let mut counts = [0u32; 256];
    for x in src {
        counts[(x >> 8) as usize] += 1;
    }
    // Cumulative rounding assigns exactly SCALE slots with at least one per used symbol.
    let spare = SCALE - counts.iter().filter(|&&x| x != 0).count() as u32;
    let mut carry = 0u64;
    counts.map(|x| {
        if x == 0 {
            return 0;
        }
        carry += u64::from(x) * u64::from(spare);
        let f = carry / src.len() as u64;
        carry %= src.len() as u64;
        f as u32 + 1
    })
}

/// Compress BF16 bit patterns without float conversion. Incompressible
/// frames expand by only the fixed header.
pub fn bf16_pack(src: &[u16]) -> Result<Vec<u8>, Error> {
    if src.len() < PARALLEL {
        return pack_one(src);
    }
    let n = u32::try_from(src.len()).map_err(|_| "frame too large")?;
    let mut out = b"B32\x02".to_vec();
    out.extend(n.to_le_bytes());
    for chunk in src.chunks(src.len().div_ceil(SHARDS)) {
        let shard = pack_one(chunk)?;
        out.extend((shard.len() as u32).to_le_bytes());
        out.extend(shard);
    }
    if out.len() > src.len() * 2 + HEADER {
        out.truncate(HEADER);
        out[3] = 0;
        for x in src {
            out.extend(x.to_le_bytes());
        }
    }
    Ok(out)
}

fn pack_one(src: &[u16]) -> Result<Vec<u8>, Error> {
    let n = u32::try_from(src.len()).map_err(|_| "frame too large")?;
    let mut out = b"B32\0".to_vec();
    out.extend(n.to_le_bytes());
    if src.len() > 640 {
        let freq = frequencies(src);
        let mut sum = 0;
        let base = freq.map(|f| {
            sum += f;
            sum - f
        });
        let mut states = [L; LANES];
        let mut digits = Vec::new();
        for (i, &x) in src.iter().enumerate().rev() {
            let s = (x >> 8) as usize;
            let f = freq[s];
            let a = &mut states[i % LANES];
            if (*a >> 20) >= f {
                digits.push(*a as u16);
                *a >>= 16;
            }
            *a = (*a / f) * SCALE + *a % f + base[s];
        }
        if digits.len() * 2 + 640 < src.len() {
            out[3] = 1;
            out.extend(src.iter().map(|&x| x as u8));
            for f in freq {
                out.extend((f as u16).to_le_bytes())
            }
            for a in states {
                out.extend(a.to_le_bytes())
            }
            for d in digits.into_iter().rev() {
                out.extend(d.to_le_bytes())
            }
            return Ok(out);
        }
    }
    for x in src {
        out.extend(x.to_le_bytes())
    }
    Ok(out)
}

/// Decode a complete frame. Check the byte plane before allocating output.
pub fn bf16_unpack(frame: &[u8]) -> Result<Vec<u16>, Error> {
    if frame.len() < HEADER || &frame[..3] != b"B32" {
        return Err("invalid header");
    }
    let n = u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize;
    let mut data = &frame[HEADER..];
    if data.len() < n || n > isize::MAX as usize / 2 {
        return Err("invalid length");
    }
    let mut out = vec![0; n];
    if frame[3] != 2 {
        unpack_one(frame, &mut out)?;
        return Ok(out);
    }
    if n < PARALLEL {
        return Err("short parallel frame");
    }
    // The container has exactly eight length-prefixed independent frames.
    // Never spawn recursively or allocate based on an inner length.
    std::thread::scope(|scope| -> Result<(), Error> {
        let mut jobs = Vec::new();
        for dst in out.chunks_mut(n.div_ceil(SHARDS)) {
            let (size, rest) = data.split_first_chunk::<4>().ok_or("missing length")?;
            let (shard, tail) = rest
                .split_at_checked(u32::from_le_bytes(*size) as usize)
                .ok_or("missing shard")?;
            data = tail;
            jobs.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || unpack_one(shard, dst))
                    .map_err(|_| "worker unavailable")?,
            );
        }
        for job in jobs {
            job.join().map_err(|_| "worker failed")??;
        }
        if !data.is_empty() {
            return Err("trailing bytes");
        }
        Ok(())
    })?;
    Ok(out)
}

fn unpack_one(frame: &[u8], out: &mut [u16]) -> Result<(), Error> {
    let n = out.len();
    if frame.len() < HEADER || &frame[..3] != b"B32" || frame[4..8] != (n as u32).to_le_bytes() {
        return Err("invalid shard");
    }
    let data = &frame[HEADER..];
    if frame[3] == 0 {
        if 2 * n != data.len() {
            return Err("invalid raw length");
        }
        for (x, b) in out.iter_mut().zip(data.as_chunks::<2>().0) {
            *x = u16::from_le_bytes(*b);
        }
        return Ok(());
    }
    if frame[3] != 1 || data.len().saturating_sub(640) < n || n == 0 {
        return Err("invalid frame");
    }
    let (low, data) = data.split_at(n);
    let mut table = vec![(0u16, 0u16, 0u16); SCALE as usize];
    let mut base = 0;
    for (s, b) in data[..512].as_chunks::<2>().0.iter().enumerate() {
        let f = u16::from_le_bytes([b[0], b[1]]);
        let end = base + usize::from(f);
        table
            .get_mut(base..end)
            .ok_or("bad frequency")?
            .fill(((s as u16) << 8, f, base as u16));
        base = end;
    }
    if base != table.len() {
        return Err("incomplete distribution");
    }
    let mut states = [0u32; LANES];
    for (state, b) in states
        .iter_mut()
        .zip(data[512..640].as_chunks::<4>().0.iter())
    {
        *state = u32::from_le_bytes(*b);
        if *state < L {
            return Err("invalid initial state");
        }
    }
    let (digits, tail) = data[640..].as_chunks::<2>();
    let mut used = 0;

    for (dst, ls) in out.chunks_mut(LANES).zip(low.chunks(LANES)) {
        for ((a, x), &lo) in states.iter_mut().zip(dst.iter_mut()).zip(ls) {
            let slot = *a % SCALE;
            let (hi, f, start) = table[slot as usize];
            *x = hi | u16::from(lo);
            *a = (*a / SCALE) * u32::from(f) + (slot - u32::from(start));
        }
        for a in &mut states[..dst.len()] {
            let word = digits.get(used).copied().unwrap_or_default();
            let take = *a < L;
            *a = if take {
                (*a << 16) | u32::from(u16::from_le_bytes(word))
            } else {
                *a
            };
            used += usize::from(take);
        }
    }
    if !tail.is_empty() || used != digits.len() || states != [L; LANES] {
        return Err("invalid final state");
    }
    Ok(())
}
