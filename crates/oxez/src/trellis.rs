//! OXQ2Z streams an existing trellis archive without re-quantizing weights.
//! Each page has a bounded raw length and a bounded rANS payload. The
//! terminal digest covers the entire uncompressed archive in order.
use super::{ans, invalid, io, Read};
use sha2::{Digest, Sha256};
use std::io::Write;
const PAGE: usize = 65536;
const MAGIC: &[u8; 8] = b"OXQ2Z001";

pub fn pack(mut src: impl Read, mut dst: impl Write) -> io::Result<[u8; 32]> {
    dst.write_all(MAGIC)?;
    let mut hash = Sha256::new();
    let mut raw = vec![0; PAGE];
    let mut encoded = Vec::with_capacity(PAGE + 1024);
    loop {
        let n = src.read(&mut raw)?;
        dst.write_all(&(n as u32).to_le_bytes())?;
        if n == 0 {
            break;
        }
        hash.update(&raw[..n]);
        encoded.clear();
        ans::encode(&raw[..n], &mut encoded);
        dst.write_all(&(encoded.len() as u32).to_le_bytes())?;
        dst.write_all(&encoded)?;
    }
    let digest = hash.finalize();
    dst.write_all(&digest)?;
    Ok(digest.into())
}

/// Write to temporary storage only. Publish after success.
pub fn unpack(mut src: impl Read, mut dst: impl Write, limit: u64) -> io::Result<[u8; 32]> {
    let mut magic = [0; 8];
    src.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(invalid());
    }
    let mut hash = Sha256::new();
    let mut left = limit;
    let mut encoded = vec![0; PAGE + 1];
    loop {
        let mut word = [0; 4];
        src.read_exact(&mut word)?;
        let n = u32::from_le_bytes(word) as usize;
        if n == 0 {
            break;
        }
        if n > PAGE || n as u64 > left {
            return Err(invalid());
        }
        left -= n as u64;
        src.read_exact(&mut word)?;
        let len = u32::from_le_bytes(word) as usize;
        if len > n + 1 {
            return Err(invalid());
        }
        src.read_exact(&mut encoded[..len])?;
        let mut payload = &encoded[..len];
        let raw = ans::decode(&mut payload, n)?;
        if !payload.is_empty() {
            return Err(invalid());
        }
        hash.update(&raw);
        dst.write_all(&raw)?;
    }
    let digest: [u8; 32] = hash.finalize().into();
    let mut expected = [0; 32];
    src.read_exact(&mut expected)?;
    if expected != digest || src.read(&mut [0])? != 0 {
        return Err(invalid());
    }
    Ok(digest)
}

#[test]
fn archive_integrity() {
    let raw: Vec<_> = (0..2 * PAGE + 31).map(|i| (i % 64) as u8).collect();
    let mut z = vec![];
    let digest = pack(&raw[..], &mut z).unwrap();
    assert!(z.len() < raw.len());
    let mut out = vec![];
    assert_eq!(unpack(&z[..], &mut out, raw.len() as u64).unwrap(), digest);
    assert_eq!(out, raw);
    assert!(unpack(&z[..], io::sink(), 1).is_err());
    *z.last_mut().unwrap() ^= 1;
    assert!(unpack(&z[..], io::sink(), u64::MAX).is_err());
}
