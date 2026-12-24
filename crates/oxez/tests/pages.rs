use oxez::{census::measure, decode, encode, Kind, MAX_BLOCKS};
use std::{
    io::{Cursor, Write},
    process::{Command, Stdio},
};
fn sha(bytes: &[u8]) -> Vec<u8> {
    let mut child = if cfg!(target_os = "macos") {
        let mut c = Command::new("shasum");
        c.args(["-a", "256"]);
        c
    } else {
        Command::new("sha256sum")
    }
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .spawn()
    .unwrap();
    child.stdin.take().unwrap().write_all(bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    out.stdout[..64].to_vec()
}
const KINDS: [Kind; 3] = [Kind::Q4K, Kind::Q6K, Kind::Q8];
#[test]
fn distributions_and_sha256() {
    let mut seed = 9u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as f64 + 0.5) / 4294967296.
    };
    for k in KINDS {
        for mode in 0..7 {
            let mut data = vec![0; k.bytes() * MAX_BLOCKS];
            for (i, b) in data.iter_mut().enumerate() {
                let u = rand();
                let v = match mode {
                    0 => 0.,
                    1 => -1.,
                    2 => i as u8 as i8 as f64,
                    3 => (-2. * u.ln()).sqrt() * (std::f64::consts::TAU * rand()).cos() * 9.,
                    4 => -6. * (u - 0.5).signum() * (1. - 2. * (u - 0.5).abs()).ln(),
                    5 => ((u - 0.5) * std::f64::consts::PI).tan() * 4.,
                    _ => u * 256. - 128.,
                };
                *b = v.round() as i8 as u8;
            }
            let page = encode(k, &data).unwrap();
            assert_eq!(page, encode(k, &data).unwrap());
            let (kind, out) = decode(&page).unwrap();
            assert_eq!(k, kind);
            assert_eq!(sha(&data), sha(&out));
            assert_eq!(data, out);
            if mode < 2 {
                assert!(page.len() < 100)
            }
        }
    }
}
#[test]
fn lane_tails_and_truncation() {
    for k in KINDS {
        for n in 1..=65 {
            let data: Vec<_> = (0..k.bytes() * n)
                .map(|i| if i % 13 == 0 { 0xff } else { 0 })
                .collect();
            let mut p = encode(k, &data).unwrap();
            assert_eq!(decode(&p).unwrap().1, data);
            if n == 33 {
                for i in 0..p.len() {
                    assert!(decode(&p[..i]).is_err())
                }
            }
            p.push(0);
            assert!(decode(&p).is_err());
        }
        assert!(encode(k, &[]).is_err());
        assert!(encode(k, &vec![0; k.bytes() * MAX_BLOCKS + 1]).is_err());
    }
}
fn fixture() -> Vec<u8> {
    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    f.extend(2u64.to_le_bytes());
    f.extend(1u64.to_le_bytes());
    f.extend(1u64.to_le_bytes());
    f.push(b'a');
    f.extend(9u32.to_le_bytes());
    f.extend(8u32.to_le_bytes());
    f.extend(1u64.to_le_bytes());
    f.extend(2u64.to_le_bytes());
    f.extend(b"hi");
    for (name, id, size, off) in [(b'b', 0u32, 2u64, 1474560u64), (b'a', 12, 256 * 10240, 0)] {
        f.extend(1u64.to_le_bytes());
        f.push(name);
        f.extend(1u32.to_le_bytes());
        f.extend(size.to_le_bytes());
        f.extend(id.to_le_bytes());
        f.extend(off.to_le_bytes());
    }
    f.resize(f.len().next_multiple_of(32) + 1474568, 0);
    f
}
#[test]
fn census_counts_metadata_gaps_and_passthrough() {
    let data = fixture();
    let mut f = Cursor::new(&data);
    let one = measure(&mut f, 1, |_, _| {}).unwrap();
    let many = measure(&mut f, 3, |_, _| {}).unwrap();
    assert_eq!(one.packed, many.packed);
    assert_eq!(many.decoded, 1474560);
    assert_eq!(many.raw, data.len() as u64);
    assert_eq!(many.packed, many.raw - many.decoded + 5 * (8 + 6 * 2));
    assert!(many.gb_s() > 0.);
    for n in 0..160 {
        assert!(measure(&mut Cursor::new(&data[..n]), 2, |_, _| {}).is_err())
    }
}

#[test]
fn mixed_stream_and_corrupt_ans_header() {
    let mut stream = Vec::new();
    for k in KINDS {
        stream.extend(encode(k, &vec![0; k.bytes()]).unwrap())
    }
    let mut cursor = &stream[..];
    for k in KINDS {
        assert_eq!(
            oxez::decode_next(&mut cursor).unwrap(),
            (k, vec![0; k.bytes()])
        )
    }
    assert!(cursor.is_empty());
    let mut data = vec![0; 34 * 2048];
    for (i, r) in data.as_chunks_mut::<34>().0.iter_mut().enumerate() {
        r[0] = i as u8 % 3
    }
    let mut p = encode(Kind::Q8, &data).unwrap();
    assert_eq!(p[8], 2);
    for offset in [0, 4, 5, 9, 12, 13, 21, 22, 23] {
        let saved = p[offset];
        p[offset] = 255;
        let mut cursor = &p[..];
        assert!(oxez::decode_next(&mut cursor).is_err());
        assert_eq!(cursor.len(), p.len());
        p[offset] = saved;
    }
}

#[test]
fn entropy_only_formats_exclude_alignment_padding() {
    for (id, row, bytes) in [(13u32, 256u64, 176), (20, 32, 18), (23, 256, 136)] {
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(1u64.to_le_bytes());
        data.extend(0u64.to_le_bytes().repeat(2));
        data.extend(1u32.to_le_bytes());
        let dim = data.len();
        data.extend(row.to_le_bytes());
        data.extend(id.to_le_bytes());
        data.extend(0u64.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0);
        data.extend([0, 1].repeat(bytes / 2));
        data.extend([255; 17]);
        let stats = measure(&mut Cursor::new(&data), 1, |_, s| {
            assert_eq!(s.scanned, bytes as u64);
            assert_eq!(s.raw, s.packed);
            assert_eq!(s.entropy_bits, bytes as f64);
        })
        .unwrap();
        assert_eq!(stats.scanned, bytes as u64);
        assert_eq!(stats.decoded, 0);
        assert_eq!(stats.packed, data.len() as u64);
        data[dim..dim + 8].copy_from_slice(&(row - 1).to_le_bytes());
        assert!(measure(&mut Cursor::new(data), 1, |_, _| {}).is_err());
    }
}
