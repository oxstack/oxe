use super::*;
use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};

fn random(s: &mut u32) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    *s
}
fn weights(n: usize) -> Vec<u16> {
    let mut seed = 17;
    (0..n)
        .map(|_| {
            let x = (0..12)
                .map(|_| random(&mut seed) as f32 / u32::MAX as f32)
                .sum::<f32>()
                - 6.;
            let sigma =
                0.015625 * 2f32.powf((random(&mut seed) as f32 / u32::MAX as f32 - 0.5) * 6.);
            (((x * sigma).to_bits() + 0x8000) >> 16) as u16
        })
        .collect()
}
fn verify(v: &[u16]) -> Vec<u8> {
    let encoded = bf16_pack(v).unwrap();
    let decoded = bf16_unpack(&encoded).unwrap();
    let hash =
        |x: &[u16]| Sha256::digest(x.iter().flat_map(|a| a.to_le_bytes()).collect::<Vec<_>>());
    assert_eq!(hash(v), hash(&decoded));
    assert_eq!(v, decoded);
    encoded
}
#[test]
fn all_patterns_and_tail_lanes() {
    let mut src: Vec<_> = (0..=u16::MAX).collect();
    assert_eq!(verify(&src)[3], 0);
    src.extend(vec![0xff81; 200000]);
    assert_eq!(verify(&src)[3], 1);
    for n in [0, 1, 31, 32, 33, 641, 65537] {
        verify(&vec![0x8000; n]);
    }
    let w = weights(4130);
    for tail in 0..32 {
        verify(&w[..4096 + tail]);
    }
}
#[test]
fn malformed_frames() {
    let mut b = verify(&weights(4096));
    for i in [0, 1, 3, 7, 8, 4096, 4500, b.len() - 1] {
        assert!(bf16_unpack(&b[..i]).is_err());
    }
    b.push(1);
    assert!(bf16_unpack(&b).is_err());
    b.pop();
    b[4104..4106].fill(255);
    assert!(bf16_unpack(&b).is_err());
    b[4..8].fill(255);
    assert!(bf16_unpack(&b).is_err());
}

const VOCAB: usize = 151936;
const TARGET: [u8; 32] = [7; 32];
fn fixture(block: usize, layers: usize) -> Vec<u8> {
    let mut b = b"OXS1".to_vec();
    b.extend(TARGET);
    b.extend((VOCAB as u32).to_le_bytes());
    b.extend([layers as u8, block as u8, 0, 0]);
    for i in 0..CANDIDATES {
        b.extend((i as u32 + 1).to_le_bytes())
    }
    let mut seed = 133;
    for _ in 0..VOCAB + block * CANDIDATES + layers * EXPERTS {
        b.extend([0, 0x24]); // 1/64
        b.extend((0..WIDTH).map(|_| random(&mut seed) as u8));
    }
    b
}
#[test]
fn checkpoint_bounds() {
    let mut b = fixture(8, 1);
    assert!(size(BUDGET / ROW, 1, 8).is_err());
    for i in [0, 35, 43, b.len() - 1] {
        assert!(TinySpeculator::load(&b[..i], &TARGET).is_err());
    }
    assert!(TinySpeculator::load(&b, &[0; 32]).is_err());
    b[41] = 9;
    assert!(TinySpeculator::load(&b, &TARGET).is_err());
    b[41] = 8;
    b[HEADER + 4 * CANDIDATES + 1] = 0x7c;
    assert!(TinySpeculator::load(&b, &TARGET).is_err());
}
#[test]
fn teacher_updates_both_heads() {
    let mut b = fixture(8, 2);
    for row in b[HEADER + CANDIDATES * 4..].as_chunks_mut::<ROW>().0 {
        row[2..].fill(0);
    }
    b[HEADER + CANDIDATES * 4 + 2..HEADER + CANDIDATES * 4 + ROW].fill(64);
    let m = TinySpeculator::load(&b, &TARGET).unwrap();
    assert!(m.predict(&[]).is_err());
    assert!(m.predict(&[VOCAB as u32]).is_err());
    let p = m.predict(&[0]).unwrap();
    assert_eq!(&p.next_k_tokens[..8], &[1; 8]);
    assert_eq!(p.predicted_top_k_experts[1], [0, 1, 2, 3]);
    let mut t = vec![0.; VOCAB];
    t[112] = 20.;
    let mut r = [0.; EXPERTS];
    r[73] = 20.;
    let sample = Teacher::capture(&m, &[0], &[&t[..]; 8], &[&r[..]; 2]).unwrap();
    assert_eq!(sample.json()["logits"][111], 20.);
    assert_eq!(
        sample.binary().len(),
        40 + 4 * (1 + CANDIDATES + 8 * CANDIDATES + 2 * EXPERTS)
    );
    sample.train(&mut b, 0.25).unwrap();
    let p = TinySpeculator::load(&b, &TARGET)
        .unwrap()
        .predict(&[0])
        .unwrap();
    assert_eq!(&p.next_k_tokens[..8], &[112; 8]);
    assert_eq!(p.predicted_top_k_experts[1], [73, 0, 1, 2]);
}
#[test]
#[ignore = "release microbenchmark"]
fn benchmark() {
    let v = weights(1 << 20);
    let b = verify(&v);
    let start = Instant::now();
    for _ in 0..100 {
        black_box(bf16_unpack(black_box(&b)).unwrap());
    }
    println!(
        "codec {} bytes, saving {:.2}%, {:.3} GB/s",
        b.len(),
        100. - 50. * b.len() as f64 / v.len() as f64,
        200. * v.len() as f64 / start.elapsed().as_secs_f64() / 1e9
    );
    for block in [8, 12] {
        let b = fixture(block, 48);
        let m = TinySpeculator::load(&b, &TARGET).unwrap();
        let mut seed = 42;
        let mut times = Vec::new();
        for _ in 0..1000 {
            let ids: [u32; 8] = std::array::from_fn(|_| random(&mut seed) % VOCAB as u32);
            let start = Instant::now();
            black_box(m.predict(black_box(&ids)).unwrap());
            times.push(start.elapsed());
        }
        times.sort();
        println!(
            "B{block} {} bytes p50 {:?} p95 {:?}",
            b.len(),
            times[500],
            times[950]
        );
    }
}

#[test]
fn train_from_serialized_teacher_and_place() {
    let mut storage = vec![0; BUDGET];
    let ids = std::array::from_fn(|i| i as u32);
    let mut row = [64; ROW];
    row[..2].copy_from_slice(&[0, 0x24]);
    let embeddings = vec![row; 1024];
    let m = TinySpeculator::initialize(&mut storage, &TARGET, &ids, &embeddings, 3, 12).unwrap();
    let n = m.image().len();
    let mut tokens = vec![0.; 1024];
    tokens[90] = 50.;
    let mut router = [0.; EXPERTS];
    router[7] = 10.;
    let sample = Teacher::capture(
        &m,
        &[32, 55],
        &[tokens.as_slice(); 12],
        &[router.as_slice(); 3],
    )
    .unwrap();
    let mut record = sample.binary();
    let reloaded = Teacher::from_binary(&m, &record).unwrap();
    assert_eq!(reloaded.json(), sample.json());
    record[40 + 8] ^= 1;
    assert!(Teacher::from_binary(&m, &record).is_err());
    record[40 + 8] ^= 1;
    record.truncate(record.len() - 1);
    assert!(Teacher::from_binary(&m, &record).is_err());
    reloaded.train(&mut storage[..n], 0.125).unwrap();
    let model = TinySpeculator::load(&storage[..n], &TARGET).unwrap();
    assert!(model.place(&mut [0; 16]).is_err());
    let mut arena = vec![0; n];
    let placed = model.place(&mut arena).unwrap();
    let result = placed.predict(&[32, 55]).unwrap();
    assert_eq!(result.next_k_tokens, [90; 12]);
    assert_eq!(result.predicted_top_k_experts[2][0], 7);
}

#[test]
fn parallel_container_rejects_bad_lengths_and_nested_shards() {
    let mut b = verify(&vec![0x7f80; (1 << 20) + 1]);
    assert_eq!(b[3], 2);
    b[15] = 2;
    assert!(bf16_unpack(&b).is_err());
    b[15] = 1;
    b[8..12].fill(0xff);
    assert!(bf16_unpack(&b).is_err());
}
