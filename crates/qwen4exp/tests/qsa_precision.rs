//! B4 whole-prefix shadow. Run with tools/tsunami7/key_refine.py.
use qwen4exp::ffi::f16_to_f32;
use qwen4exp::qsa_shared_scan::{
    qsa_exact_prune::ExactPrefix, Branch, PoolKey, QsaSharedIndexScan, Query,
};
use std::io::{BufReader, Read};
use std::time::Instant;

type Heads = [[f32; 128]; 4];

fn bits(scan: &QsaSharedIndexScan, lane: usize) -> Vec<(u32, u32)> {
    scan.selected(lane)
        .unwrap()
        .iter()
        .map(|p| (p.id, p.score.to_bits()))
        .collect()
}

// Four centered uniforms give a bell-shaped distribution. The 1021
// multiples of 1/128 are exactly representable in binary16, so generation
// needs no platform half conversion.
fn dense(seed: &mut u32) -> PoolKey {
    std::array::from_fn(|_| {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        let x = seed.to_le_bytes().map(i32::from).iter().sum::<i32>() - 510;
        if x == 0 {
            return 0;
        }
        let m = x.unsigned_abs();
        let e = m.ilog2();
        ((x < 0) as u16) << 15 | (((e + 8) << 10) | ((m << (10 - e)) & 1023)) as u16
    })
}

fn synthetic(n: usize, peaked: bool) -> (Vec<PoolKey>, Vec<Heads>) {
    let mut seed = 0xc2a78419;
    let keys = (0..n)
        .map(|i| {
            if !peaked {
                return dense(&mut seed);
            }
            // Every envelope is loose. No block may be skipped solely
            // because the extrema came from different halves of a row.
            if i % (n / 512) == 0 {
                [0x3e00; 128]
            } else {
                std::array::from_fn(|j| if i % 2 == j / 64 { 0x4000 } else { 0 })
            }
        })
        .collect();
    let q = (0..16)
        .map(|_| {
            std::array::from_fn(|_| {
                dense(&mut seed).map(|h| {
                    let x = f16_to_f32(h);
                    if peaked {
                        1. + x * 0.015625
                    } else {
                        x
                    }
                })
            })
        })
        .collect();
    (keys, q)
}

fn report(scan: &QsaSharedIndexScan, bytes: u64, n: usize, lanes: usize, label: &str) {
    let r = scan.refinement_reads();
    assert_eq!(bytes, 128 * (r.high_rows + r.low_rows));
    assert_eq!(r.seeds + r.bypassed + r.probed, r.high_rows);
    assert_eq!(r.seeds + r.bypassed + r.survivors, r.low_rows);
    assert!(r.high_rows <= n as u64);
    eprintln!(
        "B4 {}",
        serde_json::json!({
            "fixture":label,"tokens":n*4,"lanes":lanes,"key_bytes":bytes,
            "directory_bytes":r.directory_bytes,"lines64":bytes/64,"full_lines64":n*4,
            "seed_rows":r.seeds,"probed":r.probed,"survivors":r.survivors,"bypassed":r.bypassed
        })
    );
}

fn matrix(keys: &[PoolKey], q: &[Heads], label: &str) {
    let branches: Vec<_> = q
        .iter()
        .map(|h| Branch {
            query: Query::F32(h),
            suffix: &[],
            top_k: 512,
        })
        .collect();
    let mut reference = QsaSharedIndexScan::default();
    reference.scan(keys, &branches).unwrap();
    let mut control = QsaSharedIndexScan::default();
    let t5 = ExactPrefix::new(keys)
        .unwrap()
        .scan(&mut control, &branches)
        .unwrap();
    for b in 0..branches.len() {
        assert_eq!(bits(&reference, b), bits(&control, b));
    }
    let prefix = ExactPrefix::from_completed(keys.iter().copied()).unwrap();
    let mut scan = QsaSharedIndexScan::default();
    // Record cold admission separately. A diffuse first block can
    // legitimately trigger the high-union escape before k good witnesses.
    let cold = prefix.scan(&mut scan, &branches[..1]).unwrap();
    assert_eq!(bits(&reference, 0), bits(&scan, 0));
    if scan.refinement_reads().high_rows > 0 {
        report(
            &scan,
            cold.shared_bytes,
            keys.len(),
            1,
            &format!("{label}-cold"),
        );
    }
    for width in 1..=branches.len() {
        let t = prefix.scan(&mut scan, &branches[..width]).unwrap();
        for lane in 0..width {
            assert_eq!(bits(&reference, lane), bits(&scan, lane));
        }
        if std::env::var("OXE_QSA_PROGRESSIVE").as_deref() == Ok("1") {
            report(&scan, t.shared_bytes, keys.len(), width, label);
            if label == "loose" {
                assert_eq!(t5.shared_bytes, keys.len() as u64 * 256);
                assert!(t.shared_bytes * 177 <= t5.shared_bytes * 100);
            }
        }
    }
}

#[test]
fn mixed_precision_and_private_ties() {
    let (mut keys, q) = synthetic(4096, false);
    keys.push([0; 128]);
    let prefix = ExactPrefix::from_completed(keys.iter().copied()).unwrap();
    let half = [keys[0], keys[1], keys[2], keys[3]];
    let suffix = [keys[12], keys[47], [0x4800; 128]];
    let mut reference = QsaSharedIndexScan::default();
    let mut scan = QsaSharedIndexScan::default();
    for query in [
        Query::F16(&half),
        Query::F32(&q[0]),
        Query::F32(&[[0.; 128]; 4]),
        Query::F32(&[[f32::MAX; 128]; 4]),
    ] {
        let branches = [Branch {
            query,
            suffix: &suffix,
            top_k: 32,
        }];
        reference.scan(&keys, &branches).unwrap();
        prefix.scan(&mut scan, &branches).unwrap();
        assert_eq!(bits(&scan, 0), bits(&reference, 0));
    }
}

#[test]
#[ignore = "long context traffic matrix, run with key_refine.py"]
fn long_matrix() {
    for n in [16384, 65536, 262144] {
        for peaked in [true, false] {
            let (keys, q) = synthetic(n, peaked);
            matrix(&keys, &q, if peaked { "loose" } else { "dense" });
        }
    }
}

struct Fixture {
    keys: Vec<PoolKey>,
    queries: Vec<Heads>,
    width: usize,
    k: usize,
}

fn fixture() -> Fixture {
    let Some(path) = std::env::var_os("OXE_QSA_REPLAY") else {
        let (keys, queries) = synthetic(262144, false);
        return Fixture {
            keys,
            queries,
            width: 1,
            k: 512,
        };
    };
    let file = std::fs::File::open(path).unwrap();
    let len = file.metadata().unwrap().len();
    let mut reader = BufReader::new(file);
    let mut magic = [0; 8];
    reader.read_exact(&mut magic).unwrap();
    assert_eq!(&magic, b"B4QSA001");
    let [n, width, steps, k] = std::array::from_fn(|_| {
        let mut word = [0; 4];
        reader.read_exact(&mut word).unwrap();
        u32::from_le_bytes(word) as usize
    });
    assert!((1..=262144).contains(&n) && (1..=16).contains(&width));
    assert!((1..=256).contains(&steps) && (1..=512).contains(&k));
    assert_eq!(len, (24 + n * 256 + width * steps * 2048) as u64);
    let keys = (0..n)
        .map(|_| {
            let mut row = [0; 256];
            reader.read_exact(&mut row).unwrap();
            std::array::from_fn(|i| u16::from_le_bytes([row[2 * i], row[2 * i + 1]]))
        })
        .collect();
    let queries = (0..width * steps)
        .map(|_| {
            std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    let mut value = [0; 4];
                    reader.read_exact(&mut value).unwrap();
                    f32::from_le_bytes(value)
                })
            })
        })
        .collect();
    Fixture {
        keys,
        queries,
        width,
        k,
    }
}

#[test]
#[ignore = "on-device index replay, run with key_refine.py"]
fn replay() {
    assert_eq!(std::env::var("OXE_QSA_PROGRESSIVE").as_deref(), Ok("1"));
    let Fixture {
        keys,
        queries,
        width,
        k,
    } = fixture();
    let start = Instant::now();
    let plain = ExactPrefix::new(&keys).unwrap();
    let plain_setup = start.elapsed();
    let start = Instant::now();
    let split = ExactPrefix::from_completed(keys.iter().copied()).unwrap();
    let split_setup = start.elapsed();
    eprintln!(
        "setup {}",
        serde_json::json!({"t5_ns":plain_setup.as_nanos(),"split_ns":split_setup.as_nanos()})
    );
    let mut scans: [QsaSharedIndexScan; 3] = Default::default();
    let mut rng = 0x34219u32;
    for (step, heads) in queries.chunks_exact(width).enumerate() {
        let branches: Vec<_> = heads
            .iter()
            .map(|q| Branch {
                query: Query::F32(q),
                suffix: &[],
                top_k: k,
            })
            .collect();
        let mut ns = [0; 3];
        let mut bytes = [0; 3];
        // Randomize the three arms within each query, never the query order.
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        let mut order = [0, 1, 2];
        order.rotate_left((rng % 3) as usize);
        if rng >> 31 != 0 {
            order.reverse();
        }
        for i in order {
            let s = &mut scans[i];
            let start = Instant::now();
            let t = match i {
                0 => s.scan(&keys, &branches),
                1 => plain.scan(s, &branches),
                _ => split.scan(s, &branches),
            }
            .unwrap();
            ns[i] = start.elapsed().as_nanos();
            bytes[i] = t.shared_bytes;
        }
        for b in 0..width {
            assert_eq!(bits(&scans[0], b), bits(&scans[1], b));
            assert_eq!(bits(&scans[0], b), bits(&scans[2], b));
        }
        report(&scans[2], bytes[2], keys.len(), width, "replay");
        eprintln!(
            "pair {}",
            serde_json::json!({"step":step,"k":k,"order":order,"ns":ns,"key_bytes":bytes})
        );
    }
}
