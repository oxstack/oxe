//! Synthetic AArch64 packed-head and resident expert traffic replay.
use kernels_sys::{
    forest::priced_width, gemv, gemv_lanes_top1, quantize_act, repack, witness::reachable, QType,
};
use std::time::Instant;

const K: usize = 2048;
fn random(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed >> 8
}

fn packed(q: QType, rows: usize) -> Vec<u8> {
    let mut seed = 71;
    let mut raw = vec![0; q.row_bytes(K) * rows];
    for b in raw.chunks_exact_mut(q.row_bytes(256)) {
        for byte in b.iter_mut() {
            *byte = random(&mut seed) as u8;
        }
        if q == QType::Q6K {
            b[208..].copy_from_slice(&[0, 24]);
        } else {
            b[..4].copy_from_slice(&[0, 24, 0, 24]);
        }
    }
    let mut out = vec![0; raw.len()];
    repack(q, &raw, &mut out, rows, K);
    out
}

fn head(q: QType, rows: usize) {
    let weights = packed(q, rows);
    let rb = q.row_bytes(K);
    let mut seed = 23;
    let mut acts = vec![vec![0; q.act().bytes(K)]; 8];
    for a in &mut acts {
        let x: Vec<_> = (0..K)
            .map(|_| random(&mut seed) as f32 / 8388608. - 1.)
            .collect();
        quantize_act(q.act(), &x, a);
    }
    let sweep = |n: usize| {
        std::thread::scope(|s| {
            let mut tasks = Vec::new();
            for (i, w) in weights.chunks_exact(weights.len() / 8).enumerate() {
                let a = &acts[..n];
                tasks.push(s.spawn(move || {
                    let mut hits = vec![(0, 0.); n];
                    let refs: Vec<_> = a.iter().map(Vec::as_slice).collect();
                    assert!(gemv_lanes_top1(
                        q,
                        K,
                        w,
                        &refs,
                        &mut vec![0.; 256 * n],
                        &mut hits
                    ));
                    for h in &mut hits {
                        h.0 += i * rows / 8;
                    }
                    hits
                }));
            }
            let mut best = vec![(0, f32::NEG_INFINITY); n];
            for task in tasks {
                for (dst, h) in best.iter_mut().zip(task.join().unwrap()) {
                    if h.1 > dst.1 {
                        *dst = h;
                    }
                }
            }
            best
        })
    };
    let winners = sweep(8);
    let mut tokens = [0; 8];
    for i in 1..8 {
        tokens[i] = winners[i - 1].0 as u32;
    }
    let mut times = [0.; 9];
    let mut reads = [0; 9];
    for cycle in 0..5 {
        for j in 0..9 {
            let case = (cycle * 5 + j) % 9;
            let mut draft = tokens;
            if (1..8).contains(&case) {
                draft[case] ^= 1;
            }
            let start = Instant::now();
            let n = if case == 0 {
                8
            } else {
                let live = reachable(&draft, None, |p, b| {
                    let mut out = [0.; 8];
                    gemv(q, K, &mut out, &weights[b * rb..], &acts[p]);
                    reads[case] += 8 * rb;
                    out
                });
                live.count_ones() as usize
            };
            assert_eq!(n, if case == 0 { 8 } else { case });
            let got = sweep(n);
            times[case] += start.elapsed().as_secs_f64() * 200.;
            assert_eq!(got, winners[..n]);
        }
    }
    println!(
        "{q:?} rows {rows} bytes {} baseline,1..7,hit ms {times:.3?}",
        weights.len()
    );
    for rate in [0.2, 0.5, 0.8] {
        let ms = times[8] * (1. - rate) + times[1..8].iter().sum::<f64>() * rate / 7.;
        let extra = (reads[8] as f64 * (1. - rate)
            + reads[1..8].iter().sum::<usize>() as f64 * rate / 7.)
            / 5.;
        println!(
            "reject {rate} ms {ms:.3} extra probe bytes {extra:.0} logical bytes saved {:.0}",
            4. * rate * weights.len() as f64 - extra
        );
    }
}

fn routes(total: usize, k: usize) {
    let mut seed = 21;
    let weights = packed(QType::Q4K, total * 512);
    let mut x = vec![0; QType::Q4K.act().bytes(K)];
    quantize_act(QType::Q4K.act(), &[0.125; K], &mut x);
    let mut counts = [0; 2];
    let mut ms = [0.; 2];
    let mut commits = [0usize; 2];
    let mut width = 16;
    let mut draws = 99;
    let s: [f32; 16] = std::array::from_fn(|i| 0.75f32.powi(i as i32));
    for layer in 0..32 {
        let mut ids = [[0; 16]; 16];
        for row in &mut ids {
            for j in 0..k {
                loop {
                    let e = (random(&mut seed) as usize % total) as i32;
                    if !row[..j].contains(&e) {
                        row[j] = e;
                        break;
                    }
                }
            }
        }
        for m in [layer % 2, 1 - layer % 2] {
            let start = Instant::now();
            let active = if m == 0 {
                16
            } else {
                width = priced_width(&s[..width], |i| ids[i][..k].iter().copied(), |_| true).max(2);
                width
            };
            let mut seen = [false; 256];
            for row in &ids[..active] {
                for &e in &row[..k] {
                    let e = e as usize;
                    if !seen[e] {
                        seen[e] = true;
                        counts[m] += 1;
                        let mut y = [0.; 512];
                        gemv(
                            QType::Q4K,
                            K,
                            &mut y,
                            &weights[e * (weights.len() / total)..],
                            &x,
                        );
                        std::hint::black_box(y);
                    }
                }
            }
            ms[m] += start.elapsed().as_secs_f64() * 1000.;
        }
    }
    // Replay the same first-miss samples for both widths. The expert
    // footprint above covers a 32-layer batch, not a single layer.
    for _ in 0..10000 {
        let accepted = (1..16)
            .take_while(|_| random(&mut draws) < (3 << 22))
            .count();
        commits[0] += 1 + accepted;
        commits[1] += width.min(1 + accepted);
    }
    println!("priced final width {width}");
    for i in 0..2 {
        println!(
            "{k}/{total} priced {i} experts {} ms {:.3} simulated tokens/GiB {:.3}",
            counts[i],
            ms[i],
            commits[i] as f64 / 10000. * 1073741824. / (counts[i] * weights.len() / total) as f64
        );
    }
}
fn main() {
    head(QType::Q6K, 130560);
    head(QType::Q6K, 248320);
    head(QType::Q4K, 151936);
    routes(160, 16);
    routes(256, 8);
}
