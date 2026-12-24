use oxe_silicon_abi::engine::{Layer, Team};
use std::time::{Duration, Instant};
fn fixture(m: usize, k: usize, n: usize) -> Vec<f32> {
    (0..(2 * m * k + k + n * k + 3 * m * n))
        .map(|i| ((i * 31 % 127) as f32 - 63.) / 49.)
        .collect()
}
#[test]
fn differential() {
    for workers in [1, 3, 8] {
        let mut team = Team::new(workers).unwrap();
        for m in [1, 4, 8, 16] {
            let (k, n) = (37, 46);
            let p = Layer {
                rows: m as u32,
                k: k as u32,
                n: n as u32,
                cluster: 3,
            };
            let mut buf = fixture(m, k, n);
            let mut expected = Vec::new();
            let (x, rest) = buf.split_at(m * k);
            let (scale, rest) = rest.split_at(k);
            let (matrix, rest) = rest.split_at(k * n);
            let (rot, res) = rest.split_at(m * n);
            for (r, row) in x.chunks_exact(k).enumerate() {
                let inv = 1. / (row.iter().fold(0., |s, x| s + x * x) / k as f32 + 1e-5).sqrt();
                let dot = |w: &[f32]| (0..k).fold(0., |s, i| s + (row[i] * inv * scale[i]) * w[i]);
                for (j, pair) in matrix.chunks_exact(2 * k).enumerate() {
                    let i = r * n + 2 * j;
                    let (a, b) = (dot(pair), dot(&pair[k..]));
                    expected.extend([
                        a * rot[i] - b * rot[i + 1] + res[i],
                        a * rot[i + 1] + b * rot[i] + res[i + 1],
                    ]);
                }
            }
            let len = buf.len();
            assert!(team.layer(&p, &mut buf[..len - 1]).is_err());
            for bad in [
                Layer { rows: 17, ..p },
                Layer { n: 3, ..p },
                Layer { k: u32::MAX, ..p },
                Layer { cluster: 0, ..p },
            ] {
                assert!(team.layer(&bad, &mut buf).is_err());
            }
            for _ in 0..25 {
                team.layer(&p, &mut buf).unwrap();
            }
            for (x, y) in buf[len - m * n..].iter().zip(expected) {
                assert_eq!(x.to_bits(), y.to_bits())
            }
        }
    }
}
#[test]
#[ignore = "release dispatch microbenchmark"]
fn dispatch() {
    let ids = sched::online_allowed_cpus();
    let cpus = &ids[..2];
    let mut team = Team::new(2).unwrap();
    let mut data = fixture(1, 1, 2);
    let p = Layer {
        rows: 1,
        k: 1,
        n: 2,
        cluster: 2,
    };
    let measure = |mut f: Box<dyn FnMut() + '_>| {
        for _ in 0..500 {
            f()
        }
        let mut samples = [0; 9];
        for v in &mut samples {
            let now = Instant::now();
            for _ in 0..10000 {
                f()
            }
            *v = now.elapsed().as_nanos() / 10000;
        }
        samples.sort();
        samples[4]
    };
    let native = measure(Box::new(|| team.layer(&p, &mut data).unwrap()));
    drop(team);
    let pool = sched::Pool::new(cpus, Duration::from_millis(1)).unwrap();
    let rust = measure(Box::new(|| pool.run(|ctx| ctx.barrier())));
    println!(
        "two workers median ns per tiny layer C={native} Rust pool empty dispatch + barrier={rust}"
    );
}
