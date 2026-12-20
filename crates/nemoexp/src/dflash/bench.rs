//! Forward-only fixture. No target, selector, KV history or file I/O in the timed region.
use super::*;
use crate::q5;
use std::{hint::black_box, time::Instant};

fn synthetic(g: Geometry, had: bool) -> Draft {
    let d = g.d;
    let matrix = |r, c| {
        let mut bytes = vec![0u8; 2 * r * c];
        bytes.par_chunks_mut(8192).enumerate().for_each(|(i, dst)| {
            let mut seed = i as u32 + 73;
            for v in dst.as_chunks_mut::<2>().0 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = half::bf16::from_f32(((seed >> 24) as f32 - 128.) / 8192.).to_le_bytes();
            }
        });
        Projection::pack(&bytes, r, c, had).unwrap()
    };
    let conv = || Conv {
        base: (0..8 * d)
            .map(|i| if (i / d).is_multiple_of(4) { 1. } else { 0.01 })
            .collect(),
        proj: matrix(d / 2, d),
        norm: vec![1.; d],
    };
    let layers = (0..5)
        .map(|_| Layer {
            att: conv(),
            mlp: conv(),
            q: matrix(d, d),
            k: matrix(g.kv, d),
            v: matrix(g.kv, d),
            o: matrix(d, d),
            qn: vec![1.; g.hd],
            kn: vec![1.; g.hd],
            gate: matrix(4 * d, d),
            up: matrix(4 * d, d),
            down: matrix(d, 4 * d),
            keys: vec![],
            values: vec![],
        })
        .collect();
    let empty = || Matrix(Default::default(), 0);
    Draft {
        g,
        layers,
        tree: false,
        charge: 0,
        norm: vec![1.; d],
        hidden_norm: vec![],
        fc: empty(),
        selector: empty(),
        pred: empty(),
        succ: empty(),
        work: Workspace::new(),
        input: vec![],
        mask_row: vec![],
        control: Depth::default(),
        vocab: g.vocab,
    }
}

fn median(n: usize, mut run: impl FnMut()) {
    run();
    let mut times: Vec<_> = (0..n)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64() * 1000.
        })
        .collect();
    times.sort_by(f64::total_cmp);
    eprintln!("{:.4} ms (median of {n})", times[n / 2]);
}

fn measure(s: Shape, n: usize) {
    let g = Geometry::new(s);
    let input: Batch = (0..BLOCK)
        .map(|i| {
            (0..g.d)
                .map(|j| ((j * 13 + i.min(1)) % 31) as f32 / 16. - 1.)
                .collect()
        })
        .collect();
    eprintln!(
        "d={} layers=5 workers={}",
        g.d,
        rayon::current_num_threads()
    );
    for had in [false, true] {
        let mut draft = synthetic(g, had);
        for depth in if had { &[3][..] } else { &[15, 3][..] } {
            eprint!("forward had={had} depth={depth} ");
            median(n, || {
                let mut h = input.clone();
                draft.forward(&mut h, *depth);
                black_box(h);
            });
        }
    }
    let stride = g.d / 32 * q5::BYTES;
    let mut head = vec![0; stride * g.vocab];
    head.par_chunks_mut(stride).enumerate().for_each_init(
        || vec![0.; g.d],
        |row, (i, dst)| {
            for (j, x) in row.iter_mut().enumerate() {
                *x = ((j * 19 + i) % 127) as f32 / 4096. - 0.015;
            }
            q5::pack_row(row, dst).unwrap();
        },
    );
    q5::interleave(&mut head, g.d);
    let mut buffers = crate::weights::Buffers::default();
    for (b, rows) in [(15, g.vocab), (3, g.vocab), (3, g.vocab / 4)] {
        eprint!("Q5 head depth={b} rows={rows} ");
        median(n, || {
            let out = q4::project::<true>(&q8::Shared::new(&input[..b]), &head, rows, &mut buffers);
            for row in black_box(out) {
                buffers.recycle(row);
            }
        });
    }
}

#[test]
#[ignore = "manual CPU timing"]
fn bench_mini() {
    measure(
        Shape {
            d: 32,
            vocab: 16,
            ..crate::NANO
        },
        31,
    )
}
#[test]
#[ignore = "manual CPU timing, requires 2 GiB free"]
fn bench_full() {
    measure(crate::NANO, 5)
}
