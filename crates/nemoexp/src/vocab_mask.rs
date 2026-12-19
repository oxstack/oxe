//! Shared conservative classifier and original-ID mapping.
pub use tokenizer::latin::*;

#[cfg(test)]
mod scoring {
    use super::*;
    use crate::weights::{bench_decay, Buffers, Matrix, MatrixPolicy};
    use std::{hint::black_box, time::Instant};

    fn matrix(format: &str, rows: usize, cols: usize, map: Option<&CompactVocab>) -> Matrix {
        let mut m = bench_decay(rows, cols);
        for (i, pair) in m.data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            pair[0] = i.wrapping_mul(73).rotate_right(5) as u8;
            pair[1] = if i % 13 < 6 { 0xbb } else { 0x3b };
        }
        if let Some(map) = map {
            map.compact(&mut m.data).unwrap();
            m.rows = map.ids().len().next_multiple_of(4);
        }
        match format {
            "Q8" => {
                m.packed = crate::q8::pack(&m.data, cols).unwrap();
                m.data = vec![];
                m.policy = MatrixPolicy::PeakQ8;
            }
            "Q5" | "Q4" => {
                let q5 = format == "Q5";
                let stride = cols / 32
                    * if q5 {
                        crate::q5::BYTES
                    } else {
                        crate::q4::BYTES
                    };
                let mut data = vec![0; stride * m.rows];
                let mut row = vec![0.; cols];
                for (i, dst) in data.chunks_exact_mut(stride).enumerate() {
                    m.row(i, &mut row);
                    if q5 {
                        crate::q5::pack_row(&mut row, dst)
                    } else {
                        crate::q4::pack_row(&mut row, dst)
                    }
                    .unwrap();
                }
                if q5 {
                    crate::q5::interleave(&mut data, cols);
                    m.policy = MatrixPolicy::Q5Had;
                } else {
                    crate::q4::interleave(&mut data, cols);
                    m.policy = MatrixPolicy::Rotated;
                }
                m.data = data;
            }
            _ => {}
        }
        m
    }
    fn compare(format: &str, classes: &[Class], cols: usize, width: usize, bench: bool) {
        let rows = classes.len();
        let map = CompactVocab::new(classes).unwrap();
        let heads = [
            matrix(format, rows, cols, None),
            matrix(format, rows, cols, Some(&map)),
        ];
        let x: Vec<Vec<_>> = (0..width)
            .map(|j| {
                (0..cols)
                    .map(|i| ((i + j) % 113) as f32 / 113. - 0.5)
                    .collect()
            })
            .collect();
        let mut buffers = Buffers::default();
        let mut run = |k: usize| {
            let head = &heads[k];
            let mut y = head.project(&crate::q8::Shared::new(&x), head.rows, &mut buffers);
            if k == 1 {
                for row in &mut y {
                    map.scatter(row, rows);
                }
            }
            y
        };
        let expected = run(0);
        let actual = run(1);
        for (a, b) in actual.iter().zip(expected) {
            for (i, c) in classes.iter().enumerate() {
                let want = if c.skip() { f32::NEG_INFINITY } else { b[i] };
                assert_eq!(a[i].to_bits(), want.to_bits(), "{format} row {i}");
            }
        }
        if !bench {
            return;
        }
        let mut times = [vec![], vec![]];
        for round in 0..11 {
            for j in 0..2 {
                let k = (round + j) % 2;
                let start = Instant::now();
                black_box(run(k));
                times[k].push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        let [full, trim] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[5]
        });
        println!(
            "{format} rows={rows} kept={} full={full:.4}ms active={trim:.4}ms speedup={:.4}x",
            map.ids().len(),
            full / trim
        );
    }
    #[test]
    fn interleaved_kept_logits_are_bit_identical() {
        for keep in [2, 3] {
            let classes: Vec<_> = (0..68)
                .map(|i| {
                    let token = if i % 4 < keep {
                        ["æøåÆØÅ", "fn()", "<0xFF>", "中", "äö", "🙂", "≤"][i % 7]
                    } else {
                        ["中国", "العربية"][i % 2]
                    };
                    classify(token.as_bytes(), token == "中")
                })
                .collect();
            assert_eq!(CompactVocab::new(&classes).unwrap().ids().len(), keep * 17);
            for format in ["Q4", "Q5", "Q8", "BF16"] {
                for width in [1, 3, 4, 8] {
                    compare(format, &classes, 256, width, false);
                }
            }
        }
    }
    #[test]
    #[ignore = "full-size synthetic CPU heads"]
    fn bench_latin_head() {
        for (rows, cols, drop) in [(262144u64, 3072, 47500), (248320, 2048, 86912)] {
            let classes: Vec<_> = (0..rows)
                .map(|i| {
                    if (i + 1) * drop / rows != i * drop / rows {
                        Class::Cjk
                    } else {
                        Class::Latin
                    }
                })
                .collect();
            compare("Q5", &classes, cols, 1, true);
        }
    }
}
