use super::*;
use crate::fitq_experts::{quiet_pool, CpuTeam};

fn sample(i: usize) -> f32 {
    let bits = (i as u32)
        .wrapping_mul(0xdea56789)
        .rotate_left(13)
        .wrapping_mul(4387);
    bits as f32 * 4e-10 - 0.9
}

fn keys(n: usize) -> Vec<[f16; 128]> {
    (0..n)
        .map(|i| std::array::from_fn(|j| f16::from_f32(sample(i * 128 + j))))
        .collect()
}

fn scalar_pick(pick: &mut Selection, pos: usize, proj: &mut [f32], keys: &[[f16; 128]]) {
    let keys = &keys[..(pos + 1) / 4];
    pick.ids.clear();
    if keys.len() <= 512 {
        pick.ids.extend(0..=pos);
        return;
    }
    for q in proj.as_chunks_mut::<128>().0 {
        rms(q, &[1.; 128]);
        rope(q, pos);
    }
    let scored = &mut pick.scored;
    scored.clear();
    for (id, pool) in keys.iter().enumerate() {
        let key = pool.map(f16::to_f32);
        let score = proj
            .as_chunks::<128>()
            .0
            .iter()
            .map(|q| dot(q, &key).max(0.) / 128f32.sqrt())
            .sum();
        scored.push((id, score));
    }
    scored.select_nth_unstable_by(512, |(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
    scored.truncate(512);
    scored.sort_unstable_by_key(|&(i, _)| i);
    pick.ids.extend(
        scored
            .iter()
            .flat_map(|&(i, _)| 4 * i..4 * i + 4)
            .chain(4 * keys.len()..=pos),
    );
}

fn block(i: usize) -> Block {
    Block {
        k: std::array::from_fn(|j| std::array::from_fn(|l| sample(i * 1024 + 4 * j + l))),
        v: std::array::from_fn(|l| std::array::from_fn(|j| sample(i * 1024 + 256 * l + j + 77))),
    }
}

#[test]
fn causal_pool_and_gqa_parity() {
    let keys = keys(1030);
    let blocks: Vec<_> = (0..keys.len()).map(block).collect();
    let q: [[f32; 4]; 128] = std::array::from_fn(|j| std::array::from_fn(|h| sample(128 * h + j)));
    for key in &keys {
        let expected: [f32; 4] = std::array::from_fn(|h| {
            let query: [f32; 128] = std::array::from_fn(|j| q[j][h]);
            dot(&query, &key.map(f16::to_f32))
        });
        assert_eq!(
            pool_dots(&q, key).map(f32::to_bits),
            expected.map(f32::to_bits)
        );
    }
    for first in [16, 256, 2052, 4096] {
        for tokens in [1, 2, 4, 8, 16] {
            let mut a = Selection::default();
            let mut b = Selection::default();
            for pos in first..first + tokens {
                let mut proj: [f32; 512] = std::array::from_fn(|i| sample(i + pos));
                scalar_pick(&mut a, pos, &mut proj.clone(), &keys);
                b.select(pos, &mut proj, &keys, &[1.; 128], None).unwrap();
                assert_eq!(a.ids, b.ids);
                assert_eq!(a.scored, b.scored);
                let query: [f32; 2048] = std::array::from_fn(|i| sample(i + pos));
                let mut want = [0.; 1024];
                let mut got = [0.; 1024];
                attention::<false>(&query, &mut want, &a.ids, &blocks, true, 1).unwrap();
                attend(&query, &mut got, &b.ids, &blocks, true, 1).unwrap();
                assert_eq!(want.map(f32::to_bits), got.map(f32::to_bits));
            }
        }
    }
}

#[test]
#[ignore = "physical ABBA, release only"]
fn qsa_abba() {
    let pool = quiet_pool(6).unwrap();
    let team = CpuTeam::for_test(&pool);
    let keys = keys(1030);
    let mut pick = Selection::default();
    for parallel_scores in [false, true] {
        abba(
            if parallel_scores {
                "pool parallel"
            } else {
                "pool SIMD"
            },
            50,
            |b| {
                let mut proj = std::array::from_fn::<_, 512, _>(sample);
                if b || parallel_scores {
                    pick.select(
                        4096,
                        &mut proj,
                        &keys,
                        &[1.; 128],
                        (b && parallel_scores).then_some(&team),
                    )
                    .unwrap();
                } else {
                    scalar_pick(&mut pick, 4096, &mut proj, &keys);
                }
                std::hint::black_box(&pick);
            },
        );
    }
    let cells: Vec<_> = (0..8200)
        .map(|i| {
            Cell::pack(
                &std::array::from_fn(|j| sample(i * 256 + j)),
                &std::array::from_fn(|j| sample(i * 256 + j + 77)),
            )
            .unwrap()
        })
        .collect();
    for (t, isolate_width) in [(1, true), (1, false), (4, false)] {
        let mut picks: Vec<_> = (0..t).map(|_| Selection::default()).collect();
        let mut blocks: Vec<_> = (0..t * 513 * 2).map(block).collect();
        let q: Vec<_> = (0..8192 * t).map(sample).collect();
        let mut out = vec![0.; 4096 * t];
        let mut reference = None;
        abba(&format!("QSA T={t} width only={isolate_width}"), 5, |b| {
            parallel(Some(&team), &mut picks, 1, |off, part| {
                for (i, p) in part.iter_mut().enumerate() {
                    let pos = 4096 + off + i;
                    let mut proj: [f32; 512] = std::array::from_fn(|j| sample(j + pos));
                    if b || isolate_width {
                        p.select(pos, &mut proj, &keys, &[1.; 128], (t == 1).then_some(&team))?;
                    } else {
                        scalar_pick(p, pos, &mut proj, &keys);
                    }
                }
                Ok(())
            })
            .unwrap();
            parallel(Some(&team), &mut blocks, 8, |off, part| {
                for (i, block) in part.iter_mut().enumerate() {
                    let r = off + i;
                    if let Some(id) = picks[r / 1026].ids.get(r / 2 % 513 * 4) {
                        if b || isolate_width {
                            block.read(&cells, 2, 2 * id + r % 2)?;
                        } else {
                            block.read_rows(&cells, 2, 2 * id + r % 2)?;
                        }
                    }
                }
                Ok(())
            })
            .unwrap();
            let width = if b || t > 1 { 4 } else { 1 };
            parallel(Some(&team), &mut out, width * 256, |off, part| {
                for (i, y) in part.chunks_exact_mut(width * 256).enumerate() {
                    let h = off / 256 + i * width;
                    attend(
                        &q[h * 512..][..width * 512],
                        y,
                        &picks[h / 16].ids,
                        &blocks[h / 16 * 1026 + h % 16 / 8..],
                        false,
                        2,
                    )?;
                }
                Ok(())
            })
            .unwrap();
            assert_eq!(reference.get_or_insert_with(|| out.clone()), &out);
        });
    }
}
fn abba(name: &str, n: usize, mut run: impl FnMut(bool)) {
    use std::time::Instant;
    let mut pairs = [Vec::new(), Vec::new()];
    for round in 0..6 {
        for b in [false, true, true, false] {
            let t = Instant::now();
            for _ in 0..n {
                run(b)
            }
            let ns = t.elapsed().as_nanos() / n as u128;
            if round > 0 {
                pairs[b as usize].push(ns);
            }
        }
    }
    let [a, b] = pairs.map(|mut x| {
        x.sort();
        (x[4] + x[5]) / 2
    });
    eprintln!("{name} ns A={a} B={b} ratio={:.3}", b as f64 / a as f64);
}

#[test]
fn direct_blocks_match_production_dequant() {
    let cells: Vec<_> = (0..33)
        .map(|i| {
            Cell::pack(
                &std::array::from_fn(|j| sample(i * 256 + j) * i as f32),
                &std::array::from_fn(|j| sample(i * 256 + j + 77) * i as f32),
            )
            .unwrap()
        })
        .collect();
    for base in 0..cells.len() {
        let (mut a, mut b) = (block(0), block(0));
        a.read_rows(&cells, 2, base).unwrap();
        b.read(&cells, 2, base).unwrap();
        assert_eq!(
            a.k.map(|row| row.map(f32::to_bits)),
            b.k.map(|row| row.map(f32::to_bits))
        );
        assert_eq!(
            a.v.map(|row| row.map(f32::to_bits)),
            b.v.map(|row| row.map(f32::to_bits))
        );
    }
}
