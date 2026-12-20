use super::*;

// Frozen decode reference from 4e77d922.
impl Gdp {
    fn unfused(
        &mut self,
        w: &Weights,
        s: Shape,
        deltas: &[Delta],
        base: Option<&Gdp>,
        stats: &mut Stats,
    ) -> Batch {
        let start = Instant::now();
        if deltas.is_empty() {
            return vec![];
        }
        let n = deltas[0].raw.len();
        if base.is_some_and(|g| g.state.is_empty()) {
            self.conv.clear();
            self.oldest = 0;
            self.state.clear()
        }
        let base = base.filter(|g| !g.state.is_empty());
        self.conv.resize(3 * n, 0.);
        self.state.resize(s.heads * s.dk * s.dv, 0.);
        let kernel = &w.v["ssm_conv1d"];
        let source = base.unwrap_or(self);
        let history = |i: usize| {
            if i < 3 {
                &source.conv[(source.oldest + i) % 3 * n..][..n]
            } else {
                &deltas[i - 3].raw[..]
            }
        };
        let mut mixed = vec![0.; n * deltas.len()];
        mixed.par_chunks_mut(n).enumerate().for_each(|(t, row)| {
            let input = [t, t + 1, t + 2, t + 3].map(history);
            row.par_chunks_mut(512).enumerate().for_each(|(i, block)| {
                conv_reference(input.map(|r| &r[i * 512..]), &kernel[i * 2048..], block);
            });
        });
        // A speculative scratch bank may contain unrelated history. Copy
        // only surviving slots from the snapshot, preserving physical indices.
        let keep = 3.min(deltas.len());
        if let Some(g) = base {
            self.oldest = g.oldest;
            for i in keep..3 {
                let start = (g.oldest + i) % 3 * n;
                self.conv[start..][..n].copy_from_slice(&g.conv[start..][..n]);
            }
        }
        self.oldest = (self.oldest + deltas.len()) % 3;
        for (i, d) in deltas.iter().rev().take(keep).enumerate() {
            let slot = (self.oldest + 2 - i) % 3;
            self.conv[slot * n..][..n].copy_from_slice(&d.raw);
        }
        stats.gdp_conv_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        let size = s.dk * s.dv;
        let mut heads = vec![0.; s.heads * s.dv * deltas.len()];
        self.state
            .par_chunks_mut(size)
            .zip(heads.par_chunks_mut(s.dv * deltas.len()))
            .enumerate()
            .for_each(|(h, (state, output))| {
                for (t, ((delta, row), out)) in deltas
                    .iter()
                    .zip(mixed.chunks_exact(n))
                    .zip(output.chunks_exact_mut(s.dv))
                    .enumerate()
                {
                    if let Some(g) = base.filter(|_| t == 0) {
                        for (dst, src) in state.iter_mut().zip(&g.state[h * size..]) {
                            *dst = src * delta.decay[h]
                        }
                    } else {
                        for v in &mut *state {
                            *v *= delta.decay[h]
                        }
                    }
                    let (qk, val) = row.split_at(4 * s.heads * s.dk);
                    // One key or query at a time, with the original ordered dot.
                    let mut tmp = [0.; crate::NANO.dk];
                    let unit = |index: usize, dst: &mut [f32]| {
                        let x = &qk[index * s.dk..][..s.dk];
                        let r = (dot(x, x) + 1e-6).sqrt().recip();
                        for (y, &v) in dst.iter_mut().zip(x) {
                            *y = v * r;
                        }
                    };
                    let key = &mut tmp[..s.dk];
                    for i in 0..3 {
                        let j = i * s.heads + h;
                        unit(s.heads + j, key);
                        project(state, key, out);
                        for (d, v) in out.iter_mut().zip(&val[j * s.dv..]) {
                            *d = (v - *d) * delta.beta[j]
                        }
                        reflect(state, key, out);
                    }
                    unit(h, key);
                    project(state, key, out);
                    for x in out {
                        *x /= (s.dk as f32).sqrt()
                    }
                }
            });
        stats.gdp_scan_ns += start.elapsed().as_nanos();
        let mut result = vec![vec![0.; s.heads * s.dv]; deltas.len()];
        for (h, head) in heads.chunks_exact(s.dv * deltas.len()).enumerate() {
            for (dst, src) in result.iter_mut().zip(head.chunks_exact(s.dv)) {
                dst[h * s.dv..][..s.dv].copy_from_slice(src)
            }
        }
        result
    }
}

fn fixture() -> (Weights, Gdp, Vec<Delta>, Batch) {
    let s = crate::NANO;
    let n = s.heads * (4 * s.dk + 3 * s.dv);
    let mut seed = 714u32;
    let mut row = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648.
            })
            .collect::<Row>()
    };
    let mut w = Weights::default();
    w.v.insert("ssm_conv1d".into(), row(4 * n));
    w.v.insert("ssm_norm".into(), row(s.heads * s.dv));
    let base = Gdp {
        conv: row(3 * n),
        oldest: 2,
        state: row(s.heads * s.dk * s.dv),
    };
    let deltas = (0..24)
        .map(|_| {
            let mut raw = row(n);
            raw[..2].copy_from_slice(&[-0., 0.]);
            Delta {
                raw,
                decay: row(s.heads).into_iter().map(|x| 0.9 + x * 0.09).collect(),
                beta: row(3 * s.heads).into_iter().map(sig).collect(),
            }
        })
        .collect();
    let gate = (0..24).map(|_| row(s.heads * s.dv)).collect();
    (w, base, deltas, gate)
}

fn old_gate(w: &Weights, y: &mut Batch, gate: &Batch) {
    let dv = crate::NANO.dv;
    for (out, g) in y.iter_mut().zip(gate) {
        for (a, &v) in out.iter_mut().zip(g) {
            *a *= v * sig(v);
        }
        for (o, scale) in out.chunks_mut(dv).zip(w.v["ssm_norm"].chunks(dv)) {
            norm(o, scale, None);
        }
    }
}

fn same(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "word {i}");
    }
}
fn same_bank(a: &Gdp, b: &Gdp) {
    assert_eq!(a.oldest, b.oldest);
    same(&a.conv, &b.conv);
    same(&a.state, &b.state);
}

#[test]
fn decode_and_replay_bits() {
    let (w, base, deltas, gate) = fixture();
    let s = crate::NANO;
    let mut scratch = Gdp::default();
    let mut heads = Row::new();
    let mut stats = Stats::default();
    let mut seed = Gdp::default();
    for b in [24, 16, 8, 1, 6, 2, 4, 3, 5, 7] {
        let d = &deltas[..b];
        let mut reference = base.clone();
        let mut expected = reference.unfused(&w, s, d, None, &mut stats);
        old_gate(&w, &mut expected, &gate);
        for source in [None, Some(&base)] {
            if source.is_none() {
                scratch.clone_from(&base);
            } else {
                scratch.state.fill(f32::NAN);
                scratch.conv.fill(f32::NAN);
            }
            let mut y = gate[..b].to_vec();
            scratch.decode(
                &w,
                s,
                d,
                source.map(|g| (g, Some(&mut seed))),
                Some(&y),
                &mut heads,
            );
            scatter_heads(&heads, s, &mut y);
            for (out, want) in y.iter().zip(&expected) {
                same(out, want);
            }
            same_bank(&scratch, &reference);
        }
        // The session tests exercise the zero-length bank swap. Replay
        // every nonempty prefix into a bank containing rejected suffixes.
        for keep in (1..=b).rev() {
            let mut want = Gdp::default();
            let outputs = want.unfused(&w, s, &d[..keep], Some(&base), &mut stats);
            scratch.decode(&w, s, &d[..keep], Some((&base, None)), None, &mut heads);
            let mut rows = gate[..keep].to_vec();
            scatter_heads(&heads, s, &mut rows);
            for (out, expected) in rows.iter().zip(outputs) {
                same(out, &expected);
            }
            same_bank(&scratch, &want);
            if keep == 1 {
                same_bank(&seed, &want);
            } else {
                scratch.decode(&w, s, &d[1..keep], Some((&seed, None)), None, &mut heads);
                same_bank(&scratch, &want);
            }
        }
    }
    scratch.decode(
        &w,
        s,
        &deltas,
        Some((&Gdp::default(), None)),
        None,
        &mut heads,
    );
    let mut fresh = Gdp::default();
    fresh.unfused(&w, s, &deltas, None, &mut stats);
    same_bank(&scratch, &fresh);
}

#[cfg(feature = "npu-prefill")]
#[test]
fn hvx_dispatch_cpu_projection_and_speculative_path_consistency() {
    let _guard = crate::hmx::TEST_LOCK.lock().unwrap();
    let (w, base, deltas, gate) = fixture();
    let s = crate::NANO;
    let policy = crate::weights::HmxPolicy::configured();
    let list = &[(0, "attn_q", 64, 64)];
    let mut rt =
        crate::hmx::HmxRuntime::open_with_caps(true, policy, list, oxn::CAP_NEMO_GDP).unwrap();
    rt.gdp_hvx = crate::hmx::gdp::Mode::Auto;
    let slot = crate::hmx::Slot::new(rt, None, s).unwrap();
    let prefill = Stats {
        prefilling: true,
        ..Stats::default()
    };
    let mut stats = Stats::default();
    for rows in (1..=crate::hmx::MIN_ROWS).chain([512]) {
        let dispatch = |stats: &Stats| cpu_projection_gdp(&slot, 0, s, rows, stats);
        assert_eq!(
            dispatch(&prefill).is_some(),
            rows <= 16,
            "prefill rows={rows}"
        );
        assert!(dispatch(&stats).is_some(), "decode/verify rows={rows}");
    }
    let layer = cpu_projection_gdp(&slot, 0, s, 8, &stats).unwrap();
    let mut heads = Row::new();

    // P1 #1: dirty scratch must be cleared when supplied base is empty.
    let mut dirty = base.clone();
    dirty.state.fill(f32::NAN);
    dirty.conv.fill(123.0);
    dirty.oldest = 2;
    let mut fresh = Gdp::default();
    let mut y_dirty = gate[..4].to_vec();
    let mut y_fresh = gate[..4].to_vec();
    let mut seed_dirty = Gdp::default();
    let mut heads_fresh = Row::new();
    dirty
        .decode_hvx(
            &w,
            s,
            &deltas[..4],
            Some((&Gdp::default(), Some(&mut seed_dirty))),
            Some(&y_dirty),
            &mut heads,
            layer,
            &mut stats,
        )
        .unwrap();
    scatter_heads(&heads, s, &mut y_dirty);
    fresh
        .decode_hvx(
            &w,
            s,
            &deltas[..4],
            None,
            Some(&y_fresh),
            &mut heads_fresh,
            layer,
            &mut stats,
        )
        .unwrap();
    scatter_heads(&heads_fresh, s, &mut y_fresh);
    for (a, b) in y_dirty.iter().zip(&y_fresh) {
        same(a, b);
    }
    same_bank(&dirty, &fresh);

    // P1 #2: plain token-by-token decode_hvx, multi-token verify (with & without prefix1),
    // and rejected-prefix replay must execute the identical numerical path (bit-exact).
    let mut plain_states = Vec::new();
    let mut plain_outputs = Vec::new();
    let mut cur = base.clone();
    for t in 0..8 {
        let mut y = gate[t..t + 1].to_vec();
        cur.decode_hvx(
            &w,
            s,
            &deltas[t..t + 1],
            None,
            Some(&y),
            &mut heads,
            layer,
            &mut stats,
        )
        .unwrap();
        scatter_heads(&heads, s, &mut y);
        plain_outputs.push(y.pop().unwrap());
        plain_states.push(cur.clone());
    }

    let mut scratch = Gdp::default();
    let mut seed = Gdp::default();
    let plan = crate::weights::Plan {
        latin: None,
        accelerator: None,
        hmx_policy: blake3::hash(b"test"),
        mixer_tile: 1,
        hmx: None,
        fleet: false,
        checkpoint_fingerprint: [0; 32],
        fingerprint: [0; 32],
        blocks: vec![(
            crate::descriptor::Block {
                mixer: crate::descriptor::Mixer::Gdp,
                ffn: crate::descriptor::Ffn::None,
            },
            w,
        )],
        root: Weights {
            m: Default::default(),
            v: Default::default(),
            experts: Vec::new(),
        },
        bytes: 0,
        dense: crate::weights::DenseQuantMode::Bf16,
    };
    let w_ref = &plan.blocks[0].1;
    let journal: Journal = vec![deltas[..8]
        .iter()
        .map(|d| Delta {
            raw: d.raw.clone(),
            decay: d.decay.clone(),
            beta: d.beta.clone(),
        })
        .collect()];
    for b in 1..=8 {
        for capture_prefix in [false, true] {
            scratch.state.fill(f32::NAN);
            scratch.conv.fill(f32::NAN);
            scratch.oldest = 2;
            seed = Gdp::default();
            let mut y = gate[..b].to_vec();
            let src = Some((&base, capture_prefix.then_some(&mut seed)));
            scratch
                .decode_hvx(
                    w_ref,
                    s,
                    &deltas[..b],
                    src,
                    Some(&y),
                    &mut heads,
                    layer,
                    &mut stats,
                )
                .unwrap();
            scatter_heads(&heads, s, &mut y);
            for (out, want) in y.iter().zip(&plain_outputs[..b]) {
                same(out, want);
            }
            same_bank(&scratch, &plain_states[b - 1]);
            if capture_prefix {
                same_bank(&seed, &plain_states[0]);
            }
        }
        // Replay from base (0..b) and from captured prefix1 (1..b).
        let mut r_gdp = vec![Gdp::default()];
        replay(
            &plan,
            s,
            &mut r_gdp,
            std::slice::from_ref(&base),
            &journal,
            &mut GdpScratch::default(),
            0..b,
            Some(&slot),
            &mut stats,
        )
        .unwrap();
        same_bank(&r_gdp[0], &plain_states[b - 1]);
        if b > 1 {
            replay(
                &plan,
                s,
                &mut r_gdp,
                std::slice::from_ref(&seed),
                &journal,
                &mut GdpScratch::default(),
                1..b,
                Some(&slot),
                &mut stats,
            )
            .unwrap();
            same_bank(&r_gdp[0], &plain_states[b - 1]);
        }
    }
}

#[test]
#[ignore = "native release microbenchmark"]
fn bench_decode_32_layers() {
    use std::hint::black_box;
    let (w, base, deltas, gate) = fixture();
    let s = crate::NANO;
    for b in [1, 4, 8] {
        let mut banks = [vec![base.clone(); 32], vec![base.clone(); 32]];
        let mut heads = Row::new();
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..35 {
            for i in [round % 2, 1 - round % 2] {
                let mut y = gate[..b].to_vec();
                let start = Instant::now();
                for bank in &mut banks[i] {
                    if i == 0 {
                        let mut out =
                            bank.unfused(&w, s, &deltas[..b], None, &mut Stats::default());
                        old_gate(&w, &mut out, &gate);
                        black_box(out);
                    } else {
                        bank.decode(&w, s, &deltas[..b], None, Some(&gate), &mut heads);
                        scatter_heads(&heads, s, &mut y);
                        black_box(&y);
                    }
                }
                let ms = start.elapsed().as_secs_f64() * 1000.;
                if round >= 4 {
                    times[i].push(ms);
                }
            }
        }
        for (a, b) in banks[0].iter().zip(&banks[1]) {
            same_bank(a, b);
        }
        let [before, after] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        });
        eprintln!(
            "B={b} before={before:.6} ms after={after:.6} ms speedup={:.4}x",
            before / after
        );
    }
}

#[test]
fn recycled_journal_bits() {
    let (mut w, _, deltas, _) = fixture();
    let s = crate::NANO;
    let q = s.heads * s.dk;
    w.v.insert("ssm_dt.bias".into(), vec![-0.94; s.heads]);
    w.v.insert("ssm_a".into(), vec![-0.25; s.heads]);
    let mut journal = Vec::new();
    let [mut qb, mut kb, mut vb] = [Buffers::default(), Buffers::default(), Buffers::default()];
    for b in [24, 16, 8, 1, 2, 3, 4, 6, 8] {
        let mut inputs: [Batch; 5] = Default::default();
        for d in &deltas[..b] {
            let [queries, keys, values, a, beta] = &mut inputs;
            for (dst, buf, src) in [
                (queries, &mut qb, &d.raw[..q]),
                (keys, &mut kb, &d.raw[q..4 * q]),
                (values, &mut vb, &d.raw[4 * q..]),
            ] {
                let mut row = buf.output(1, src.len());
                row.copy_from_slice(src);
                dst.push(row);
            }
            a.push(d.decay.clone());
            beta.push(d.beta.clone());
        }
        append_deltas(&w, &mut journal, inputs, &mut kb, &mut vb);
        assert_eq!(journal.len(), b);
        for (entry, d) in journal.drain(..).zip(&deltas) {
            same(&entry.raw, &d.raw);
            for (&v, &a) in entry.decay.iter().zip(&d.decay) {
                let t = a - 0.94;
                let expected = ((t.max(0.) + (-t.abs()).exp().ln_1p()) * -0.25).exp();
                assert_eq!(v.to_bits(), expected.to_bits());
            }
            for (&v, &b) in entry.beta.iter().zip(&d.beta) {
                assert_eq!(v.to_bits(), sig(b).to_bits());
            }
            qb.recycle(entry.raw);
        }
    }
}

#[test]
fn contiguous_worker_ownership() {
    for workers in [3, 5, 12] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let mut state = [0.; 24];
                let mut output = [0.; 24];
                for _ in 0..32 {
                    static_heads(
                        &mut state,
                        &mut output,
                        24,
                        [],
                        None,
                        |h, state, output, _, _| {
                            let worker = rayon::current_thread_index().unwrap();
                            assert!(
                                (worker * 24 / workers..(worker + 1) * 24 / workers).contains(&h)
                            );
                            state[0] += 1.;
                            output[0] = h as f32;
                        },
                    );
                }
                assert_eq!(state, [32.; 24]);
                assert_eq!(output, std::array::from_fn(|i| i as f32));
            });
    }
}
