//! Dense F16 COW decode. Partition keys by position and transposed values
//! by channel so every prefix row has exactly one owner across the pool.
use super::*;
use crate::cohort_kv::tile;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Auto { elite: bool },
    On,
}

impl Mode {
    pub(super) fn from_env(d: &ModelDesc) -> Self {
        let raw = std::env::var("OXE_COHORT_KV")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase());
        match raw.as_deref() {
            Some("1") => Self::On,
            Some("auto") | None
                if cfg!(target_os = "linux")
                    && d.arch == "minicpm5_moe"
                    && (d.n_head, d.n_head_kv, d.head_dim, d.n_layer, d.n_embd)
                        == (32, 2, 128, 28, 2048) =>
            {
                std::fs::read("/proc/device-tree/compatible")
                    .map_or(Self::Off, |dt| Self::automatic(&dt))
            }
            _ => Self::Off,
        }
    }
    fn automatic(dt: &[u8]) -> Self {
        for id in dt.split(|&b| b == 0) {
            match id {
                b"qcom,x1p42100" => return Self::Auto { elite: false },
                b"qcom,x1e80100" => return Self::Auto { elite: true },
                _ => {}
            }
        }
        Self::Off
    }
    pub(super) fn auto_team(self, threads: usize) -> bool {
        matches!(
            (self, threads),
            (Self::Auto { .. }, 8) | (Self::Auto { elite: true }, 12)
        )
    }
}

// Lane zero stages complete keys in n_ctx elements. At least one must fit
// so the key scan always advances, even without context padding.
pub(super) fn supports_head(n_ctx: usize, hd: usize) -> bool {
    matches!(hd, 64 | 128 | 256) && n_ctx >= hd
}

// The measured envelope is one decode token per continuation. Keep ragged
// verification, mixed images and long tails opt-in until timed separately.
pub(super) fn measured_shape(g: &Group, seqs: &[MultiSlotSeqMeta]) -> bool {
    matches!(seqs.len(), 2 | 4 | 8)
        && g.members.count_ones() as usize == seqs.len()
        && (512..=2048).contains(&g.shared)
        && seqs
            .iter()
            .all(|s| s.lane_end - s.lane_start == 1 && s.kv.pos0 <= g.shared + 128)
}

/// An image can have non-adjacent users after admission and cancellation.
/// A singleton still runs its own dense scan, with no shared rows.
#[derive(Clone, Copy, Default)]
pub(super) struct Group {
    pub(super) shared: usize,
    members: u32,
}

impl Group {
    fn slots(&self) -> impl Iterator<Item = usize> {
        let mut bits = self.members;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(i)
        })
    }
}

pub(super) fn group_by_image(
    primary: &ForkRange,
    seqs: &[MultiSlotSeq<'_>],
) -> [Group; MAX_BATCH_SLOTS] {
    let mut groups = [Group::default(); MAX_BATCH_SLOTS];
    let range = |i: usize| seqs[i].slot.as_deref().map_or(primary, |s| &s.fork_range);
    let mut used = 0u32;
    for (i, g) in groups.iter_mut().enumerate().take(seqs.len()) {
        if used & (1 << i) != 0 {
            continue;
        }
        g.members = 1 << i;
        let mut shared = usize::MAX;
        for j in i + 1..seqs.len() {
            let n = range(i).common(range(j));
            if n > 0 {
                shared = shared.min(n);
                g.members |= 1 << j;
            }
        }
        if g.members.count_ones() > 1 {
            g.shared = shared;
        }
        used |= g.members;
    }
    groups
}

impl Engine<'_> {
    #[expect(clippy::needless_range_loop)]
    pub(super) fn cohort_attention(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        heads: Range<usize>,
        split: bool,
        ms: &MultiSlotRun,
    ) {
        let d = &self.plan.desc;
        let (hd, nkv) = (d.head_dim, d.n_head_kv);
        let group = d.n_head / nkv;
        let ai = self.att_index[l];
        let seqs = &ms.seqs[..ms.n_seqs];
        let nl = seqs.last().unwrap().lane_end;
        let (tid, nth) = (ctx.tid, ctx.nthreads);
        let part = |n: usize| n * tid / nth..n * (tid + 1) / nth;
        let groups = || {
            ms.cohorts[..ms.n_seqs]
                .iter()
                .enumerate()
                .filter(|(_, g)| g.members != 0)
        };
        let dims = part(nkv * hd);
        let cols = part(nl * d.n_head);
        for s in seqs {
            self.write_k_kv(
                &mut tss[s.lane_start..s.lane_end],
                l,
                s.kv.pos0,
                heads.clone(),
                s.lane_start,
                &s.kv,
            );
        }
        if split {
            for (ln, ts) in tss.iter().enumerate().take(nl) {
                for h in heads.clone() {
                    let c = self.acol(h, ln) * hd;
                    // SAFETY: only this head's owner packs its Q before the barrier.
                    unsafe {
                        ops::fp32_to_fp16(
                            &ts.q[h * hd..(h + 1) * hd],
                            self.scratch.aq16.at(c..c + hd),
                        );
                    }
                }
            }
        }
        self.ibar(ctx);
        // SAFETY: K and Q are now immutable. Each score is owned by one
        // position worker. Tail scores beyond the causal frontier are masked.
        for (leader, g) in groups() {
            let keys = part(nkv * g.shared);
            for k in 0..nkv {
                let base = (ai * nkv + k) * self.n_ctx * hd;
                let c = self.acol(k * group, 0);
                let a = keys.start.saturating_sub(k * g.shared).min(g.shared);
                let b = keys.end.saturating_sub(k * g.shared).min(g.shared);
                // A wide query tile internally revisits its input for each
                // register group. Stage the key tile in thread-local scratch.
                let staging = &mut tss[0].p16;
                let block = (staging.len() / hd).min(32);
                for i in (a..b).step_by(block) {
                    let rows = (b - i).min(block);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            seqs[leader].kv.kcache.ptr_at(base + i * hd),
                            staging.as_mut_ptr(),
                            rows * hd,
                        );
                        let mut slots = g.slots().peekable();
                        while let Some(i0) = slots.next() {
                            let first = seqs[i0].lane_start;
                            let mut end = seqs[i0].lane_end;
                            while slots
                                .peek()
                                .is_some_and(|&next| seqs[next].lane_start == end)
                            {
                                end = seqs[slots.next().unwrap()].lane_end;
                            }
                            let col = c + first * group;
                            tile(
                                !d.has_qk_norm,
                                hd,
                                staging.as_ptr(),
                                rows,
                                self.scratch.aq16.ptr_at(col * hd),
                                hd,
                                (end - first) * group,
                                self.scratch.akq.ptr_at(col * self.scratch.acs + i),
                                1,
                                self.scratch.acs,
                            );
                        }
                    }
                }
                for si in g.slots() {
                    let s = &seqs[si];
                    let n = s.lane_end - s.lane_start;
                    let len = s.kv.pos0 + n - g.shared;
                    let c = c + s.lane_start * group;
                    let start = len * ctx.tid / ctx.nthreads;
                    let end = len * (ctx.tid + 1) / ctx.nthreads;
                    if start < end {
                        let i = g.shared + start;
                        unsafe {
                            tile(
                                !d.has_qk_norm,
                                hd,
                                s.kv.kcache.ptr_at(base + i * hd),
                                end - start,
                                self.scratch.aq16.ptr_at(c * hd),
                                hd,
                                n * group,
                                self.scratch.akq.ptr_at(c * self.scratch.acs + i),
                                1,
                                self.scratch.acs,
                            );
                        }
                    }
                }
            }
        }
        self.ibar(ctx);
        let ts = &mut tss[0];
        for r in cols {
            let ln = r / d.n_head;
            let (si, j) = ms.lane_seq[ln];
            let pos = seqs[si as usize].kv.pos0 + j as usize;
            let c = self.acol(r % d.n_head, ln);
            let n = padded_n_kv(pos, self.n_ctx);
            // SAFETY: disjoint columns, lane-zero scratch has n_ctx entries.
            unsafe {
                ffi::oxe_attn_softmax_row_f16(
                    self.scratch.akq.ptr_at(c * self.scratch.acs),
                    pos as i32,
                    n as i32,
                    1. / (hd as f32).sqrt(),
                    ts.wp.as_mut_ptr(),
                    ts.mask.as_mut_ptr(),
                    self.scratch.ap16.ptr_at(c * self.scratch.acs),
                    n as i32,
                );
            }
        }
        self.ibar(ctx);
        if tid == 0 {
            for s in seqs {
                for ln in s.lane_start..s.lane_end {
                    let pos = s.kv.pos0 + (ln - s.lane_start);
                    self.scratch.decode_hwm_pos[ln]
                        .record_rows(pos + 1, padded_n_kv(pos, self.n_ctx));
                }
            }
        }
        if ts.tmp.len() < nl * group {
            ts.tmp.resize(nl * group, 0.);
        }
        for row in dims {
            let (k, j) = (row / hd, row % hd);
            let v = self.vrow(ai, row);
            // SAFETY: V owners completed before AttnCore. Stage only the
            // common range once. Replace every private suffix including
            // padding before the dot to retain the original FP16 reduction.
            for (leader, g) in groups() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        seqs[leader].kv.vcache.ptr_at(v),
                        ts.p16.as_mut_ptr(),
                        g.shared,
                    );
                    for si in g.slots() {
                        let s = &seqs[si];
                        let n = s.lane_end - s.lane_start;
                        let len = padded_n_kv(s.kv.pos0 + n - 1, self.n_ctx);
                        std::ptr::copy_nonoverlapping(
                            s.kv.vcache.ptr_at(v + g.shared),
                            ts.p16.as_mut_ptr().add(g.shared),
                            len - g.shared,
                        );
                        let c = self.acol(k * group, s.lane_start);
                        // Respect each lane's padded reference length, including
                        // signed zero in the FP16 accumulators at a 256-row boundary.
                        for lane in 0..n {
                            let offset = lane * group;
                            tile(
                                false,
                                padded_n_kv(s.kv.pos0 + lane, self.n_ctx),
                                ts.p16.as_ptr(),
                                1,
                                self.scratch.ap16.ptr_at((c + offset) * self.scratch.acs),
                                self.scratch.acs,
                                group,
                                ts.tmp.as_mut_ptr().add(offset),
                                group,
                                1,
                            );
                        }
                        for col in 0..n * group {
                            let gate = if d.has_attn_gate {
                                *self.scratch.agate.ptr_at((c + col) * hd + j)
                            } else {
                                1.
                            };
                            *self.scratch.o.ptr_at(
                                s.lane_start + col / group,
                                (k * group + col % group) * hd + j,
                            ) = ts.tmp[col] * gate;
                        }
                    }
                }
            }
        }
    }
}
#[cfg(all(test, target_os = "linux", target_arch = "aarch64"))]
mod tests {
    use super::*;
    #[test]
    fn key_staging_requires_one_full_head() {
        for hd in [64, 128, 256] {
            assert!(!supports_head(hd - 1, hd));
            assert!(supports_head(hd, hd));
        }
        assert!(!supports_head(256, 0));
    }
    #[test]
    fn auto_teams() {
        for (dt, ok) in [
            (b"qcom,x1p42100", vec![8]),
            (b"qcom,x1e80100", vec![8, 12]),
            (b"qcom,x1e80101", vec![]),
        ] {
            assert_eq!(
                (1..=16)
                    .filter(|&n| Mode::automatic(dt).auto_team(n))
                    .collect::<Vec<_>>(),
                ok
            );
        }
    }
    #[test]
    fn cohort_fork_parity() {
        let path = std::env::temp_dir().join(format!("cohort-{}.gguf", std::process::id()));
        crate::testkit::mini_minicpm5_model(&path);
        run(&path, 73, 2, 1);
        // Exercise the promoted schedule on a small fixture without requiring
        // a 15B checkpoint. Never oversubscribe a pinned pool on smaller hosts.
        let available = sched::online_allowed_cpus();
        for n in [8, 12] {
            if (0..n).all(|cpu| available.contains(&cpu)) {
                run(&path, 512, n, 1);
            }
        }
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    #[ignore = "requires local GGUF and eight Oryon cores"]
    fn cohort_live() {
        run(
            std::path::Path::new(&std::env::var("MOON_MODEL").unwrap()),
            std::env::var("MOON_PREFIX").map_or(1024, |s| s.parse().unwrap()),
            8,
            15,
        );
    }
    fn run(path: &std::path::Path, len: usize, nth: usize, reps: usize) {
        let pool = sched::Pool::new(
            &(0..nth).collect::<Vec<_>>(),
            std::time::Duration::from_micros(200),
        )
        .unwrap();
        let g = gguf::Gguf::open(path).unwrap();
        let d = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        assert!((1..=32736).contains(&len));
        let ctx = (len + 32).next_multiple_of(256);
        let plan = crate::plan::Plan::build(&g.header, &d, nth, ctx).unwrap();
        let ws = crate::weights::WeightStore::load(
            g,
            &plan,
            &crate::weights::LoadOptions {
                threads: nth,
                ..Default::default()
            },
        )
        .unwrap();
        let mut eng = Engine::with_options(
            &plan,
            &ws,
            EngineConfig {
                n_ctx: ctx,
                logits: true,
                trace: false,
                profile: false,
            },
            EngineOptions {
                verify_lanes: 8,
                mtp: None,
                kv_type: Some(KvType::F16),
            },
        )
        .unwrap();
        eng.set_attn_fused(false);
        eng.set_attn_legacy(false);
        let prompt: Vec<_> = (0..len).map(|i| 2 + (i % 57) as u32).collect();
        eng.prefill(&pool, &prompt, 64);
        let mut slots = eng.fork_prefill(7).unwrap().0;
        let toks: Vec<_> = (0..8).map(|i| [3 + i]).collect();
        let configured = if reps == 1 {
            Mode::automatic(b"qcom,x1e80100")
        } else {
            eng.cohort
        };
        let mut refs = vec![];
        for b in [2, 4, 8] {
            let mut seqs: Vec<_> = std::iter::once(None)
                .chain(slots.iter_mut().map(Some))
                .take(b)
                .zip(&toks)
                .map(|(slot, t)| MultiSlotSeq { slot, tokens: t })
                .collect();
            let mut times = [vec![], vec![]];
            for rep in 0..=reps {
                for which in [rep % 2, 1 - rep % 2] {
                    eng.cohort = if which == 1 { Mode::On } else { Mode::Off };
                    eng.cohort_hits.store(0, Relaxed);
                    let now = std::time::Instant::now();
                    eng.verify_multi_slot(&pool, &mut seqs);
                    let elapsed = now.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(eng.cohort_hits.load(Relaxed) > 0, which == 1);
                    if rep > 0 {
                        times[which].push(elapsed);
                    }
                    for i in 0..b {
                        let bits: Vec<_> = eng.logits_lane(i).iter().map(|x| x.to_bits()).collect();
                        if i >= refs.len() {
                            refs.push(bits);
                        } else {
                            assert!(bits == refs[i], "B={b} lane={i} cohort={which}");
                        }
                    }
                }
            }
            if configured.auto_team(nth) && (512..=2048).contains(&len) {
                eng.cohort = configured;
                eng.cohort_hits.store(0, Relaxed);
                eng.verify_multi_slot(&pool, &mut seqs);
                assert!(eng.cohort_hits.load(Relaxed) > 0);
                for (lane, expected) in refs.iter().take(b).enumerate() {
                    assert!(
                        eng.logits_lane(lane)
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(expected.iter().copied()),
                        "auto B={b} lane={lane} threads={nth}"
                    );
                }
            }
            let hash = refs[..b]
                .iter()
                .flatten()
                .fold(0xcbf29ce484222325u64, |h, &x| {
                    (h ^ x as u64).wrapping_mul(0x100000001b3)
                });
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            eprintln!("B={b} prefix={len} hash={hash:016x} baseline/cohort ms={times:?}");
        }
        if reps == 1 {
            // Recycle a middle slot, then verify a ragged batch with two
            // non-contiguous siblings and a private, unrelated prefix.
            let mut recycled = slots.pop().unwrap();
            recycled.reset();
            eng.with_slot_kv(&mut recycled, |e| e.prefill(&pool, &prompt[11..], 32));
            let mut seqs = [
                MultiSlotSeq {
                    slot: None,
                    tokens: &[3, 4],
                },
                MultiSlotSeq {
                    slot: Some(&mut recycled),
                    tokens: &[7],
                },
                MultiSlotSeq {
                    slot: Some(&mut slots[0]),
                    tokens: &[4, 6, 9],
                },
            ];
            let groups = group_by_image(&eng.fork_range, &seqs);
            assert_eq!(groups[0].members, 0b101);
            assert_eq!(groups[1].shared, 0);
            let mut reference = None;
            for enabled in [false, true] {
                eng.cohort = if enabled { Mode::On } else { Mode::Off };
                eng.verify_multi_slot(&pool, &mut seqs);
                let bits: Vec<_> = (0..6)
                    .flat_map(|l| eng.logits_lane(l).iter().map(|x| x.to_bits()))
                    .collect();
                assert!(reference.get_or_insert_with(|| bits.clone()) == &bits);
            }
        }
        for (i, slot) in slots.iter_mut().enumerate() {
            eng.with_slot_kv(slot, |e| {
                e.step(&pool, toks[i + 1][0]);
                assert!(e
                    .logits()
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(refs[i + 1].iter().copied()));
            });
        }
        eng.step(&pool, toks[0][0]);
        assert!(eng
            .logits()
            .iter()
            .map(|x| x.to_bits())
            .eq(refs[0].iter().copied()));

        // Same-token siblings stress exact reuse at the input projections.
        // Distinct siblings exercise the dense fallback on the same weights.
        if reps > 1 && d.n_recurrent() == 0 {
            for tokens in [[3, 3, 3, 3], [3, 7, 13, 29]] {
                let mut reference = None;
                let mut times = [vec![], vec![]];
                let mut hits = 0;
                for rep in 0..=reps {
                    for mode in [rep % 2, 1 - rep % 2] {
                        eng.exact_delta = mode == 1;
                        eng.delta_hits.store(0, Relaxed);
                        let t = std::time::Instant::now();
                        eng.verify_tree(&pool, &tokens, &[-1, 0, 0, 0]);
                        let elapsed = t.elapsed().as_secs_f64() * 1000.;
                        if rep > 0 {
                            times[mode].push(elapsed);
                        }
                        if mode == 1 {
                            hits = eng.delta_hits.load(Relaxed);
                        }
                        let bits: Vec<_> = (0..4)
                            .flat_map(|l| eng.logits_lane(l).iter().map(|x| x.to_bits()))
                            .collect();
                        assert!(reference.get_or_insert_with(|| bits.clone()) == &bits);
                    }
                }
                for t in &mut times {
                    t.sort_by(f64::total_cmp);
                }
                let hash = reference
                    .unwrap()
                    .iter()
                    .fold(0xcbf29ce484222325u64, |h, &x| {
                        (h ^ x as u64).wrapping_mul(0x100000001b3)
                    });
                eprintln!(
                    "tree={tokens:?} hits={hits} hash={hash:016x} baseline/delta ms={times:?}"
                );
                if tokens[0] == tokens[1] {
                    assert!(hits > 0);
                }
            }
        }
    }
}
