//! Physical KV admission over a fixed virtual layout. Never change the strides,
//! split a prefill, or move a pointer held by a verifier or a private fork.
use super::{advise_no_thp, Engine};

pub const KV_CHUNK: usize = 4096;

/// Admission belongs to one request. Pages are still populated on first write.
/// Recheck after a change of ownership, even when the new request is shorter.
#[derive(Clone, Copy, Debug)]
pub struct KvGrowth {
    limit: usize,
    admitted: usize,
    chunk: usize,
}

impl Engine<'_> {
    /// Select small demand pages on a fresh Linux primary, like extra slots.
    pub fn enable_kv_growth(&mut self) -> Result<KvGrowth, String> {
        if self.hw.load(super::Relaxed) != 0 || self.shared_prefix {
            return Err("KV growth requires a fresh private arena".into());
        }
        if !advise_no_thp(&self._kv_arena, 0, self._kv_arena.len()) {
            return Err("KV growth requires Linux MADV_NOHUGEPAGE".into());
        }
        Ok(KvGrowth {
            limit: self.n_ctx,
            admitted: 0,
            chunk: KV_CHUNK,
        })
    }
}

impl KvGrowth {
    pub fn admitted(&self) -> usize {
        self.admitted
    }

    pub fn begin_request(&mut self) {
        self.admitted = 0;
    }

    /// Check the exclusive end before any KV mutation. Publish only after
    /// successful admission. The callback is cold on steady-state decode.
    pub fn ensure(
        &mut self,
        end: usize,
        admit: impl FnOnce(usize) -> Result<(), String>,
    ) -> Result<(), String> {
        if end <= self.admitted {
            return Ok(());
        }
        if end > self.limit {
            return Err(format!("KV capacity exceeded: {end} > {}", self.limit));
        }
        let next = end
            .div_ceil(self.chunk)
            .saturating_mul(self.chunk)
            .min(self.limit);
        admit(next)?;
        self.admitted = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_os = "linux")]
    fn small_page_advice_on_primary_mapping() {
        let arena = crate::weights::Mapping::anon(4 << 20, true).unwrap();
        assert!(advise_no_thp(&arena, 0, arena.len()));
    }

    #[test]
    fn admission_is_atomic_and_bounded() {
        let mut g = KvGrowth {
            limit: 200,
            admitted: 0,
            chunk: 64,
        };
        for (end, expected) in [(1, 64), (65, 128), (129, 192), (193, 200)] {
            let old = g.admitted;
            assert!(g.ensure(end, |_| Err("no headroom".into())).is_err());
            assert_eq!(g.admitted, old);
            g.ensure(end, |n| {
                assert_eq!(n, expected);
                Ok(())
            })
            .unwrap();
            g.ensure(expected, |_| panic!("already admitted")).unwrap();
        }
        for n in [201, usize::MAX] {
            assert!(g.ensure(n, |_| panic!("over limit")).is_err());
        }
        g.begin_request();
        assert!(g.ensure(1, |_| Err("no headroom".into())).is_err());
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "aarch64"))]
#[test]
fn kv_growth_exact_across_fork_restore_and_rollback() {
    use super::{w5c_tests::load_test_parts, EngineConfig, EngineOptions, KvType};
    let dir = std::env::temp_dir().join(format!("oxe-grow-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for nanbeige in [false, true] {
        let path = dir.join(format!("mini-{nanbeige}.gguf"));
        if nanbeige {
            super::w5c_tests::write_nanbeige_mini_model(&path, false);
        } else {
            crate::testkit::mini_minicpm5_model(&path);
        }
        let (plan, weights, pool) = load_test_parts(&path, 1);
        let bits = |row: &[f32]| {
            assert!(!row.is_empty() && row.iter().all(|x| x.is_finite()));
            row.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        for kv in [KvType::F16, KvType::KV8] {
            let make = || {
                Engine::with_options(
                    &plan,
                    &weights,
                    EngineConfig {
                        n_ctx: 256,
                        logits: true,
                        trace: false,
                        profile: false,
                    },
                    EngineOptions {
                        verify_lanes: 4,
                        mtp: None,
                        kv_type: Some(kv),
                    },
                )
                .unwrap()
            };
            let eager = make();
            eager.read_kv_rows(0, 256, &mut std::io::repeat(0)).unwrap();
            let mut e = make();
            let mut g = e.enable_kv_growth().unwrap();
            g.chunk = 64;
            let prompt: Vec<_> = (0..127).map(|i| 2 + i % 57).collect();
            for part in [&prompt[..60], &prompt[60..]] {
                g.ensure(e.pos() + part.len(), |_| Ok(())).unwrap();
                assert_eq!(e.prefill(&pool, part, 32), eager.prefill(&pool, part, 32));
                assert_eq!(bits(e.logits()), bits(eager.logits()));
            }
            assert_eq!(g.admitted, 128);
            let mut state = Vec::new();
            e.write_state(&mut state).unwrap();
            let mut slot = e.fork_prefill(1).unwrap().0.pop().unwrap();
            let drafts = [9, 8, 7, 6];
            g.ensure(131, |_| Ok(())).unwrap();
            assert_eq!(e.verify(&pool, &drafts), eager.verify(&pool, &drafts));
            for i in 0..4 {
                assert_eq!(bits(e.logits_lane(i)), bits(eager.logits_lane(i)));
            }
            for engine in [&e, &eager] {
                engine.commit(3);
                engine.commit(1);
            }
            assert_eq!(e.step(&pool, 42), eager.step(&pool, 42));
            assert_eq!(bits(e.logits()), bits(eager.logits()));
            e.swap_slot_kv(&mut slot);
            eager.read_state(&mut state.as_slice(), 127).unwrap();
            g.begin_request();
            g.ensure(127, |_| Ok(())).unwrap();
            for t in [2, 3] {
                g.ensure(e.pos() + 1, |_| Ok(())).unwrap();
                assert_eq!(e.step(&pool, t), eager.step(&pool, t));
                assert_eq!(bits(e.logits()), bits(eager.logits()));
            }
            assert_eq!(g.admitted, 192);
            g.begin_request();
            g.ensure(127, |_| Ok(())).unwrap();
            for engine in [&e, &eager] {
                engine.read_state(&mut state.as_slice(), 127).unwrap();
            }
            g.ensure(256, |_| Ok(())).unwrap();
            assert_eq!(
                e.prefill(&pool, &[5; 129], 32),
                eager.prefill(&pool, &[5; 129], 32)
            );
            assert_eq!(bits(e.logits()), bits(eager.logits()));
            assert!(g.ensure(257, |_| Ok(())).is_err());
            assert_eq!(e.pos(), 256);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Reproduce the KV-only measurements with a synthetic extended-context
/// MiniCPM5. Charge actual present pages, excluding scratch, weights and VMAs
/// adjacent to the arena. Run alone with at least 1 GiB of free headroom.
#[cfg(all(test, target_os = "linux", target_arch = "aarch64"))]
#[test]
#[ignore = "manual KV RSS probe, populates up to 769 MiB"]
fn kv_growth_rss() {
    use super::{w5c_tests::load_test_parts, EngineConfig, EngineOptions, KvType};
    use std::os::unix::fs::FileExt;
    let dir = std::env::temp_dir().join(format!("oxe-grow-rss-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("mini.gguf");
    crate::testkit::mini_minicpm5_model(&path);
    let (mut plan, weights, _pool) = load_test_parts(&path, 1);
    // Only exercise the KV layout and restore writes, no RoPE extrapolation.
    plan.desc.n_ctx_train = 262144;
    let pagemap = std::fs::File::open("/proc/self/pagemap").unwrap();
    // SAFETY: sysconf takes a constant and has no pointer arguments.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
    for n_ctx in [131072, 262144] {
        for grow in [false, true] {
            let mut e = Engine::with_options(
                &plan,
                &weights,
                EngineConfig {
                    n_ctx,
                    logits: true,
                    trace: false,
                    profile: false,
                },
                EngineOptions {
                    verify_lanes: 1,
                    mtp: None,
                    kv_type: Some(KvType::F16),
                },
            )
            .unwrap();
            let mut growth = grow.then(|| e.enable_kv_growth().unwrap());
            let arena = &e._kv_arena;
            assert_eq!(arena.len(), e.ctx_mem().kv);
            let offset = (arena.base() as usize / page * 8) as u64;
            let mut entries = vec![0u8; arena.len().div_ceil(page) * 8];
            let mut prev = 0;
            for end in [1024, 4096, 16384, n_ctx] {
                if let Some(g) = &mut growth {
                    g.ensure(end, |_| Ok(())).unwrap();
                }
                e.read_kv_rows(prev, end, &mut std::io::repeat(0)).unwrap();
                prev = end;
                pagemap.read_exact_at(&mut entries, offset).unwrap();
                let present = entries
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .filter(|x| x[7] & 128 != 0)
                    .count();
                println!(
                    "ctx={n_ctx} grow={grow} rows={end} resident_bytes={}",
                    present * page
                );
                if end == n_ctx {
                    assert_eq!(present, arena.len().div_ceil(page));
                }
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}
