//! Greedy only. An exclusive doorbell consumes the completed L25 residual.
//! The first target step is independent of every draft. Only a matching
//! first token earns a batched verification of the remaining chain.
use super::*;
#[cfg(feature = "npu-device")]
use oxn::vdraft_v2::Doorbell;

#[cfg(feature = "npu-device")]
pub(super) struct Draft {
    pub(super) port: Mutex<Doorbell>,
    pub(super) depth: usize,
    lookahead: bool,
    pub(super) ready: Mutex<Option<Prediction>>,
}

pub(super) struct Prediction {
    pos: usize,
    anchor: u32,
    tokens: [u32; 4],
}

impl Prediction {
    fn take_at(slot: &mut Option<Self>, pos: usize, anchor: u32) -> Option<[u32; 4]> {
        slot.take()
            .filter(|p| (p.pos, p.anchor) == (pos, anchor))
            .map(|p| p.tokens)
    }
}

#[test]
fn prediction_is_single_use_even_on_miss() {
    for (pos, anchor, hit) in [(7, 9, true), (6, 9, false), (7, 8, false)] {
        let mut slot = Some(Prediction {
            pos: 7,
            anchor: 9,
            tokens: [3; 4],
        });
        assert_eq!(
            Prediction::take_at(&mut slot, pos, anchor),
            hit.then_some([3; 4])
        );
        assert!(Prediction::take_at(&mut slot, 7, 9).is_none());
    }
}

#[cfg(feature = "npu-device")]
impl Engine<'_> {
    fn check_draft_target(&self) -> Result<(), String> {
        let d = &self.plan.desc;
        if d.arch != "minicpm5_moe"
            || d.n_layer != 28
            || d.n_embd != 2048
            || d.n_recurrent() != 0
            || self.verify_lanes() < 5
            || self.mtp.is_some()
            || self.hidden_tap.is_active()
        {
            return Err("OXVD02 requires an independent MiniCPM5 target".into());
        }
        Ok(())
    }

    pub fn enable_cpm5_draft(&mut self, path: &std::path::Path) -> Result<(), String> {
        let pack = self.prepare_cpm5_draft(path)?;
        self.lease_cpm5_draft(pack)
    }

    pub fn prepare_cpm5_draft(
        &self,
        path: &std::path::Path,
    ) -> Result<std::sync::Arc<oxn::vdraft_v2::OxvdPack>, String> {
        self.check_draft_target()?;
        let d = &self.plan.desc;
        let pack = oxn::vdraft_v2::OxvdPack::from_file(path)?;
        if pack.vocab_map.iter().any(|&id| id as usize >= d.n_vocab) {
            return Err("invalid target vocabulary".into());
        }
        Ok(std::sync::Arc::new(pack))
    }

    pub fn release_cpm5_draft(&mut self) {
        self.cpm5_draft = None;
    }

    pub fn lease_cpm5_draft(
        &mut self,
        pack: std::sync::Arc<oxn::vdraft_v2::OxvdPack>,
    ) -> Result<(), String> {
        self.check_draft_target()?;
        let port = Doorbell::lease(pack, self.plan.desc.n_vocab)?;
        self.cpm5_draft = Some(Draft {
            port: Mutex::new(port),
            depth: 4,
            lookahead: std::env::var("OXE_VDRAFT_ASYNC").as_deref() == Ok("1"),
            ready: Mutex::new(None),
        });
        Ok(())
    }

    pub fn set_cpm5_depth(&mut self, depth: usize) {
        if let Some(d) = &mut self.cpm5_draft {
            d.depth = depth.min(4);
        }
    }

    pub fn cpm5_greedy<P: Team + ?Sized>(&self, pool: &P, token: u32) -> Option<Vec<u32>> {
        let d = self.cpm5_draft.as_ref()?;
        let pos = self.pos();
        let n = self.speculative_lanes_at(pos + 1, d.depth);
        let cached = Prediction::take_at(&mut *d.ready.lock().ok()?, pos, token);
        if n == 0 {
            return Some(vec![self.step(pool, token)]);
        }
        if cached.is_none() {
            d.port.lock().ok()?.arm(token);
        }
        let first = self.step(pool, token);
        let proposal = cached.or_else(|| {
            d.port
                .lock()
                .ok()
                .and_then(|mut p| p.collect_vtcm_draft_async())
        });
        Some(self.verify_cpm5_suffix(pool, pos, first, proposal, n))
    }
}

impl Engine<'_> {
    fn verify_cpm5_suffix<P: Team + ?Sized>(
        &self,
        pool: &P,
        pos: usize,
        first: u32,
        proposal: Option<[u32; 4]>,
        n: usize,
    ) -> Vec<u32> {
        let mut out = vec![first];
        let Some(proposal) = proposal else { return out };
        if first != proposal[0] {
            return out;
        }
        // Reserve one proposal as the predicted bonus. The final verify lane
        // supplies its predecessor's L25 residual. Always drain before commit.
        #[cfg(feature = "npu-device")]
        let lookahead = self.cpm5_draft.as_ref().filter(|d| d.lookahead && n >= 2);
        #[cfg(feature = "npu-device")]
        let n = if let Some(d) = lookahead {
            let lanes = n.min(3);
            if let Ok(mut port) = d.port.lock() {
                port.arm(proposal[lanes]);
            }
            lanes
        } else {
            n
        };
        let target = self.verify(pool, &proposal[..n]);
        #[cfg(feature = "npu-device")]
        let next = lookahead.and_then(|d| {
            let tokens = d.port.lock().ok()?.collect_vtcm_draft_async()?;
            Some((
                d,
                Prediction {
                    pos: pos + 1 + n,
                    anchor: proposal[n],
                    tokens,
                },
            ))
        });
        let keep = 1 + proposal[1..n]
            .iter()
            .zip(target.iter())
            .take_while(|(a, b)| a == b)
            .count();
        self.commit(keep);
        self.finalize_split_loop_pend(pos, n + 1, keep + 1);
        #[cfg(feature = "npu-device")]
        if let Some((d, prediction)) = next {
            if keep == n && target[n - 1] == prediction.anchor {
                if let Ok(mut ready) = d.ready.lock() {
                    *ready = Some(prediction);
                }
            }
        }
        out.extend_from_slice(&target[..keep]);
        out
    }
}

#[test]
fn greedy_match_mismatch_and_rewind() {
    let dir = std::env::temp_dir().join(format!("oxe-cpm5-verify-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("mini.gguf");
    crate::testkit::mini_minicpm5_model(&path);
    let (plan, ws, pool) = super::w5c_tests::load_test_parts(&path, 2);
    let cfg = || EngineConfig {
        n_ctx: 128,
        logits: true,
        trace: false,
        profile: false,
    };
    let plain = Engine::new(&plan, &ws, cfg()).unwrap();
    let spec = Engine::with_options(
        &plan,
        &ws,
        cfg(),
        EngineOptions {
            verify_lanes: 5,
            mtp: None,
            kv_type: None,
        },
    )
    .unwrap();
    let mut token = 3;
    let expected: [u32; 5] = std::array::from_fn(|_| {
        token = plain.step(&pool, token);
        token
    });
    for accepted in 0..=4 {
        spec.reset();
        let mut proposal: [u32; 4] = expected[..4].try_into().unwrap();
        if accepted < 4 {
            proposal[accepted] = (proposal[accepted] + 1) % plan.desc.n_vocab as u32;
        }
        let first = spec.step(&pool, 3);
        let out = spec.verify_cpm5_suffix(&pool, 0, first, Some(proposal), 4);
        assert_eq!(out, &expected[..=accepted]);
        assert_eq!(spec.pos(), accepted + 1);
        spec.commit(1);
        for i in 1..5 {
            assert_eq!(spec.step(&pool, expected[i - 1]), expected[i]);
        }
        assert!(plain
            .logits()
            .iter()
            .zip(spec.logits())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(test, feature = "npu-prefill", target_arch = "aarch64"))]
#[test]
fn npu_prefill_keeps_cpu_projection_available_and_strict_resets_planar() {
    let dir = std::env::temp_dir().join(format!("oxe-planar-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("mini.gguf");
    crate::testkit::mini_minicpm5_model(&path);
    let (plan, ws, pool) = super::w5c_tests::load_test_parts(&path, 2);
    let mut engine = Engine::new(
        &plan,
        &ws,
        EngineConfig {
            n_ctx: 128,
            logits: true,
            trace: false,
            profile: false,
        },
    )
    .unwrap();
    let g = gguf::Gguf::open(&path).unwrap();
    let sha = crate::weights::model_sha256_opt(&path, &dir, false).unwrap();
    engine
        .enable_npu_prefill(
            &g,
            &sha,
            Box::new(oxn::emu::Emu::new(8 << 20, 1)),
            Default::default(),
            &[0, 1],
        )
        .unwrap();
    engine.step(&pool, 3);
    let expected = engine.logits().to_vec();
    engine.reset();
    engine.set_fast_config_v2(FastModeV2Config::fast());
    assert!(engine.cpu_projection_available());
    assert!(engine.only_q8k(engine.w(plan.output)));
    assert!(engine.expert_panel_input(engine.w(plan.output)));
    // Simulate a mapped pack. CPU decode can use packed rows with or
    // without it, and strict mode must still clear the planar selection.
    engine.planar_active = true;
    assert!(engine.expert_panel_input(engine.w(plan.output)));
    engine.set_fast_config_v2(FastModeV2Config::strict());
    assert!(!engine.oxq3p_active());
    assert!(engine.only_q8k(engine.w(plan.output)));
    assert!(engine.expert_panel_input(engine.w(plan.output)));
    assert!(engine.npu_prefill_stats().is_some());
    engine.step(&pool, 3);
    assert_eq!(engine.logits(), expected);
    std::fs::remove_dir_all(dir).unwrap();
}
