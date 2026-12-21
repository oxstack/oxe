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
}

#[cfg(feature = "npu-device")]
impl Engine<'_> {
    pub fn enable_cpm5_draft(&mut self, path: &std::path::Path) -> Result<(), String> {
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
        let port = Doorbell::open(path, d.n_vocab)?;
        self.cpm5_draft = Some(Draft {
            port: Mutex::new(port),
            depth: 4,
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
        if n == 0 {
            return Some(vec![self.step(pool, token)]);
        }
        d.port.lock().ok()?.arm(token);
        let first = self.step(pool, token);
        let proposal = d.port.lock().ok().and_then(|mut p| p.finish());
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
        let target = self.verify(pool, &proposal[..n]);
        let keep = 1 + proposal[1..n]
            .iter()
            .zip(target.iter())
            .take_while(|(a, b)| a == b)
            .count();
        self.commit(keep);
        self.finalize_split_loop_pend(pos, n + 1, keep + 1);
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
