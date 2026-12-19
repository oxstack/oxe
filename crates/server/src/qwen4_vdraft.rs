//! Proposal-only state. No target KV or logits ever come from the trainer.
use nemoexp::vdraft_train::{capture, Edge, Standalone, H};
use qwen4exp::mtp_graph::{draft_features, MAX_VERIFY};
use std::{path::PathBuf, sync::Arc};

struct Row {
    edge: Edge,
    hidden: [f32; H],
}

pub(super) struct Draft {
    path: PathBuf,
    device: bool,
    auto: bool,
    train: bool,
    vocab: usize,
    pub bank: Option<Arc<Standalone>>,
    rows: Vec<Row>,
    pending: usize,
    parent: [f32; H],
    position: Option<usize>,
    proposed: bool,
}
impl Draft {
    pub fn configured(device: bool, vocab: usize) -> Result<Option<Box<Self>>, String> {
        let Some(path) = std::env::var_os("OXE_QWEN4_VTCM_DRAFTER") else {
            return Ok(None);
        };
        let mode = std::env::var("OXE_QWEN4_ONLINE_DISTILL").unwrap_or_default();
        let mut d = Box::new(Self {
            path: path.into(),
            device,
            auto: mode == "auto",
            train: mode == "1",
            vocab,
            bank: None,
            rows: Vec::new(),
            pending: 0,
            parent: [0.; H],
            position: None,
            proposed: false,
        });
        if !d.auto {
            d.open()?;
        }
        Ok(Some(d))
    }
    fn open(&mut self) -> Result<(), String> {
        let interval = std::env::var("OXE_QWEN4_ONLINE_DISTILL_INTERVAL").unwrap_or_default();
        let online = self.train.then(|| {
            (
                interval.as_str(),
                std::env::var_os("OXE_QWEN4_ONLINE_DISTILL_SAVE"),
            )
        });
        self.bank = Some(Arc::new(Standalone::open(
            &self.path,
            self.vocab,
            self.device,
            online,
        )?));
        self.rows.resize_with(MAX_VERIFY, || Row {
            edge: Edge::default(),
            hidden: [0.; H],
        });
        Ok(())
    }
    pub fn mode(&mut self, fast: bool) {
        if self.auto && self.train != fast {
            self.reset();
            self.train = fast;
            if fast && self.bank.is_none() {
                if let Err(e) = self.open() {
                    eprintln!("Qwen4 drafter unavailable: {e}");
                }
            }
        }
    }
    // The prompt tail supplies the parent of the first generated seed.
    // A restored context without this residual waits for its first decode.
    pub fn prime(&mut self, pos: usize, hidden: &[f32]) {
        if self.enabled() && pos > 0 && self.position.is_none() && self.pending == 0 {
            draft_features(hidden, &mut self.parent);
            self.position = Some(pos);
        }
    }
    pub fn enabled(&self) -> bool {
        self.bank.is_some() && (!self.auto || self.train)
    }
    pub fn training(&self) -> bool {
        self.train && self.bank.is_some()
    }
    pub fn propose(&mut self, pos: usize, seed: u32, limit: usize) -> Option<Vec<u32>> {
        if !self.enabled() || self.position != Some(pos) {
            return None;
        }
        let ids = self
            .bank
            .as_ref()?
            .propose(pos, seed, &self.parent, limit)?;
        self.proposed = true;
        Some(ids)
    }
    // Store only the path, in commit order. A rewind can shorten it repeatedly.
    pub fn stage(&mut self, seed: u32, h: &[f32], logits: &[f32]) {
        let row = &mut self.rows[self.pending];
        if self.train {
            capture(&mut row.edge, seed, logits);
        }
        draft_features(h, &mut row.hidden);
        self.pending += 1;
    }
    pub fn rewind(&mut self, keep: usize) {
        self.pending = self.pending.min(keep);
    }
    pub fn settle(&mut self, pos: usize) {
        if self.pending == 0 {
            return;
        }
        let bank = self.bank.as_ref().unwrap();
        if self.proposed {
            bank.truncate(pos);
            self.proposed = false;
        }
        let mut have_parent =
            self.position.is_some() && self.position == pos.checked_sub(self.pending);
        for row in &self.rows[..self.pending] {
            if self.train && have_parent {
                bank.send(&self.parent, &row.edge);
            }
            self.parent.copy_from_slice(&row.hidden);
            have_parent = true;
        }
        self.position = Some(pos);
        self.pending = 0;
    }
    pub fn reset(&mut self) {
        if self.position.is_some() || self.proposed {
            if let Some(b) = &self.bank {
                b.truncate(0);
            }
        }
        self.pending = 0;
        self.proposed = false;
        self.position = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Engine;
    use nemoexp::vdraft_train::Trainer;

    #[test]
    fn qwen4_online_shadow_rewind_and_swap() {
        use std::time::{Duration, Instant};
        const V: usize = 151936;
        const SEED: u32 = 151935;
        if std::env::var_os("TEST_VDRAFT_CHILD").is_none() {
            let dir = tempfile::tempdir().unwrap();
            let base = dir.path().join("base");
            let mut ids: Vec<u32> = (0..8192).collect();
            ids[42] = SEED;
            std::fs::write(&base, Trainer::new(ids).unwrap().export().unwrap()).unwrap();
            assert!(Standalone::open(&base, V - 1, false, None).is_err());
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("qwen4_online_shadow_rewind_and_swap")
                .env("TEST_VDRAFT_CHILD", "1")
                .env("OXE_QWEN4_VTCM_DRAFTER", base)
                .env("OXE_QWEN4_ONLINE_DISTILL", "auto")
                .env("OXE_QWEN4_ONLINE_DISTILL_INTERVAL", "16")
                .env("OXE_QWEN4_ONLINE_DISTILL_SAVE", dir.path().join("saved"))
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let mut d = Draft::configured(false, V).unwrap().unwrap();
        d.mode(false);
        assert!(d.bank.is_none() && d.rows.is_empty());
        let h = vec![0.015625; 8192];
        let mut parent = [0.; H];
        draft_features(&h, &mut parent);
        assert_eq!(parent[2047], h[0]);
        assert_eq!(parent[2048], 0.);
        let target = Standalone::open(&d.path, V, false, None)
            .unwrap()
            .propose(1, SEED, &parent, 1)
            .unwrap()[0];
        let mut logits = vec![-8.; V];
        logits[target as usize] = 16.;
        let bits: Vec<_> = logits.iter().map(|x: &f32| x.to_bits()).collect();
        d.mode(true);
        let bank = d.bank.clone().unwrap();
        let guard = bank.enter();
        d.prime(1, &h);
        assert!(d.propose(1, SEED, 1).is_none());
        // Unlisted seeds count as misses, never Adam steps. Discard a
        // representable suffix on every rewind. It must not advance publication.
        for i in 1..=64 {
            d.stage(if i <= 48 { 90000 } else { SEED }, &h, &logits);
            d.stage(SEED, &vec![f32::NAN; 8192], &logits);
            d.rewind(1);
            d.settle(i + 1);
        }
        assert!(d.propose(65, SEED, 1).is_none());
        drop(guard);
        let end = Instant::now() + Duration::from_secs(120);
        while !bank.live() || !bank.stats().unwrap().contains("online_generation=1") {
            assert!(Instant::now() < end, "{:?}", bank.stats());
            std::thread::sleep(Duration::from_millis(25));
        }
        let ids = d.propose(65, SEED, 1).unwrap();
        let stats = bank.stats().unwrap();
        assert!(
            stats.contains("online_swaps=1")
                && stats.contains("online_steps=20 ")
                && stats.contains("online_rejected_updates=0"),
            "{stats}"
        );
        let mut edge = Edge::default();
        capture(&mut edge, SEED, &logits);
        let loss = |path: &std::path::Path| {
            Trainer::load(&std::fs::read(path).unwrap())
                .unwrap()
                .score(&parent, std::slice::from_ref(&edge))
                .unwrap()
        };
        assert!(loss(&d.path.with_file_name("saved")) < loss(&d.path));
        // The target walker must reject an incorrect proposal.
        for id in [ids[0], (target + 1) % V as u32] {
            let mut winners = Vec::new();
            let n = super::super::walk_verified_tree_path(
                &[SEED as i32, id as i32],
                &[-1, 0],
                2,
                |_| crate::sampling::argmax(&logits),
                &mut [0; 2],
                &mut winners,
            );
            assert_eq!(n, if id == target { 2 } else { 1 });
            assert_eq!(winners[0], target);
        }
        assert!(bits.iter().copied().eq(logits.iter().map(|x| x.to_bits())));
        // Unrepresentable tokens are real misses and must return a hot
        // worker to shadow, even when none can train the shortlist.
        for _ in 0..64 {
            bank.send(
                &parent,
                &Edge {
                    seed: 90000,
                    ..edge.clone()
                },
            );
        }
        while bank.live() {
            assert!(Instant::now() < end);
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(d.propose(65, SEED, 1).is_none());
        d.mode(false);
        assert!(!d.training() && d.propose(65, SEED, 1).is_none());
        // Auto keeps the same worker available for the next fast turn.
        // A strict cycle still needs the worker's activity guard.
        let guard = d.bank.as_ref().and_then(|b| b.enter()).unwrap();
        let before = bank.stats();
        bank.send(&parent, &edge);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(bank.stats(), before);
        drop(guard);
    }

    #[test]
    #[ignore = "requires aarch64, OXE_MODEL_QWEN4 and a compatible OXE_QWEN4_VTCM_DRAFTER"]
    fn real_qwen4_online_committed_rows_match_plain() {
        let path = PathBuf::from(std::env::var_os("OXE_MODEL_QWEN4").unwrap());
        let mut engine =
            super::super::Qwen4Engine::open_with_mtp(&path, 512, 8, 8, 4, &[]).unwrap();
        let drafter = engine.vdraft.take().expect("configure the Qwen4 drafter");
        assert!(drafter.training(), "set OXE_QWEN4_ONLINE_DISTILL=1");
        let prompt = [42, 17, 11, 42, 17, 11];
        let mut seed = crate::sampling::argmax(engine.prefill(&prompt).unwrap());
        let mut rows = Vec::new();
        for _ in 0..128 {
            let row = engine.decode(seed).unwrap();
            rows.push((seed, row.iter().map(|v| v.to_bits()).collect::<Vec<_>>()));
            seed = crate::sampling::argmax(row);
        }
        engine.reset();
        engine.vdraft = Some(drafter);
        engine.prefill(&prompt).unwrap();
        let mut pos = 0;
        while pos < rows.len() {
            let seed = rows[pos].0;
            let (_, burst) = engine
                .decode_spec(seed)
                .unwrap()
                .unwrap_or_else(|| (vec![], vec![engine.decode(seed).unwrap().to_vec()]));
            for row in burst.iter().take(rows.len() - pos) {
                assert!(
                    row.iter()
                        .map(|v| v.to_bits())
                        .eq(rows[pos].1.iter().copied()),
                    "position {pos}"
                );
                pos += 1;
            }
        }
    }
}
