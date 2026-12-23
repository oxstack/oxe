//! Session admission across weight generations. Only publication takes the
//! admission lock. In-flight sessions keep their original arena and KV.
use super::{NemoSession, NemoShared, Result};
use oxe_mesh::wire_group::{Phase, Reload};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

struct State {
    reload: Reload,
    active: Arc<NemoShared>,
    old: Weak<NemoShared>,
}

// Roll back failed probes and unwinding loaders while keeping admission open.
struct AbortOnDrop<'a> {
    router: &'a ReloadableNemo,
    epoch: u64,
    armed: bool,
}

impl Drop for AbortOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            if let Ok(mut state) = self.router.lock() {
                state.reload.abort(self.epoch);
            }
        }
    }
}

/// Build a fresh checkpoint (optionally with a validated STQ overlay) in
/// the loader callback. No snapshot, arena or KV is copied across epochs.
pub struct ReloadableNemo {
    state: Mutex<State>,
    tokenizer_fingerprint: u64,
}
impl ReloadableNemo {
    /// Supply the fingerprint of the serving tokenizer.
    pub fn new(active: Arc<NemoShared>, epoch: u64, tokenizer_fingerprint: u64) -> Self {
        Self {
            tokenizer_fingerprint,
            state: Mutex::new(State {
                active,
                reload: Reload::new(epoch),
                old: Weak::new(),
            }),
        }
    }
    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        self.state.lock().map_err(|_| "reload lock poisoned".into())
    }
    pub fn new_session(&self) -> Result<(u64, NemoSession)> {
        let (epoch, active) = {
            let s = self.lock()?;
            (s.reload.active(), s.active.clone())
        };
        Ok((epoch, active.new_session()?))
    }
    pub fn phase(&self) -> Result<Phase> {
        let mut s = self.lock()?;
        if let Phase::Draining(epoch) = s.reload.phase() {
            let in_flight = s.old.strong_count();
            s.reload.drained(epoch, in_flight);
        }
        Ok(s.reload.phase())
    }
    /// Require an independently loaded, compatible checkpoint. The loader
    /// must use current free memory after charging the still-live generation
    /// and return the replacement tokenizer fingerprint alongside the session.
    /// Changed weights are safe because no prefix crosses the arena boundary.
    pub fn reload(
        &self,
        epoch: u64,
        probe: &[u32],
        load: impl FnOnce() -> Result<(u64, NemoSession)>,
    ) -> Result<()> {
        self.phase()?;
        let old = {
            let mut s = self.lock()?;
            if !s.reload.begin(epoch) {
                return Err("reload busy or stale epoch".into());
            }
            s.active.clone()
        };
        let mut guard = AbortOnDrop {
            router: self,
            epoch,
            armed: true,
        };
        let (tokenizer, mut candidate) = load()?;
        let next = candidate.shared();
        if Arc::ptr_eq(&old, &next)
            || !candidate.tokens().is_empty()
            || next.ctx != old.ctx
            || next.kv_mode != old.kv_mode
            || next.shape != old.shape
            || next.hybrid != old.hybrid
            || next.mtp_enabled != old.mtp_enabled
            || next.mtp_max != old.mtp_max
            || next.draft_vocab != old.draft_vocab
            || next.plan.latin != old.plan.latin
            || next.plan.accelerator != old.plan.accelerator
            || next.plan.hmx_policy != old.plan.hmx_policy
            || tokenizer != self.tokenizer_fingerprint
            || next
                .plan
                .blocks
                .iter()
                .map(|b| b.0)
                .ne(old.plan.blocks.iter().map(|b| b.0))
            || next.plan.fleet
            || old.plan.fleet
        {
            return Err("incompatible Nano reload".into());
        }
        let (&token, prefix) = probe
            .split_last()
            .filter(|(_, p)| !p.is_empty())
            .ok_or("reload probe needs prefill and decode tokens")?;
        if !super::finite_row(&candidate.prefill(prefix)?)
            || !self.lock()?.reload.prefill_ready(epoch)
        {
            return Err("reload prefill failed".into());
        }
        if !super::finite_row(&candidate.decode(token)?) {
            return Err("reload decode failed".into());
        }
        drop(candidate);
        if !next.session_fits(0) {
            return Err("reload KV admission failed".into());
        }
        let mut s = self.lock()?;
        if !s.reload.decode_ready(epoch) {
            return Err("reload epoch changed".into());
        }
        s.old = Arc::downgrade(&old);
        s.active = next;
        guard.armed = false;
        Ok(())
    }
}

#[cfg(all(test, feature = "testkit"))]
#[test]
fn incompatible_layouts_are_rejected_before_probing() {
    use super::mini::mini_batch_engine;
    use tokenizer::latin::{Class, CompactVocab};

    let router = ReloadableNemo::new(mini_batch_engine().shared(), 1, 42);
    let changes: [fn(&mut NemoShared); 8] = [
        |s| s.shape.dv += 1,
        |s| s.hybrid = !s.hybrid,
        |s| s.mtp_enabled = !s.mtp_enabled,
        |s| s.mtp_max += 1,
        |s| s.draft_vocab += 1,
        |s| s.plan.latin = Some(Arc::new(CompactVocab::new(&[Class::Ascii]).unwrap())),
        |s| s.plan.accelerator = Some(crate::weights::Accelerator::Emu),
        |s| s.plan.hmx_policy = blake3::hash(b"changed policy"),
    ];
    for (i, change) in changes.into_iter().enumerate() {
        let error = router
            .reload(i as u64 + 2, &[], || {
                let mut candidate = mini_batch_engine();
                change(Arc::get_mut(&mut candidate.graph.shared).unwrap());
                Ok((42, candidate))
            })
            .unwrap_err();
        assert_eq!(error, "incompatible Nano reload");
        assert_eq!(router.phase().unwrap(), Phase::Serving);
    }
}

#[cfg(all(test, feature = "testkit"))]
#[test]
fn unwinding_loader_allows_retry() {
    use super::mini::mini_batch_engine;
    let router = ReloadableNemo::new(mini_batch_engine().shared(), 1, 42);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        router.reload(2, &[1, 2], || panic!("loader failed"))
    }));
    assert!(result.is_err());
    assert_eq!(router.phase().unwrap(), Phase::Serving);
    assert_eq!(router.new_session().unwrap().0, 1);
    router
        .reload(3, &[1, 2], || Ok((42, mini_batch_engine())))
        .unwrap();
}

#[cfg(all(test, feature = "testkit"))]
#[test]
fn publish_after_decode_and_drain() {
    use super::mini::mini_batch_engine;
    let router = ReloadableNemo::new(mini_batch_engine().shared(), 1, 42);
    let (_, mut session) = router.new_session().unwrap();
    session.prefill(&[1, 2]).unwrap();
    assert!(router
        .reload(2, &[1, u32::MAX], || Ok((42, mini_batch_engine())))
        .is_err());
    assert_eq!(router.phase().unwrap(), Phase::Serving);
    assert!(router
        .reload(3, &[1, 2], || Ok((43, mini_batch_engine())))
        .is_err());
    router
        .reload(4, &[1, 2], || {
            assert_eq!(router.new_session()?.0, 1);
            Ok((42, mini_batch_engine()))
        })
        .unwrap();
    let (epoch, fresh) = router.new_session().unwrap();
    assert_eq!(epoch, 4);
    assert!(fresh.tokens().is_empty());
    assert_eq!(router.phase().unwrap(), Phase::Draining(1));
    session.decode(3).unwrap();
    assert_eq!(session.tokens(), [1, 2, 3]);
    drop(session);
    assert_eq!(router.phase().unwrap(), Phase::Serving);
}
