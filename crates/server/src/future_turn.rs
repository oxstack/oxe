//! One in-flight file read and one private, single-use tokenized prefix per model.
//! Capture a bounded clean base, then run all inference on private CPU state.
use super::*;
#[cfg(target_os = "linux")]
use std::path::Component;
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::AtomicU64,
    time::SystemTime,
};

const MAX_FILE: u64 = 256 * 1024;
const MAX_PROMPT: usize = 512 * 1024;

struct Root {
    path: PathBuf,
    dir: File,
}
impl Root {
    fn new(path: &Path) -> Option<Self> {
        if !cfg!(target_os = "linux") || path.as_os_str().is_empty() || !path.is_dir() {
            return None;
        }
        let path = path.canonicalize().ok()?;
        let dir = File::open(&path).ok()?;
        dir.metadata().ok()?.is_dir().then_some(Self { path, dir })
    }
    #[cfg(target_os = "linux")]
    fn open(&self, path: &Path) -> Option<File> {
        use rustix::fs::{openat2, Mode, OFlags, ResolveFlags};
        let rel = if path.is_absolute() {
            path.strip_prefix(&self.path).ok()?
        } else {
            path
        };
        if rel
            .components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return None;
        }
        // Resolve against a pinned descriptor before canonicalizing. A rename or
        // symlink race between a path check and open must never redirect a read.
        let fd = openat2(
            &self.dir,
            rel,
            OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC | OFlags::NOCTTY,
            Mode::empty(),
            ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS | ResolveFlags::NO_XDEV,
        )
        .ok()?;
        use std::os::fd::AsRawFd;
        let canonical = PathBuf::from(format!("/proc/self/fd/{}", fd.as_raw_fd()))
            .canonicalize()
            .ok()?;
        canonical.starts_with(&self.path).then(|| fd.into())
    }
    #[cfg(not(target_os = "linux"))]
    fn open(&self, _: &Path) -> Option<File> {
        let _ = (&self.path, &self.dir);
        None
    }
    fn snapshot(&self, path: &Path, cancelled: impl Fn() -> bool) -> Option<(String, Stamp)> {
        let f = self.open(path)?;
        let before = f.metadata().ok()?;
        if !before.is_file() || before.len() > MAX_FILE {
            return None;
        }
        let mut bytes = Vec::with_capacity(before.len() as usize);
        let mut bounded = (&f).take(MAX_FILE + 1);
        let mut buf = [0; 8192];
        loop {
            if cancelled() {
                return None;
            }
            let n = bounded.read(&mut buf).ok()?;
            if n == 0 {
                break;
            }
            bytes.extend_from_slice(&buf[..n]);
        }
        let after = f.metadata().ok()?;
        let modified = before.modified().ok()?;
        if after.len() != before.len()
            || after.len() != bytes.len() as u64
            || after.modified().ok()? != modified
        {
            return None;
        }
        let stamp = Stamp {
            modified,
            len: before.len(),
            hash: crate::prefix_store::sha256_hex(&bytes),
        };
        Some((String::from_utf8(bytes).ok()?, stamp))
    }
}
#[derive(Debug, PartialEq)]
struct Stamp {
    modified: SystemTime,
    len: u64,
    hash: String,
}

fn call(reply: &Json) -> Option<(PathBuf, String)> {
    let [tc] = reply["tool_calls"].as_array()?.as_slice() else {
        return None;
    };
    let f = &tc["function"];
    if !matches!(
        f["name"].as_str()?,
        "read_file" | "view_file" | "get_file_contents"
    ) {
        return None;
    }
    let parsed;
    let args = if let Some(s) = f["arguments"].as_str() {
        if s.len() > 8192 {
            return None;
        }
        parsed = serde_json::from_str::<Json>(s).ok()?;
        &parsed
    } else {
        &f["arguments"]
    };
    if args.as_object()?.len() != 1 {
        return None;
    }
    let path = args
        .get("path")
        .or_else(|| args.get("file_path"))?
        .as_str()?;
    if path.is_empty() || path.len() > 4096 {
        return None;
    }
    Some((path.into(), tc["id"].as_str()?.to_owned()))
}

pub(super) struct Entry {
    tenant: Tenant,
    session: Option<String>,
    text: String,
    starts: Vec<usize>,
    ends: Vec<usize>,
    pub(super) tokens: Vec<Token>,
    pub(super) at: Vec<Option<usize>>,
    pub(super) future: Option<Arc<FuturePrefix>>,
    _snapshot: Stamp,
}
#[derive(Default)]
struct Slot {
    epoch: u64,
    busy: bool,
    ready: Option<Entry>,
    issued: std::sync::Weak<FuturePrefix>,
}
pub(super) struct FutureTurn {
    root: Root,
    slot: Mutex<Slot>,
    scheduled: AtomicU64,
    tokenized: AtomicU64,
    kv: Arc<Promotions>,
    discarded: AtomicU64,
    cancelled: AtomicU64,
}
impl FutureTurn {
    pub(super) fn from_env() -> Option<Self> {
        if std::env::var("OXE_FUTURE_TURN").as_deref() != Ok("1") {
            return None;
        }
        Some(Self::new(Root::new(Path::new(&std::env::var_os(
            "OXE_FUTURE_TURN_ROOT",
        )?))?))
    }
    fn new(root: Root) -> Self {
        Self {
            root,
            slot: Mutex::default(),
            scheduled: 0.into(),
            tokenized: 0.into(),
            kv: Arc::default(),
            discarded: 0.into(),
            cancelled: 0.into(),
        }
    }
    pub(super) fn counters(&self) -> Json {
        use Ordering::Relaxed;
        json!({
            "future_turn_scheduled":self.scheduled.load(Relaxed),
            "future_turn_promoted":self.kv.count.load(Relaxed),
            "future_turn_tokens_saved":self.kv.tokens.load(Relaxed),
            "future_turn_discarded":self.discarded.load(Relaxed),
            "future_turn_cancelled":self.cancelled.load(Relaxed),
            "future_turn_tokenization_hits":self.tokenized.load(Relaxed),
        })
    }
    pub(super) fn interrupt(&self, clear: bool) {
        let mut s = self.slot.lock().unwrap();
        s.epoch = s.epoch.wrapping_add(1);
        if clear && s.ready.take().is_some() {
            self.discarded.fetch_add(1, Ordering::Relaxed);
        }
    }
    // State owns exactly one tokenizer, model and backend. Only strict requests
    // may use this entry. Recompute template marks and echo from the real request.
    pub(super) fn take(
        &self,
        tenant: Tenant,
        session: Option<&str>,
        text: &str,
        starts: &[usize],
        ends: &[usize],
    ) -> Option<Entry> {
        let e = {
            let mut s = self.slot.lock().unwrap();
            let e = s.ready.take()?;
            if let Some(kv) = &e.future {
                s.issued = Arc::downgrade(kv);
            }
            e
        };
        if tenant != e.tenant
            || session != e.session.as_deref()
            || e.text != text
            || e.starts != starts
            || e.ends != ends
        {
            self.discarded.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        self.tokenized.fetch_add(1, Ordering::Relaxed);
        Some(e)
    }
}

pub(super) fn schedule<E: Engine>(
    st: &Arc<State<E>>,
    mut body: Json,
    reply: Json,
    req: u64,
    tenant: Tenant,
    session: Option<String>,
) {
    let Some(ft) = &st.future_turn else { return };
    let Some((path, id)) = call(&reply) else {
        return;
    };
    let epoch = {
        let mut s = ft.slot.lock().unwrap();
        if st.shutting_down.load(Ordering::SeqCst)
            || s.busy
            || s.ready.is_some()
            || s.issued.strong_count() != 0
            || st.reqs.load(Ordering::SeqCst) != req
        {
            return;
        }
        s.busy = true;
        s.epoch
    };
    ft.scheduled.fetch_add(1, Ordering::Relaxed);
    let st = st.clone();
    let work = st.begin_work();
    tokio::task::spawn_blocking(move || {
        let _work = work;
        let ft = st.future_turn.as_ref().unwrap();
        let cancelled = || {
            st.shutting_down.load(Ordering::SeqCst)
                || st.reqs.load(Ordering::SeqCst) != req
                || ft.slot.lock().unwrap().epoch != epoch
        };
        let build = || {
            if cancelled() {
                return None;
            }
            let (content, stamp) = ft.root.snapshot(&path, cancelled)?;
            let messages = body["messages"].as_array_mut()?;
            if messages.len() > 512 {
                return None;
            }
            messages.push(reply);
            messages.push(json!({"role":"tool","tool_call_id":id,"content":content}));
            if cancelled() {
                return None;
            }
            let pc = prepare_chat(&st, &body).ok()?;
            let text = pc.applied.prompt;
            if text.len() > MAX_PROMPT || cancelled() {
                return None;
            }
            let (starts, ends) =
                chat::request::template_marks(st.tmpl.as_ref()?, &pc.inputs, &text).ok()??;
            let mut cuts: Vec<_> = starts.iter().chain(&ends).copied().collect();
            cuts.sort_unstable();
            cuts.dedup();
            if cancelled() {
                return None;
            }
            let (tokens, at) = st
                .tok
                .encode_cuts(&text, st.add_special(&text), true, &cuts);
            if tokens.len() >= st.n_ctx {
                return None;
            }
            let boundaries: Vec<_> = starts
                .iter()
                .filter_map(|b| at[cuts.binary_search(b).ok()?])
                .collect();
            let future = FuturePrefix::stage(&st, &tokens, &boundaries, &cancelled, ft.kv.clone())
                .map(Arc::new);
            Some(Entry {
                future,
                tenant,
                session,
                text,
                starts,
                ends,
                tokens,
                at,
                _snapshot: stamp,
            })
        };
        let entry = build();
        let mut s = ft.slot.lock().unwrap();
        s.busy = false;
        if s.epoch != epoch || st.reqs.load(Ordering::SeqCst) != req {
            ft.cancelled.fetch_add(1, Ordering::Relaxed);
        } else if let Some(e) = entry {
            s.ready = Some(e)
        } else {
            ft.discarded.fetch_add(1, Ordering::Relaxed);
        }
    });
}

#[derive(Default)]
struct Promotions {
    count: AtomicU64,
    tokens: AtomicU64,
}

/// A one-request checkpoint produced by a private CPU engine. Both state buffers
/// are generated locally and never deserialized from a client or a file.
pub struct FuturePrefix {
    pub(super) tokens: Vec<Token>,
    identity: (String, String, usize),
    pos: usize,
    base: Vec<u8>,
    state: Vec<u8>,
    logits: Vec<f32>,
    saved: Arc<Promotions>,
}
impl std::fmt::Debug for FuturePrefix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FuturePrefix")
            .field("positions", &self.tokens.len())
            .finish_non_exhaustive()
    }
}
impl FuturePrefix {
    fn identity<E: Engine>(w: &Worker<E>) -> Option<(String, String, usize)> {
        Some((w.engine.state_id()?, w.engine.arith_id(), w.ubatch))
    }
    fn stage<E: Engine>(
        st: &State<E>,
        tokens: &[Token],
        boundaries: &[usize],
        cancel: &dyn Fn() -> bool,
        saved: Arc<Promotions>,
    ) -> Option<Self> {
        if cancel() {
            return None;
        }
        let mut w = st.worker.try_lock().ok()?;
        let pos = w.engine.n_past();
        // Guess a single scheduled segment. Only the real planner can
        // authorize this split, at the actual prefill call below.
        let end = if w.msg_split {
            boundaries
                .iter()
                .copied()
                .find(|&i| i > pos)
                .unwrap_or(tokens.len())
        } else {
            tokens.len()
        };
        let tokens = tokens.get(..end)?;
        let suffix = tokens.get(pos..)?;
        if !(2..=256).contains(&suffix.len())
            || w.cache.strict_taint_pos().is_some()
            || w.cache.tokens != tokens[..pos]
            || !w.cache.clean
            || w.engine.state_size_hint() > 16 << 20
            || suffix.iter().any(|&id| id as usize >= w.engine.n_vocab())
        {
            return None;
        }
        let job = w.engine.future_job(suffix.len())?;
        let identity = Self::identity(&w)?;
        let base = w.engine.save_state_vec().ok()?;
        drop(w);
        if cancel() {
            return None;
        }
        let (state, logits) = job(&base, suffix, cancel)?;
        if cancel() || logits.len() != st.n_vocab || !logits.iter().all(|x| x.is_finite()) {
            return None;
        }
        Some(Self {
            identity,
            tokens: tokens.to_vec(),
            pos,
            base,
            state,
            logits,
            saved,
        })
    }
    pub(crate) fn promote<E: Engine>(
        &self,
        w: &mut Worker<E>,
        chunk: &[Token],
    ) -> crate::engine::Result<Option<Vec<f32>>> {
        if w.engine.n_past() != self.pos
            || !w.cache.clean
            || w.cache.strict_taint_pos().is_some()
            || w.cache.tokens != self.tokens[..self.pos]
            || chunk != &self.tokens[self.pos..]
            || Self::identity(w).as_ref() != Some(&self.identity)
            || w.engine.future_job(chunk.len()).is_none()
            || w.engine.state_size_hint() > 16 << 20
            || w.engine.save_state_vec().ok().as_ref() != Some(&self.base)
        {
            return Ok(None);
        }
        w.engine
            .load_state(&mut self.state.as_slice(), self.tokens.len())?;
        self.saved.count.fetch_add(1, Ordering::Relaxed);
        self.saved
            .tokens
            .fetch_add(chunk.len() as u64, Ordering::Relaxed);
        Ok(Some(self.logits.clone()))
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn exact_checkpoint_only_and_rollback_free_misses() {
        let st = crate::tests_echo::state_with_tokenizer(
            crate::tests_echo::synth_tokenizer(),
            vec![],
            false,
        );
        let tokens = [4, 6, 8, 10, 12];
        {
            let mut w = st.lock_worker();
            w.engine.prefill(&tokens[..2]).unwrap();
            w.cache.appended(&tokens[..2]);
        }
        let saved = Arc::new(Promotions::default());
        assert!(FuturePrefix::stage(&st, &tokens, &[], &|| true, saved.clone()).is_none());
        let mut f = FuturePrefix::stage(&st, &tokens, &[], &|| false, saved.clone()).unwrap();
        let mut w = st.lock_worker();
        let original = w.engine.save_state_vec().unwrap();
        let tail = &tokens[2..];
        assert!(f.promote(&mut w, &[8, 10, 13]).unwrap().is_none());
        f.identity.1.push('x');
        assert!(f.promote(&mut w, tail).unwrap().is_none());
        f.identity.1.pop();
        w.cache.clean = false;
        assert!(f.promote(&mut w, tail).unwrap().is_none());
        w.cache.clean = true;
        f.base[0] ^= 1;
        assert!(f.promote(&mut w, tail).unwrap().is_none());
        f.base[0] ^= 1;
        assert_eq!(w.engine.save_state_vec().unwrap(), original);
        assert_eq!(saved.tokens.load(Ordering::Relaxed), 0);
        let logits = f.promote(&mut w, tail).unwrap().unwrap();
        assert_eq!(saved.tokens.load(Ordering::Relaxed), 3);
        assert_eq!(w.engine.tokens, tokens);
        let mut serial = crate::engine::StubEngine::new(
            st.n_ctx,
            st.n_vocab,
            w.engine.eos,
            w.engine.default_script.clone(),
        );
        serial.prefill(&tokens[..2]).unwrap();
        assert_eq!(logits, serial.prefill(tail).unwrap());
        assert_eq!(
            serial.save_state_vec().unwrap(),
            w.engine.save_state_vec().unwrap()
        );
    }
    #[test]
    fn real_prefill_planner_consumes_exact_private_checkpoint() {
        let st = crate::tests_echo::state_with_tokenizer(
            crate::tests_echo::synth_tokenizer(),
            vec![],
            false,
        );
        let prompt = [4, 6, 8, 10, 12, 14, 16, 18];
        let saved = Arc::new(Promotions::default());
        let f = FuturePrefix::stage(&st, &prompt, &[], &|| false, saved.clone()).unwrap();
        let gp = GenParams {
            future_prefix: Some(Arc::new(f)),
            n_predict: 1,
            ..Default::default()
        };
        let mut w = st.lock_worker();
        let got = w.generate(&st.tok, &prompt, &gp, &mut |_| true).unwrap();
        assert_eq!(got.tokens, w.engine.default_script);
        assert_eq!(saved.tokens.load(Ordering::Relaxed), 8);
        assert_eq!(w.engine.tokens, prompt);
    }
    #[test]
    fn arrival_invalidates_in_flight_generation() {
        let tmp = tempfile::tempdir().unwrap();
        let mut st = crate::tests_echo::state_with_tokenizer(
            crate::tests_echo::synth_tokenizer(),
            vec![],
            false,
        );
        Arc::get_mut(&mut st).unwrap().future_turn =
            Some(FutureTurn::new(Root::new(tmp.path()).unwrap()));
        let ft = st.future_turn.as_ref().unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            // Hold the sole blocking thread until the new request arrives.
            let (release, held) = std::sync::mpsc::channel();
            let guard = tokio::task::spawn_blocking(move || held.recv().unwrap());
            for _ in 0..3 {
                schedule(
                    &st,
                    json!({"messages":[]}),
                    reply("read_file"),
                    st.reqs.load(Ordering::SeqCst),
                    Tenant::LocalLoopback,
                    None,
                );
            }
            assert_eq!(ft.scheduled.load(Ordering::Relaxed), 1);
            ft.interrupt(false);
            release.send(()).unwrap();
            guard.await.unwrap();
            tokio::task::spawn_blocking(|| {}).await.unwrap();
        });
        assert_eq!(ft.cancelled.load(Ordering::Relaxed), 1);
        assert!(ft.slot.lock().unwrap().ready.is_none());
    }
    #[test]
    fn file_boundary_and_snapshot() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("root");
        fs::create_dir(&dir).unwrap();
        let root = Root::new(&dir).unwrap();
        let outside = tmp.path().join("secret");
        fs::write(&outside, b"secret").unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("link")).unwrap();
        fs::write(dir.join("large"), vec![0; MAX_FILE as usize + 1]).unwrap();
        for path in [
            Path::new("../secret"),
            &outside,
            Path::new("link"),
            Path::new("large"),
            Path::new("."),
        ] {
            assert!(root.snapshot(path, || false).is_none(), "{path:?}");
        }
        fs::write(dir.join("src"), b"abc").unwrap();
        let (body, stamp) = root.snapshot(Path::new("src"), || false).unwrap();
        assert_eq!(body, "abc");
        assert_eq!(stamp.len, 3);
        assert!(root.snapshot(Path::new("src"), || true).is_none());
        fs::write(dir.join("src"), b"xyz").unwrap();
        assert_ne!(
            root.snapshot(&dir.join("src"), || false).unwrap().1.hash,
            stamp.hash
        );
    }
    fn reply(name: &str) -> Json {
        json!({"role":"assistant","content":"","tool_calls":[{"type":"function","id":"call_1","function":{"name":name,"arguments":"{\"path\":\"src\"}"}}]})
    }
    #[test]
    fn explicit_read_only_calls() {
        assert!(call(&reply("shell")).is_none());
        assert!(call(&reply("read_file")).is_some());
        let mut msg = reply("view_file");
        msg["tool_calls"][0]["function"]["arguments"] = json!({"file_path":"src"});
        assert!(call(&msg).is_some());
        msg["tool_calls"][0]["function"]["arguments"]["command"] = json!("ls");
        assert!(call(&msg).is_none());
    }
    #[tokio::test]
    async fn private_prefix_one_shot() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(tmp.path().join("src"), "fn hello() {}").unwrap();
        let mut st = crate::tests_echo::state_with_tokenizer(
            crate::tests_echo::synth_tokenizer(),
            vec![],
            false,
        );
        Arc::get_mut(&mut st).unwrap().future_turn =
            Some(FutureTurn::new(Root::new(tmp.path()).unwrap()));
        let ft = st.future_turn.as_ref().unwrap();
        let body = json!({"messages":[{"role":"user","content":"inspect src"}]});
        let reply = reply("read_file");
        let mut next = body.clone();
        let msgs = next["messages"].as_array_mut().unwrap();
        msgs.push(reply.clone());
        msgs.push(json!({"role":"tool","tool_call_id":"call_1","content":"fn hello() {}"}));
        let pc = prepare_chat(&st, &next).ok().unwrap();
        assert!(!st.render(&pc, false).tokens.is_empty());
        for (tenant, session, change) in [
            (2, "a", false),
            (1, "b", false),
            (1, "a", true),
            (1, "a", false),
        ] {
            schedule(
                &st,
                body.clone(),
                reply.clone(),
                st.reqs.load(Ordering::SeqCst),
                Tenant::KeyHash(1),
                Some("a".into()),
            );
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while ft.slot.lock().unwrap().busy {
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap();
            assert!(ft.slot.lock().unwrap().ready.is_some());
            assert!(st.tok_cut_cache.lock().unwrap().is_empty());
            let mut request = next.clone();
            if change {
                request["messages"][2]["content"] = json!("fn hello() {1}");
            }
            let pc = prepare_chat(&st, &request).ok().unwrap();
            let got = st.render_for(&pc, false, Some((Tenant::KeyHash(tenant), Some(session))));
            assert_eq!(got.tokens, st.render(&pc, false).tokens);
            assert!(!ft.slot.lock().unwrap().busy);
            assert!(ft.slot.lock().unwrap().ready.is_none());
        }
        assert_eq!(ft.tokenized.load(Ordering::Relaxed), 1);
        assert_eq!(ft.kv.tokens.load(Ordering::Relaxed), 0);
        assert_eq!(ft.discarded.load(Ordering::Relaxed), 3);
        assert!(st.lock_worker().engine.tokens.is_empty());
    }
}
