//! CACHE-PERFECT P2b: the `OxeEngine` snapshot glue (snap_save / snap_save_live / snap_load,
//! kv_rows_*) and the MTP driver through the state store, on the tiny synthetic hybrid model
//! (`model::testkit`, no real weights; the weight cache goes to a temp dir, never HOME).
//!
//! G3: a resume from disk with MTP on is exact INCLUDING the draft state: the snapshot carries
//! the driver's q, the pending catch-up pairs and h_prev, so the resumed engine has the same
//! `save_state` bytes (which hold the MTP driver export) as the uninterrupted one, decodes the same
//! tokens with the same draft / accept counters, and a RAM restore of the same checkpoint equals
//! the disk load.

#[cfg(target_arch = "aarch64")]
use crate::engine::Engine;
#[cfg(target_arch = "aarch64")]
use crate::oxe_engine::OxeEngine;
#[cfg(target_arch = "aarch64")]
use crate::state_store::{chain, snap_key, Identity, Manifest, Plan, SnapRef, StateStore, BLOCK};
#[cfg(target_arch = "aarch64")]
use std::path::Path;
#[cfg(target_arch = "aarch64")]
use std::path::PathBuf;

#[cfg(target_arch = "aarch64")]
fn cpus() -> Vec<usize> {
    let n = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    vec![n - 1]
}

#[cfg(target_arch = "aarch64")]
fn engine(model: &Path, cache: &Path, depth: usize) -> OxeEngine {
    OxeEngine::open_cache(
        model,
        None,
        &cpus(),
        None,
        64,
        2048,
        depth,
        Some(cache.to_path_buf()),
    )
    .unwrap()
}

/// Greedy decode of `steps` engine calls from token `t`: the tokens, the final state bytes and the
/// (drafted, accepted) counters since the start.
#[cfg(target_arch = "aarch64")]
fn run(e: &mut OxeEngine, mut t: u32, steps: usize) -> (Vec<u32>, Vec<u8>, (u64, u64)) {
    let c0 = e.spec_counters();
    let mut out = Vec::new();
    for _ in 0..steps {
        out.push(t);
        match e.decode_spec_argmax(t).unwrap() {
            Some((extra, g)) => {
                out.extend(&extra);
                t = *g.last().unwrap();
            }
            None => t = e.decode_argmax(t).unwrap(),
        }
    }
    let mut st = Vec::new();
    e.save_state(&mut st).unwrap();
    let c1 = e.spec_counters();
    (out, st, (c1.0 - c0.0, c1.1 - c0.1))
}

#[cfg(target_arch = "aarch64")]
fn state(e: &mut OxeEngine) -> Vec<u8> {
    let mut b = Vec::new();
    e.save_state(&mut b).unwrap();
    b
}

#[cfg(target_arch = "aarch64")] // the model engine (O-174: x86_64 builds the stub engine only)
#[test]
fn oxe_snapshot_glue_and_mtp_driver_resume_exactly_from_the_state_store() {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("oxe-p2b-oxestate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("cache")).unwrap();
    std::fs::set_permissions(
        dir.join("cache"),
        std::os::unix::fs::PermissionsExt::from_mode(0o700),
    )
    .unwrap();
    let model = dir.join("mini-mtp.gguf");
    model::testkit::mini_model_ext(&model, true);
    // the mini model's sha is taken from the environment (model tests do the same)
    std::env::set_var("OXE_MODEL_SHA256", "1".repeat(64));
    let a: Vec<u32> = (0..700).map(|i| (i * 13 + 7) % 64).collect();
    for depth in [0usize, 2] {
        let mut src = engine(&model, &dir.join("cache"), depth);
        // a turn checkpoint at 600 (taken while prefilling, as cache.rs does), the head at 700
        src.prefill(&a[..600]).unwrap();
        let turn = src.snapshot().unwrap();
        src.prefill(&a[600..]).unwrap();
        assert_eq!(src.n_past(), 700);
        let root = dir.join(format!("store-{depth}"));
        let id = Identity::new(
            "sha256:mini",
            &src.state_id().unwrap(),
            64,
            &src.arith_id(),
            "b",
            false,
        );
        let mut st = StateStore::open(&root, id, 1 << 40, 3600, true).unwrap();
        st.min_free_bytes = 0;
        st.min_mem_bytes = 0;
        let hs = chain(&st.ident.hash, &a);
        let mut buf = Vec::new();
        let blocks: Vec<(String, String)> = (0..2)
            .map(|i| {
                (
                    hs[i].clone(),
                    st.write_block(&mut src, &hs[i], i, &mut buf).unwrap(),
                )
            })
            .collect();
        // head: straight from the live buffers (snap_save_live, the shutdown path); turn: a RAM checkpoint
        let hk = snap_key(&st.ident.hash, &hs, &a, 700);
        let (hc, hb) = st.write_snap(&mut src, &hk, 700, None).unwrap();
        let tk = snap_key(&st.ident.hash, &hs, &a, 600);
        let (tc, tb) = st.write_snap(&mut src, &tk, 600, Some(&turn)).unwrap();
        let snap = |pos: usize, key: &str, c: &str, bytes: u64| SnapRef {
            pos,
            class: "turn".into(),
            key: key.into(),
            c: c.into(),
            clean: false,
            bytes,
        };
        let (head_ref, turn_ref) = (snap(700, &hk, &hc, hb), snap(600, &tk, &tc, tb));
        st.put_manifest(Manifest {
            sid: "0".repeat(32),
            hint: None,
            owners: vec![],
            created: 0,
            atime: crate::state_store::now_s(),
            n_tokens: 700,
            blocks: blocks.clone(),
            snaps: vec![turn_ref.clone(), head_ref.clone()],
        })
        .unwrap();
        // the uninterrupted references: from the head, and a RAM restore of the turn checkpoint
        let want_head_state = state(&mut src);
        let want_head = run(&mut src, 5, 12);
        // (back to 700 for the turn reference: reload the engine from its own head)
        let mut ram = engine(&model, &dir.join("cache"), depth);
        st.load(
            &mut ram,
            &Plan {
                sid: "0".repeat(32),
                blocks: blocks.clone(),
                snap: head_ref.clone(),
            },
        )
        .unwrap();
        ram.restore(&turn).unwrap();
        let want_turn_state = state(&mut ram);
        let want_turn = run(&mut ram, 5, 12);
        for (r, want_state, want) in [
            (&head_ref, &want_head_state, &want_head),
            (&turn_ref, &want_turn_state, &want_turn),
        ] {
            let mut dst = engine(&model, &dir.join("cache"), depth);
            // a used engine: the load must not depend on what was there
            dst.prefill(&a[..300].iter().map(|x| (x + 1) % 64).collect::<Vec<_>>())
                .unwrap();
            let plan = Plan {
                sid: "0".repeat(32),
                blocks: blocks[..r.pos / BLOCK].to_vec(),
                snap: r.clone(),
            };
            st.load(&mut dst, &plan).unwrap();
            assert_eq!(dst.n_past(), r.pos);
            assert!(
                state(&mut dst) == *want_state,
                "depth {depth} pos {}: state bytes (incl. the MTP driver export) differ",
                r.pos
            );
            let got = run(&mut dst, 5, 12);
            assert_eq!(got.0, want.0, "depth {depth} pos {}: tokens", r.pos);
            assert!(
                got.1 == want.1,
                "depth {depth} pos {}: state after decoding",
                r.pos
            );
            assert_eq!(
                got.2, want.2,
                "depth {depth} pos {}: MTP drafted / accepted (the draft state) differ",
                r.pos
            );
            if depth > 0 {
                assert!(want.2 .0 > 0, "MTP drafted");
            }
        }
        // a snapshot of the other MTP setting is refused (never a silent wrong draft state)
        let mut other = engine(&model, &dir.join("cache"), if depth == 0 { 2 } else { 0 });
        let plan = Plan {
            sid: "0".repeat(32),
            blocks: blocks.clone(),
            snap: head_ref.clone(),
        };
        assert!(st.load(&mut other, &plan).is_err());
    }
    std::env::remove_var("OXE_MODEL_SHA256");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn oxe_engine_runs_minicpm5_and_snapshots_roundtrip() {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("oxe-minicpm5-server-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("cache")).unwrap();
    std::fs::set_permissions(
        dir.join("cache"),
        std::os::unix::fs::PermissionsExt::from_mode(0o700),
    )
    .unwrap();
    let model = dir.join("mini-minicpm5.gguf");
    model::testkit::mini_minicpm5_model(&model);
    let mut eng = engine(&model, &dir.join("cache"), 0);
    let prompt: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % 64).collect();
    let l1 = eng.prefill(&prompt[..8]).unwrap().to_vec();
    assert!(l1.iter().all(|v| v.is_finite()));
    let snap = eng.snapshot().unwrap();
    let l2 = eng.prefill(&prompt[8..]).unwrap().to_vec();
    let tok_a = eng.decode_argmax(3).unwrap();
    let st_a = state(&mut eng);

    eng.restore(&snap).unwrap();
    let l2_b = eng.prefill(&prompt[8..]).unwrap().to_vec();
    let tok_b = eng.decode_argmax(3).unwrap();
    assert_eq!(l2, l2_b);
    assert_eq!(tok_a, tok_b);
    assert_eq!(st_a, state(&mut eng));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn chat_render_does_not_double_bos_when_template_emits_bos() {
    use crate::generate::Worker;
    use crate::service::{handle, Config, Reply, State};
    use std::collections::HashMap;
    use std::sync::Arc;
    use tokenizer::gguf_meta::Meta;
    let strings =
        |words: &[&str]| Meta::Array(words.iter().map(|s| Meta::Str(s.to_string())).collect());
    let types = |ts: &[i64]| Meta::Array(ts.iter().map(|&t| Meta::Int(t)).collect());
    let tmpl = concat!(
        "{{- bos_token }}",
        "{%- for m in messages %}",
        "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}",
        "{%- endfor %}",
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
    );
    let md = HashMap::from([
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::Str("minicpm5".into())),
        (
            "tokenizer.ggml.tokens".into(),
            strings(&[
                "<s>",
                "</s>",
                "<|im_start|>",
                "<|im_end|>",
                "user",
                "assistant",
                "hi",
                "Ċ",
            ]),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            types(&[3, 3, 3, 3, 1, 1, 1, 1]),
        ),
        ("tokenizer.ggml.merges".into(), strings(&[])),
        ("tokenizer.ggml.bos_token_id".into(), Meta::UInt(0)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::UInt(1)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(true)),
        ("tokenizer.chat_template".into(), Meta::Str(tmpl.into())),
    ]);
    let tok = tokenizer::Tokenizer::from_metadata(&md).unwrap();
    assert!(tok.add_bos);
    assert_eq!(tok.bos, Some(0));
    let eng = crate::engine::StubEngine::new(256, tok.n_vocab(), 1, vec![6]);
    let cfg = Config {
        model_name: "minicpm5".into(),
        fast_alias: None,
        model_path: "/m.gguf".into(),
        chat_opts: chat::ServerChatOptions::default(),
        fingerprint: "oxe-test".into(),
        slots: false,
        idle_reprefill: false,
        engine_status: None,
    };
    let st = Arc::new(State::new(cfg, tok, Worker::new(eng, 4)).unwrap());
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1
    });
    let Reply::Json(code, v) = handle(
        st,
        "POST",
        "/v1/chat/completions",
        "",
        &serde_json::to_vec(&body).unwrap(),
    )
    .await
    else {
        panic!("expected JSON reply");
    };
    assert_eq!(code, 200, "resp: {v}");
    // Prompt tokens should have a SINGLE BOS (0), not double [0, 0, ...]
    // Tokens: <s>(0), <|im_start|>(2), user(4), \n(7), hi(6), <|im_end|>(3), \n(7), <|im_start|>(2), assistant(5), \n(7) = 10
    assert_eq!(v["usage"]["prompt_tokens"], 10, "resp: {v}");
}

#[cfg(target_arch = "aarch64")]
#[test]
fn oxe_engine_dspark_lossless_parity_and_rewind() {
    use crate::engine::Engine;
    use crate::oxe_engine::OxeEngine;
    use crate::sampling::argmax;

    let dir = std::env::temp_dir().join(format!("oxe-srv-dspark-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("minicpm5.gguf");
    let draft = dir.join("minicpm5-dspark.gguf");
    model::testkit::mini_minicpm5_model(&target);
    model::testkit::mini_dspark_model(&draft);

    let prompt = [2u32, 7, 13, 19, 29, 31];
    let n_gen = 20usize;

    // Plain baseline OxeEngine
    let mut base = OxeEngine::open_cache(
        &target,
        None,
        &[0, 1],
        None,
        16,
        512,
        0,
        Some(dir.join("cache-base")),
    )
    .unwrap();
    let mut tok = argmax(base.prefill(&prompt).unwrap());
    let mut base_toks = vec![tok];
    while base_toks.len() < n_gen {
        tok = base.decode_argmax(tok).unwrap();
        base_toks.push(tok);
    }

    // DSpark OxeEngine (auto-detected via general.architecture == "dflash")
    let mut spec = OxeEngine::open_cache(
        &target,
        Some(&draft),
        &[0, 1],
        None,
        16,
        512,
        7,
        Some(dir.join("cache-spec")),
    )
    .unwrap();
    assert_eq!(spec.spec_max_depth(), 7);
    assert!(spec
        .mtp_identity()
        .unwrap_or("")
        .starts_with("dspark:minicpm5-dspark.gguf:"));

    let mut next = argmax(spec.prefill(&prompt).unwrap());
    let mut spec_toks = vec![next];
    while spec_toks.len() < n_gen {
        let (extra, g) = spec.decode_spec_argmax(next).unwrap().unwrap();
        assert_eq!(extra.len() + 1, g.len());
        for &t in &g {
            if spec_toks.len() < n_gen {
                spec_toks.push(t);
            }
        }
        next = *g.last().unwrap();
    }
    assert_eq!(spec_toks, base_toks, "OxeEngine DSpark diverged from plain");
    assert!(spec.spec_counters().0 > 0);

    // Also verify decode_spec + spec_rewind + snapshot/restore stay synced.
    let snap = spec.snapshot().unwrap();
    let p_snap = spec.n_past();
    let (_extra, rows) = spec.decode_spec(next).unwrap().unwrap();
    assert!(!rows.is_empty());
    spec.spec_rewind(1).unwrap();
    assert_eq!(spec.n_past(), p_snap + 1);
    spec.restore(&snap).unwrap();
    assert_eq!(spec.n_past(), p_snap);

    // Verify full DSpark 5-layer KV persistence across `save_state`/`load_state` AND
    // segmented `kv_rows_save`/`snap_save_live`/`kv_rows_load`/`snap_load`!
    let mut state_bytes = Vec::new();
    spec.save_state(&mut state_bytes).unwrap();
    let mut kv_bytes = Vec::new();
    spec.kv_rows_save(0, p_snap, &mut kv_bytes).unwrap();
    assert_eq!(kv_bytes.len(), p_snap * spec.kv_row_bytes());
    let mut snap_bytes = Vec::new();
    spec.snap_save_live(&mut snap_bytes).unwrap();

    // Reference continuation from live `spec`
    let mut live_cont = Vec::new();
    let mut cur = next;
    for _ in 0..4 {
        let (_extra, g) = spec.decode_spec_argmax(cur).unwrap().unwrap();
        live_cont.extend_from_slice(&g);
        cur = *g.last().unwrap();
    }

    // 1. Restore via monolithic `load_state` on a freshly reset engine: DSpark MUST stay active!
    let mut restored_state = OxeEngine::open_cache(
        &target,
        Some(&draft),
        &[0, 1],
        None,
        16,
        512,
        7,
        Some(dir.join("cache-spec")),
    )
    .unwrap();
    restored_state
        .load_state(&mut &state_bytes[..], p_snap)
        .unwrap();
    assert_eq!(restored_state.n_past(), p_snap);
    let c0 = restored_state.spec_counters();
    let mut st_cont = Vec::new();
    let mut cur = next;
    for _ in 0..4 {
        let (_extra, g) = restored_state.decode_spec_argmax(cur).unwrap().unwrap();
        st_cont.extend_from_slice(&g);
        cur = *g.last().unwrap();
    }
    assert_eq!(
        st_cont, live_cont,
        "DSpark load_state continuation diverged"
    );
    assert!(
        restored_state.spec_counters().0 > c0.0,
        "DSpark was disabled after load_state!"
    );

    // 2. Restore via segmented `kv_rows_load` + `snap_load`: DSpark MUST stay active!
    let mut restored_snap = OxeEngine::open_cache(
        &target,
        Some(&draft),
        &[0, 1],
        None,
        16,
        512,
        7,
        Some(dir.join("cache-spec")),
    )
    .unwrap();
    restored_snap
        .kv_rows_load(0, p_snap, &mut &kv_bytes[..])
        .unwrap();
    restored_snap
        .snap_load(&mut &snap_bytes[..], p_snap)
        .unwrap();
    assert_eq!(restored_snap.n_past(), p_snap);
    let c0 = restored_snap.spec_counters();
    let mut sn_cont = Vec::new();
    let mut cur = next;
    for _ in 0..4 {
        let (_extra, g) = restored_snap.decode_spec_argmax(cur).unwrap().unwrap();
        sn_cont.extend_from_slice(&g);
        cur = *g.last().unwrap();
    }
    assert_eq!(sn_cont, live_cont, "DSpark snap_load continuation diverged");
    assert!(
        restored_snap.spec_counters().0 > c0.0,
        "DSpark was disabled after snap_load!"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Wave 5B Deliverable 2: `prefill_quiet` stays on `prefill_state_only` with DSpark enabled
/// (capturing hidden taps without running intermediate `lm_head`) AND defers DSpark's 5-layer
/// prompt K/V projection past Token #1 (`0.0 ms` speculative TTFT overhead), flushing before
/// Token #2's `draft_block` with 100% bit-identical greedy parity.
#[cfg(target_arch = "aarch64")]
#[test]
fn oxe_engine_dspark_zero_ttft_deferred_prefill_and_quiet_state_only() {
    use crate::engine::Engine;
    use crate::oxe_engine::OxeEngine;
    use crate::sampling::argmax;

    let dir = std::env::temp_dir().join(format!("oxe-srv-dspark-defer-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("minicpm5.gguf");
    let draft = dir.join("minicpm5-dspark.gguf");
    model::testkit::mini_minicpm5_model(&target);
    model::testkit::mini_dspark_model(&draft);

    // 24-token prompt split across quiet intermediate chunk (16) + final tail chunk (8).
    let prompt: Vec<u32> = (0..24).map(|i| (i * 5 + 3) % 60 + 1).collect();
    let n_gen = 20usize;

    // Plain baseline OxeEngine
    let mut base = OxeEngine::open_cache(
        &target,
        None,
        &[0, 1],
        None,
        16,
        512,
        0,
        Some(dir.join("cache-base")),
    )
    .unwrap();
    base.prefill_quiet(&prompt[..16]).unwrap();
    let mut tok = argmax(base.prefill(&prompt[16..]).unwrap());
    let mut base_toks = vec![tok];
    while base_toks.len() < n_gen {
        tok = base.decode_argmax(tok).unwrap();
        base_toks.push(tok);
    }

    // DSpark OxeEngine: prefill_quiet + prefill must defer K/V projection (materialized == 0).
    let mut spec = OxeEngine::open_cache(
        &target,
        Some(&draft),
        &[0, 1],
        None,
        16,
        512,
        7,
        Some(dir.join("cache-spec")),
    )
    .unwrap();
    spec.prefill_quiet(&prompt[..16]).unwrap();
    assert_eq!(
        spec.dspark_kv_lens(),
        Some((0, 16)),
        "intermediate prefill_quiet must queue taps without eager DSpark K/V projection"
    );
    let mut next = argmax(spec.prefill(&prompt[16..]).unwrap());
    assert_eq!(
        spec.dspark_kv_lens(),
        Some((0, prompt.len())),
        "final prefill must defer DSpark K/V projection past Token #1 (0.0 ms TTFT overhead)"
    );
    assert_eq!(next, base_toks[0], "Token #1 parity");

    let mut spec_toks = vec![next];
    while spec_toks.len() < n_gen {
        let (extra, g) = spec.decode_spec_argmax(next).unwrap().unwrap();
        assert_eq!(extra.len() + 1, g.len());
        for &t in &g {
            if spec_toks.len() < n_gen {
                spec_toks.push(t);
            }
        }
        next = *g.last().unwrap();
    }
    let (mat_len, log_len) = spec.dspark_kv_lens().unwrap();
    assert!(
        mat_len > 0 && log_len >= prompt.len(),
        "deferred prompt taps must materialize on decode: ({mat_len}, {log_len})"
    );
    assert_eq!(
        spec_toks, base_toks,
        "Zero-TTFT deferred DSpark diverged from plain OxeEngine"
    );
    assert!(spec.spec_counters().0 > 0);

    let _ = std::fs::remove_dir_all(&dir);
}

/// Cross the default DSpark window during chunked prefill and verify that
/// the pending features stay bounded while greedy decoding remains exact.
#[cfg(target_arch = "aarch64")]
#[test]
fn oxe_engine_dspark_long_chunked_prefill_bounds_pending_at_max_ctx() {
    use crate::oxe_engine::OxeEngine;
    use crate::sampling::argmax;

    let dir = std::env::temp_dir().join(format!("oxe-v051-dspark-chunk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("minicpm5.gguf");
    let draft = dir.join("minicpm5-dspark.gguf");
    model::testkit::mini_minicpm5_model(&target);
    model::testkit::mini_dspark_model(&draft);

    let cap = model::dflash::DEFAULT_DSPARK_MAX_CTX;
    let first = cap / 2 + 128;
    let second = 2 * first;
    let prompt: Vec<u32> = (0..second + 100)
        .map(|i| ((i * 11 + 3) % 60) as u32 + 1)
        .collect();
    let mut base = OxeEngine::open_cache(
        &target,
        None,
        &[0, 1],
        Some(&[0, 1, 2, 3]),
        128,
        4096,
        0,
        Some(dir.join("cache-base")),
    )
    .unwrap();
    base.prefill_quiet(&prompt[..first]).unwrap();
    base.prefill_quiet(&prompt[first..second]).unwrap();
    let mut btok = argmax(base.prefill(&prompt[second..]).unwrap());
    let mut base_toks = vec![btok];
    while base_toks.len() < 8 {
        btok = base.decode_argmax(btok).unwrap();
        base_toks.push(btok);
    }

    let mut spec = OxeEngine::open_cache(
        &target,
        Some(&draft),
        &[0, 1],
        Some(&[0, 1, 2, 3]),
        128,
        4096,
        7,
        Some(dir.join("cache-spec")),
    )
    .unwrap();
    spec.prefill_quiet(&prompt[..first]).unwrap();
    assert_eq!(spec.dspark_kv_lens(), Some((0, first)));
    // The second chunk moves the window. Discard the expired prefix while
    // retaining all in-window taps for deferred projection.
    spec.prefill_quiet(&prompt[first..second]).unwrap();
    assert_eq!(spec.dspark_kv_lens(), Some((second - cap, second)));
    let mut next = argmax(spec.prefill(&prompt[second..]).unwrap());
    let (mat_len, log_len) = spec.dspark_kv_lens().unwrap();
    assert_eq!(log_len, prompt.len());
    assert!(
        log_len - mat_len <= model::dflash::DEFAULT_DSPARK_MAX_CTX,
        "pending tokens {} exceeded DEFAULT_DSPARK_MAX_CTX ({})",
        log_len - mat_len,
        model::dflash::DEFAULT_DSPARK_MAX_CTX
    );
    assert_eq!(next, base_toks[0]);

    let mut spec_toks = vec![next];
    while spec_toks.len() < 8 {
        let (_extra, g) = spec.decode_spec_argmax(next).unwrap().unwrap();
        for &t in &g {
            if spec_toks.len() < 8 {
                spec_toks.push(t);
            }
        }
        next = *g.last().unwrap();
    }
    assert_eq!(spec_toks, base_toks);

    let _ = std::fs::remove_dir_all(&dir);
}

/// Wave 5B Deliverable 3: Fold final `T=1` prompt pass into the last batched prefill chunk,
/// preserve `PRIO_ANCHOR`/`PRIO_QUERY`/`PRIO_USER` checkpoints, preserve instant exact-prompt-repeat
/// hits via cached logits, and honor `strict_t1_tail` (`OXE_STRICT_T1_TAIL=1`) escape hatch.
#[test]
fn folded_t1_tail_eliminates_extra_pass_and_preserves_exact_repeat_and_checkpoints() {
    use crate::cache::{PRIO_ANCHOR, PRIO_QUERY, PRIO_TAIL, PRIO_USER};
    use crate::engine::StubEngine;
    use crate::generate::{GenParams, Worker};
    use crate::sampling::SamplingParams;
    use crate::tests_echo::synth_tokenizer;

    let tok = synth_tokenizer();
    let prompt: Vec<u32> = (0..100).map(|i| (i * 7 % 200) as u32 + 1).collect();
    let gp = GenParams {
        n_predict: 4,
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        first_user: Some(20),
        query_start: true,
        msg_starts: vec![0, 20, 40, 70],
        user_starts: vec![40, 70],
        ..Default::default()
    };

    // 1. Default folded path (`strict_t1_tail = false`): no separate T=1 pass!
    let mut w = Worker::new(StubEngine::new(4096, 300, 0, vec![11, 12, 13]), 16);
    w.ubatch = 16;
    w.cache.max_user = 2;
    w.strict_t1_tail = false;
    let r1 = w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
    let prefills: Vec<(usize, usize)> = w
        .engine
        .calls
        .iter()
        .filter(|c| c.0 == "prefill")
        .map(|c| (c.1, c.2))
        .collect();
    assert!(
        !prefills
            .iter()
            .any(|&(pos, len)| pos == prompt.len() - 1 && len == 1),
        "folded mode must not emit a separate T=1 tail pass: {prefills:?}"
    );
    let info = w.cache.snapshot_info();
    assert!(
        info.iter().any(|&(_, pr)| pr == PRIO_ANCHOR),
        "anchor kept: {info:?}"
    );
    assert!(
        info.iter().any(|&(_, pr)| pr == PRIO_QUERY),
        "query kept: {info:?}"
    );
    assert!(
        info.iter().any(|&(_, pr)| pr == PRIO_USER),
        "user kept: {info:?}"
    );
    assert!(
        info.contains(&(prompt.len(), PRIO_TAIL)),
        "prompt-end tail checkpoint kept at n: {info:?}"
    );

    // Exact prompt repeat: zero prefill calls, full prompt cached, identical reply!
    let calls_before = w.engine.calls.len();
    let r_rep = w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
    assert_eq!(r_rep.timings.cache_n, prompt.len());
    assert_eq!(r_rep.timings.prompt_n, 0);
    assert!(
        !w.engine.calls[calls_before..]
            .iter()
            .any(|c| c.0 == "prefill"),
        "exact prompt repeat must reuse cached Token #1 logits with zero prefill calls"
    );
    assert_eq!(r_rep.tokens, r1.tokens);

    // 2. Escape hatch (`strict_t1_tail = true`, OXE_STRICT_T1_TAIL=1): restores separate T=1 tail.
    let mut ws = Worker::new(StubEngine::new(4096, 300, 0, vec![11, 12, 13]), 16);
    ws.ubatch = 16;
    ws.cache.max_user = 2;
    ws.strict_t1_tail = true;
    let rs = ws.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
    let s_prefills: Vec<(usize, usize)> = ws
        .engine
        .calls
        .iter()
        .filter(|c| c.0 == "prefill")
        .map(|c| (c.1, c.2))
        .collect();
    assert!(
        s_prefills
            .iter()
            .any(|&(pos, len)| pos == prompt.len() - 1 && len == 1),
        "strict_t1_tail must emit the separate T=1 tail pass: {s_prefills:?}"
    );
    assert_eq!(rs.tokens, r1.tokens);
}

/// Wave 5B Deliverable 3 (real numerics): folded prefill and exact-prompt-repeat produce
/// 100% bit-identical greedy tokens on mini MiniCPM5 (`OxeEngine`).
#[cfg(target_arch = "aarch64")]
#[test]
fn folded_t1_tail_bit_identical_on_mini_oxe_engine() {
    use crate::generate::{GenParams, Worker};
    use crate::oxe_engine::OxeEngine;
    use crate::sampling::SamplingParams;
    use crate::tests_echo::synth_tokenizer;

    let dir = std::env::temp_dir().join(format!("oxe-srv-fold-mini-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("minicpm5.gguf");
    model::testkit::mini_minicpm5_model(&target);

    let tok = synth_tokenizer();
    let prompt: Vec<u32> = (0..60).map(|i| (i * 11 + 5) % 60 + 1).collect();
    let gp = GenParams {
        n_predict: 12,
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        first_user: Some(20),
        query_start: true,
        ..Default::default()
    };

    // Folded worker
    let eng_f = OxeEngine::open_cache(
        &target,
        None,
        &[0, 1],
        None,
        16,
        512,
        0,
        Some(dir.join("cache-f")),
    )
    .unwrap();
    let mut wf = Worker::new(eng_f, 8);
    wf.ubatch = 16;
    wf.strict_t1_tail = false;
    let rf1 = wf.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
    // Exact prompt repeat on folded worker
    let rf2 = wf.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
    assert_eq!(rf2.timings.cache_n, prompt.len());
    assert_eq!(rf2.timings.prompt_n, 0);
    assert_eq!(
        rf2.tokens, rf1.tokens,
        "exact prompt repeat must be bit-identical"
    );

    // Reference raw Engine::prefill(&prompt) + decode_argmax
    let mut ref_eng = OxeEngine::open_cache(
        &target,
        None,
        &[0, 1],
        None,
        16,
        512,
        0,
        Some(dir.join("cache-ref")),
    )
    .unwrap();
    use crate::engine::Engine;
    use crate::sampling::argmax;
    let mut cur = argmax(ref_eng.prefill(&prompt).unwrap());
    let mut ref_toks = vec![cur];
    while ref_toks.len() < rf1.tokens.len() {
        cur = ref_eng.decode_argmax(cur).unwrap();
        ref_toks.push(cur);
    }
    assert_eq!(
        rf1.tokens, ref_toks,
        "folded Worker::generate must be bit-identical to unsplit batched prefill"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Wave 5B Deliverable 4: Unified 256-token-block `RadixPrefixCache`:
/// - Multi-session shared prefix deduplication (`Arc::ptr_eq` across 4 shared 256-token blocks!),
/// - Fast CoW session fork (loads ONLY the 1 divergent suffix block, skips all 4 live prefix blocks!),
/// - Clean LRU leaf eviction respecting pinned anchors and RAM budget + RAM->NVMe `disk_ref` demotion!
#[test]
fn radix_prefix_cache_shared_blocks_cow_fork_and_eviction() {
    use crate::cache::{block_chain, PrefixCache, PRIO_ANCHOR, RADIX_BLOCK};
    use crate::engine::{Engine, StubEngine};
    use std::sync::Arc;

    let mut eng = StubEngine::new(8192, 5000, 0, vec![99]);
    let mut c: PrefixCache<<StubEngine as Engine>::Snapshot> = PrefixCache::new(16);
    c.park_budget = 64 << 10;
    c.park_min = 64;

    // 1024-token shared prefix (4 x 256-token blocks) + divergent 256-token suffixes A, B, C.
    let shared: Vec<u32> = (0..4 * RADIX_BLOCK).map(|i| (i as u32) + 10).collect();
    let mut sess_a = shared.clone();
    sess_a.extend((0..RADIX_BLOCK).map(|i| 2000 + i as u32));
    let mut sess_b = shared.clone();
    sess_b.extend((0..RADIX_BLOCK).map(|i| 3000 + i as u32));
    let mut sess_c = shared.clone();
    sess_c.extend((0..RADIX_BLOCK).map(|i| 4000 + i as u32));

    let load_session = |eng: &mut StubEngine,
                        c: &mut PrefixCache<<StubEngine as Engine>::Snapshot>,
                        toks: &[u32],
                        anchor_at: Option<usize>| {
        let n = c.prepare(eng, toks, true).unwrap();
        if let Some(a) = anchor_at {
            if n < a {
                eng.prefill(&toks[n..a]).unwrap();
                c.appended(&toks[n..a]);
                c.prompt_len = a;
                c.checkpoint_with(eng, PRIO_ANCHOR, true).unwrap();
                eng.prefill(&toks[a..]).unwrap();
                c.appended(&toks[a..]);
            } else {
                eng.prefill(&toks[n..]).unwrap();
                c.appended(&toks[n..]);
            }
        } else {
            eng.prefill(&toks[n..]).unwrap();
            c.appended(&toks[n..]);
        }
        c.prompt_len = toks.len();
        c.checkpoint(eng).unwrap();
        assert_eq!(eng.tokens, c.tokens);
        n
    };

    // Run Session A (with PRIO_ANCHOR at 1024)
    assert_eq!(
        load_session(&mut eng, &mut c, &sess_a, Some(4 * RADIX_BLOCK)),
        0
    );
    // Switch to Session B: A is parked into radix tree (5 blocks: B0..B3 pinned + A4)
    assert_eq!(
        load_session(&mut eng, &mut c, &sess_b, None),
        4 * RADIX_BLOCK
    );
    // Park B too so both A and B sit in the radix tree simultaneously
    c.park_whole(&mut eng).unwrap();

    // 1. Verify zero-copy Arc sharing for all 4 shared prefix blocks!
    for k in 0..4 {
        let arc_a = c
            .radix
            .block_arc(&sess_a, k)
            .expect("shared block k present via A");
        let arc_b = c
            .radix
            .block_arc(&sess_b, k)
            .expect("shared block k present via B");
        assert!(
            Arc::ptr_eq(&arc_a, &arc_b),
            "block {k} must be shared via the exact same Arc in RAM"
        );
    }
    let st = c.radix_stats();
    assert_eq!(
        st.resident_blocks, 6,
        "4 shared prefix blocks + 1 suffix A + 1 suffix B = 6 unique blocks (not 10): {st:?}"
    );
    assert_eq!(
        st.shared_block_refs, 10,
        "2 sessions x 5 blocks = 10 logical refs backed by 6 unique RAM blocks: {st:?}"
    );
    assert_eq!(st.pinned_blocks, 4, "4 anchor blocks pinned: {st:?}");

    // 2. Fast CoW session fork: live engine holds B (1024 + 256B), switch to A + 1 token!
    // Must skip all 4 shared live blocks and load ONLY block 4 (1024..1280)!
    let mut a_cont = sess_a.clone();
    a_cont.push(4999);
    let mark = eng.calls.len();
    let skip0 = c.radix_stats().cow_blocks_skipped;
    let load0 = c.radix_stats().cow_blocks_loaded;
    let got = c.prepare(&mut eng, &a_cont, true).unwrap();
    assert_eq!(got, sess_a.len());
    assert_eq!(eng.tokens, sess_a, "exact CoW restore of Session A");
    let row_loads: Vec<(usize, usize)> = eng.calls[mark..]
        .iter()
        .filter(|x| x.0 == "rows")
        .map(|x| (x.1, x.2))
        .collect();
    assert_eq!(
        row_loads,
        vec![(4 * RADIX_BLOCK, RADIX_BLOCK)],
        "CoW fork must load ONLY the 1 divergent suffix block, never the 4 shared prefix blocks!"
    );
    assert_eq!(c.radix_stats().cow_blocks_skipped - skip0, 4);
    assert_eq!(c.radix_stats().cow_blocks_loaded - load0, 1);

    // 3. Attach StateStore disk refs, tighten RAM budget, park Session C -> LRU leaf evicted &
    //    demoted to NVMe tier (kv_block = None, disk_ref retained) while 4 pinned anchor blocks stay!
    let hs_a = block_chain(c.radix.identity_hash(), &sess_a);
    let refs_a: Vec<(String, String)> = hs_a
        .iter()
        .enumerate()
        .map(|(i, h)| (h.clone(), format!("{i:016x}")))
        .collect();
    let hs_b = block_chain(c.radix.identity_hash(), &sess_b);
    let refs_b: Vec<(String, String)> = hs_b
        .iter()
        .enumerate()
        .map(|(i, h)| (h.clone(), format!("{:016x}", 100 + i)))
        .collect();
    c.attach_disk_refs(&sess_a, &refs_a);
    c.attach_disk_refs(&sess_b, &refs_b);

    // Park A (now both B and A are parked; B is older LRU than A)
    c.park_whole(&mut eng).unwrap();
    let bytes_two = c.parked_bytes();
    // Set budget tight enough for the 4 pinned anchor blocks + 1 suffix session (not 2 suffixes).
    // Each 256-token StubEngine block is 1024 bytes; pinned 4 blocks = 4096 bytes.
    c.park_budget = bytes_two - 512;
    let ev0 = c.stats.park_evictions;
    let dem0 = c.radix_stats().demotions;

    // Load and park Session C (shares the same 4 pinned blocks + 1 new suffix C4)
    c.reset(&mut eng);
    eng.prefill(&sess_c).unwrap();
    c.appended(&sess_c);
    c.prompt_len = sess_c.len();
    c.park_whole(&mut eng).unwrap();

    assert!(
        c.parked_bytes() <= c.park_budget,
        "parked {} > budget {}",
        c.parked_bytes(),
        c.park_budget
    );
    assert!(
        c.stats.park_evictions > ev0,
        "LRU unpinned leaf must be evicted under tight budget"
    );
    assert!(
        c.radix_stats().demotions > dem0,
        "evicted leaf block with StateStore disk_ref must demote cleanly to NVMe tier"
    );
    // B's divergent suffix block (index 4) was LRU -> demoted from RAM, but disk_ref retained!
    assert!(
        c.radix.block_arc(&sess_b, 4).is_none(),
        "evicted LRU suffix block B4 must be demoted from RAM"
    );
    assert_eq!(
        c.radix.block_disk_ref(&sess_b, 4),
        Some(&refs_b[4]),
        "demoted suffix block B4 must retain its StateStore disk_ref"
    );
    // All 4 pinned anchor blocks MUST still be resident in RAM!
    for k in 0..4 {
        assert!(
            c.radix.block_arc(&shared, k).is_some(),
            "pinned anchor block {k} must stay resident in RAM across LRU eviction"
        );
    }
}

/// Wave 5B Deliverable 4 (real numerics): CoW fork across 256-token radix blocks on mini MiniCPM5
/// (`OxeEngine`) skips shared live KV blocks and produces 100% bit-identical continuation!
#[cfg(target_arch = "aarch64")]
#[test]
fn radix_prefix_cache_bit_identical_cow_fork_on_mini_oxe_engine() {
    use crate::cache::{PrefixCache, PRIO_ANCHOR, RADIX_BLOCK};
    use crate::engine::Engine;
    use crate::oxe_engine::OxeEngine;
    use crate::sampling::argmax;

    let dir = std::env::temp_dir().join(format!("oxe-srv-radix-mini-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("minicpm5.gguf");
    model::testkit::mini_minicpm5_model(&target);

    // 512-token shared prefix (2 full 256-token blocks) + 32-token divergent suffixes A and B
    let shared: Vec<u32> = (0..2 * RADIX_BLOCK)
        .map(|i| (i as u32 * 7 + 3) % 60 + 1)
        .collect();
    let mut sess_a = shared.clone();
    sess_a.extend((0..32).map(|i| (i as u32 * 3 + 5) % 60 + 1));
    let mut sess_b = shared.clone();
    sess_b.extend((0..32).map(|i| (i as u32 * 5 + 11) % 60 + 1));
    let mut a_cont = sess_a.clone();
    a_cont.extend([7u32, 13, 19, 23]);

    // Reference: cold uninterrupted OxeEngine run of a_cont + 8 greedy tokens
    let mut ref_eng = OxeEngine::open_cache(
        &target,
        None,
        &[0, 1],
        None,
        64,
        1024,
        0,
        Some(dir.join("cache-ref")),
    )
    .unwrap();
    ref_eng.prefill(&sess_a).unwrap();
    let mut cur = argmax(ref_eng.prefill(&a_cont[sess_a.len()..]).unwrap());
    let mut ref_toks = vec![cur];
    for _ in 1..8 {
        cur = ref_eng.decode_argmax(cur).unwrap();
        ref_toks.push(cur);
    }

    // RadixPrefixCache test: run A, switch to B (parks A), switch back to A via CoW fork!
    let mut eng = OxeEngine::open_cache(
        &target,
        None,
        &[0, 1],
        None,
        64,
        1024,
        0,
        Some(dir.join("cache-radix")),
    )
    .unwrap();
    let mut c: PrefixCache<<OxeEngine as Engine>::Snapshot> = PrefixCache::new(8);
    c.park_budget = 128 << 20;
    c.park_min = 16;

    // Session A with PRIO_ANCHOR at 512
    eng.prefill(&sess_a[..2 * RADIX_BLOCK]).unwrap();
    c.appended(&sess_a[..2 * RADIX_BLOCK]);
    c.prompt_len = 2 * RADIX_BLOCK;
    c.checkpoint_with(&mut eng, PRIO_ANCHOR, true).unwrap();
    eng.prefill(&sess_a[2 * RADIX_BLOCK..]).unwrap();
    c.appended(&sess_a[2 * RADIX_BLOCK..]);
    c.prompt_len = sess_a.len();
    c.checkpoint(&mut eng).unwrap();

    // Switch to Session B (parks A into radix tree, reuses live anchor at 512)
    let n_b = c.prepare(&mut eng, &sess_b, true).unwrap();
    assert_eq!(n_b, 2 * RADIX_BLOCK);
    eng.prefill(&sess_b[n_b..]).unwrap();
    c.appended(&sess_b[n_b..]);
    c.prompt_len = sess_b.len();
    c.checkpoint(&mut eng).unwrap();

    // CoW-fork back to Session A (must skip the 2 shared live blocks!)
    let skip0 = c.radix_stats().cow_blocks_skipped;
    let n_a = c.prepare(&mut eng, &a_cont, true).unwrap();
    assert_eq!(n_a, sess_a.len());
    assert_eq!(
        c.radix_stats().cow_blocks_skipped - skip0,
        2,
        "CoW fork on real OxeEngine must skip both shared 256-token KV blocks!"
    );

    let mut cur = argmax(eng.prefill(&a_cont[n_a..]).unwrap());
    let mut got_toks = vec![cur];
    for _ in 1..8 {
        cur = eng.decode_argmax(cur).unwrap();
        got_toks.push(cur);
    }
    assert_eq!(
        got_toks, ref_toks,
        "CoW fork continuation on mini MiniCPM5 must be 100% bit-identical!"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn dense_oxe2_preserves_strict_server_state() {
    let dir = std::env::temp_dir().join(format!("oxe2-server-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let source = dir.join("tiny.gguf");
    let image = source.with_extension("oxe2");
    model::testkit::mini_dense_model(&source);
    let evaluate = |path: &Path| {
        let mut eng = engine(path, &dir.join("cache"), 0);
        eng.prefill(&[1, 5, 2, 3]).unwrap();
        (eng.state_id(), run(&mut eng, 4, 3))
    };
    let baseline = evaluate(&source);
    gguf::oxe2::Source::open(&source)
        .unwrap()
        .compile_dense(std::fs::File::create_new(&image).unwrap())
        .unwrap();
    assert_eq!(baseline, evaluate(&image));
    assert_eq!(baseline, evaluate(&source));
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_arch = "aarch64")]
#[test]
fn exactness_mini_mtp_matches_plain_rows() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("mini-mtp.gguf");
    model::testkit::mini_model_ext(&model, true);
    std::env::set_var("OXE_MODEL_SHA256", "1".repeat(64));
    let tok = crate::tests_hotfix::synthetic_tokenizer();
    let mut worker = crate::generate::Worker::new(engine(&model, dir.path(), 2), 4);
    let mut gp = crate::tests::greedy();
    gp.n_predict = 16;
    gp.verify = true;
    let prompt = [5, 16, 27, 38, 49, 60];
    let result = worker.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
    assert!(result.timings.draft_n > 0);
    assert_eq!(result.timings.exactness_verified, Some(true));
    gp.spec_depth = Some(0);
    gp.n_probs = 1;
    let rows = worker.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
    assert_eq!(rows.timings.exactness_verified, Some(true));
    assert_eq!(
        result.timings.exactness_sha256,
        rows.timings.exactness_sha256
    );
}

/// Exercise both live snapshot rollback and a disk restore over dirty target
/// and draft state. The prefix includes Metal prefill and a decode tail.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
#[ignore = "requires real MiniCPM5 and DSpark weights and Metal decode"]
fn mini_metal_state_store_replay() {
    let target = PathBuf::from(std::env::var_os("OXE_TEST_MODEL").unwrap());
    let draft = PathBuf::from(std::env::var_os("OXE_TEST_DRAFT").unwrap());
    let mut e = OxeEngine::open_head(
        &target,
        Some(&draft),
        &(0..8).collect::<Vec<_>>(),
        None,
        256,
        2048,
        7,
    )
    .unwrap();
    let layout = e.state_id().unwrap();
    assert!(layout.contains("decode=mini-metal-f16"));
    let dir = tempfile::tempdir().unwrap();
    let id = Identity::new("sha256:mini", &layout, 256, &e.arith_id(), "b", false);
    let mut store = StateStore::open(dir.path(), id, 1 << 30, 3600, true).unwrap();
    store.min_free_bytes = 0;
    store.min_mem_bytes = 0;
    let mut ids: Vec<_> = (1..=BLOCK as u32).collect();
    e.prefill(&ids).unwrap();
    for token in 501..509 {
        e.decode_argmax(token).unwrap();
        ids.push(token);
    }
    let pos = ids.len();
    let ram = e.snapshot().unwrap();
    let hashes = chain(&store.ident.hash, &ids);
    let block = store
        .write_block(&mut e, &hashes[0], 0, &mut Vec::new())
        .unwrap();
    let key = snap_key(&store.ident.hash, &hashes, &ids, pos);
    let (c, bytes) = store.write_snap(&mut e, &key, pos, None).unwrap();
    let plan = Plan {
        sid: "0".repeat(32),
        blocks: vec![(hashes[0].clone(), block)],
        snap: SnapRef {
            pos,
            class: "turn".into(),
            key,
            c,
            bytes,
            clean: false,
        },
    };
    let edit = |engine: &mut OxeEngine| {
        let logits = engine.prefill(&[801, 802, 803]).unwrap().to_vec();
        let mut token = 901;
        let mut output = Vec::new();
        for _ in 0..8 {
            token = engine.decode_argmax(token).unwrap();
            output.push(token);
        }
        (logits, output, state(engine))
    };
    let want = edit(&mut e);
    e.restore(&ram).unwrap();
    assert!(edit(&mut e) == want, "RAM replay");
    store.load(&mut e, &plan).unwrap();
    assert_eq!(e.n_past(), pos);
    assert!(edit(&mut e) == want, "disk replay");
}
