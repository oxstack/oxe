//! CACHE-PERFECT P2b: the `OxeEngine` snapshot glue (snap_save / snap_save_live / snap_load,
//! kv_rows_*) and the MTP driver through the state store, on the tiny synthetic hybrid model
//! (`model::testkit`, no real weights; the weight cache goes to a temp dir, never HOME).
//!
//! G3: a resume from disk with MTP on is exact INCLUDING the draft state: the snapshot carries
//! the driver's q, the pending catch-up pairs and h_prev, so the resumed engine has the same
//! `save_state` bytes (which hold the MTP driver export) as the uninterrupted one, decodes the same
//! tokens with the same draft / accept counters, and a RAM restore of the same checkpoint equals
//! the disk load.

use crate::engine::Engine;
use crate::oxe_engine::OxeEngine;
use crate::state_store::{chain, snap_key, Identity, Manifest, Plan, SnapRef, StateStore, BLOCK};
use std::path::{Path, PathBuf};

fn cpus() -> Vec<usize> {
    let n = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    vec![n - 1]
}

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
