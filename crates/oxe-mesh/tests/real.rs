use model::{mlx::Model, testkit};
use oxe_mesh::{
    codec::Codec,
    coordinator::Link,
    real::{Assignment, ModelMesh, ModelStage, CONTEXT},
    wire::{self, Network},
    Result,
};
use std::fs;

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn affine_transactions_and_isolation() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("oxe-mesh-affine-{}", std::process::id()));
    testkit::mlx_fixture(&dir, "qwen2", 4, true);
    let cfg = dir.join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(&cfg)?)?;
    config["max_position_embeddings"] = CONTEXT.into();
    fs::write(cfg, config.to_string())?;
    let full = Model::open(&dir)?;
    let driver = wire::endpoint(&Network::Local).await?;
    let worker = wire::endpoint(&Network::Local).await?;
    assert!(ModelStage::open(&dir, 0..0, false).is_err());
    assert!(ModelStage::open(&dir, 1..3, false).is_err());
    for codec in [Codec::Fp32Raw, Codec::Fp32ByteShuffleZstd] {
        let mut cache = full.cache(CONTEXT)?;
        let first = ModelStage::open(&dir, 0..1, false)?;
        let last = ModelStage::open(&dir, 1..2, false)?;
        assert_eq!(first.memory().kv_per_token * 2, full.kv_bytes());
        assert_eq!(first.memory().layer_weights, last.memory().layer_weights);
        assert_eq!(last.memory().weights, first.memory().weights + 64 * 4);
        let assignment = Assignment {
            addr: worker.addr(),
            layers: 1..2,
            fingerprint: last.fingerprint().into(),
        };
        let run = async {
            let mut m =
                ModelMesh::connect(&driver, first, vec![assignment], codec, Link::default())
                    .await?;
            let prompt = [7, 1, 5];
            let mut edge = m.edge_draft(&dir)?;
            edge.prefill(&prompt)?;
            let draft = edge.propose(3, 2, 3)?;
            edge.commit(3, &draft, 1)?;
            let next = edge.propose(4, 1, 2)?;
            edge.commit(4, &next, next.len())?;
            assert!(edge.propose(4, 1, 1).is_err());
            assert_eq!(edge.propose(7, 1, 0)?, [1]);
            assert_eq!(
                m.prefill_chunk(&prompt).await?,
                full.verify(&mut cache, &prompt)?
            );
            assert!(m.verify_burst(0, &[1]).await.is_err());
            assert!(m.verify_burst(3, &[64]).await.is_err());
            assert_eq!(
                m.verify_burst(3, &[2, 4, 6]).await?,
                full.verify(&mut cache, &[2, 4, 6])?
            );
            assert!(m.commit(4).await.is_err());
            assert!(m.verify_burst(3, &[2]).await.is_err());
            m.commit(1).await?;
            cache.rewind(4)?;
            m.verify_burst(4, &[0, 0]).await?;
            m.rollback().await?;
            assert_eq!(
                m.verify_burst(4, &[9]).await?,
                full.verify(&mut cache, &[9])?
            );
            m.commit(1).await?;
            m.rewind(0).await?;
            cache.rewind(0)?;
            assert_eq!(
                m.prefill_chunk(&[11]).await?,
                full.verify(&mut cache, &[11])?
            );
            m.cancel().await
        };
        let (a, b) = tokio::try_join!(run, last.serve(&worker, driver.id()))?;
        assert_eq!(a.kv_allocated, b.kv_allocated);
    }
    let first = ModelStage::open(&dir, 0..1, false)?;
    let last = ModelStage::open(&dir, 1..2, false)?;
    let wrong = Assignment {
        addr: worker.addr(),
        layers: 1..2,
        fingerprint: first.fingerprint().into(),
    };
    let (a, b) = tokio::join!(
        ModelMesh::connect(&driver, first, vec![wrong], Codec::Fp32Raw, Link::default()),
        last.serve(&worker, driver.id())
    );
    assert!(a.is_err() && b.is_err());
    drop(full);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[test]
fn gguf_target_checks_draft_token_ids_across_formats() -> Result<()> {
    use oxe_mesh::real::EdgeDraft;
    use serde_json::json;
    let dir = std::env::temp_dir().join(format!("oxe-mesh-draft-{}", std::process::id()));
    testkit::mlx_fixture(&dir, "qwen2", 4, true);
    let path = dir.join("target.gguf");
    testkit::transformer_fixture(&path, "llama", false, false, false);
    let target = ModelStage::open(&path, 0..1, false)?;

    // Export the fixture's SPM vocabulary to HF, keeping the MLX weights.
    let t = tokenizer::Tokenizer::from_gguf(&path)?;
    let cfg = dir.join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(&cfg)?)?;
    config["max_position_embeddings"] = CONTEXT.into();
    config["bos_token_id"] = json!(t.bos);
    config["eos_token_id"] = json!(t.eos);
    fs::write(&cfg, config.to_string())?;
    let mut vocab = serde_json::Map::new();
    for id in 0..64 {
        vocab.insert(t.token_text(id).unwrap().into(), json!(id));
    }
    let specials = (0..3)
        .map(|id| {
            json!({
                "id": id, "content": t.token_text(id), "special": true
            })
        })
        .collect::<Vec<_>>();
    let mut hf = json!({
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": specials
    });
    let file = dir.join("tokenizer.json");
    fs::write(&file, hf.to_string())?;
    let other = dir.join("draft.gguf");
    testkit::transformer_fixture(&other, "qwen2", false, false, false);
    let other_stage = ModelStage::open(&other, 0..1, false)?;
    assert_ne!(target.fingerprint(), other_stage.fingerprint());
    drop(other_stage);
    for draft in [dir.as_path(), other.as_path()] {
        let mut edge = EdgeDraft::open(draft, &target)?;
        edge.prefill(&[4; 17])?;
        let proposal = edge.propose(17, 5, 2)?;
        edge.commit(17, &proposal, 1)?;
        assert_eq!(edge.propose(18, 6, 1)?.len(), 2);
    }
    let mlx = ModelStage::open(&dir, 0..1, false)?;
    EdgeDraft::open(&other, &mlx)?;

    config["eos_token_id"] = json!(1);
    fs::write(&cfg, config.to_string())?;
    assert!(EdgeDraft::open(&dir, &target).is_err());
    config["eos_token_id"] = json!(t.eos);
    fs::write(&cfg, config.to_string())?;

    let vocab = hf["model"]["vocab"].as_object_mut().unwrap();
    let id = vocab.remove("a").unwrap();
    vocab.insert("!".into(), id);
    fs::write(file, hf.to_string())?;
    let error = EdgeDraft::open(&dir, &target)
        .err()
        .expect("changed token accepted");
    assert_eq!(error.to_string(), "draft tokenizer mismatch");
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[test]
fn gguf_physical_ranges_and_replay() -> Result<()> {
    use model::{engine::GgufWeights, mlx::LayerRange};
    let dir = std::env::temp_dir().join(format!("oxe-gguf-shards-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    for (arch, tied, moe, windowed) in [
        ("llama", false, false, false),
        ("llama", false, true, true),
        ("qwen2", false, false, false),
        ("qwen3", true, false, false),
        ("qwen3moe", false, true, false),
        ("gemma2", true, false, false),
        ("gemma3", true, false, false),
        ("phi3", false, false, false),
        ("minicpm5_moe", false, true, false),
    ] {
        let path = dir.join(format!("{arch}-{moe}.gguf"));
        if arch == "minicpm5_moe" {
            testkit::mini_minicpm5_model(&path);
        } else {
            testkit::transformer_fixture(&path, arch, tied, moe, windowed);
        }
        let total = GgufWeights::blocks(&path)?;
        let open = |a, b| GgufWeights::open(&path, LayerRange::new(a, b, total), CONTEXT);
        assert!(open(1, 1).is_err());
        assert!(open(0, total + 1).is_err());
        let full = open(0, total)?;
        let mut reference = full.stage()?;
        let parts = (0..total)
            .map(|i| open(i, i + 1))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut stages = parts
            .iter()
            .map(GgufWeights::stage)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(
            stages.iter().map(|s| s.memory().kv).sum::<usize>(),
            reference.memory().kv
        );
        for (i, t) in reference.weights().refs.iter().enumerate() {
            assert_eq!(
                stages
                    .iter()
                    .filter(|s| s.weights().refs[i].is_some())
                    .count(),
                usize::from(t.is_some())
            );
        }
        for (base, ids) in [
            (0, &[7, 1, 9][..]),
            (1, &[6, 5]),
            (1, &[4, 8]),
            (0, &[7, 1, 9]),
        ] {
            reference.rewind(base)?;
            let expected = reference.tokens(ids)?;
            for s in &mut stages {
                s.rewind(base)?;
            }
            let mut x = stages[0].tokens(ids)?;
            for stage in &mut stages[1..] {
                x = stage.hidden(&x)?;
            }
            assert_eq!(x.len(), expected.len());
            assert!(
                x.iter()
                    .zip(expected)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "{arch}"
            );
        }
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn gguf_iroh_greedy_after_partial_commit() -> Result<()> {
    use oxe_mesh::{real::winner, wire::LayerShardBackend};
    let path = std::env::temp_dir().join(format!("oxe-mesh-moe-{}.gguf", std::process::id()));
    testkit::mini_minicpm5_model(&path);
    let mut reference = ModelStage::open(&path, 0..3, false)?;
    let mut trials = Vec::new();
    for (pos, ids) in [(0, vec![1, 2, 3]), (1, vec![10, 12]), (1, vec![7])] {
        reference.rewind(pos)?;
        let expected = reference
            .tokens(&ids)?
            .chunks_exact(reference.vocab())
            .map(|row| winner(row) as f32)
            .collect::<Vec<_>>();
        trials.push((pos, ids, expected));
    }
    drop(reference);
    let driver = wire::endpoint(&Network::Local).await?;
    let first = ModelStage::open(&path, 0..1, true)?;
    let mut workers = vec![];
    let mut jobs = vec![];
    for start in [1, 2] {
        let layers = start..start + 1;
        let stage = ModelStage::open(&path, layers.clone(), true)?;
        let worker = wire::endpoint(&Network::Local).await?;
        workers.push(Assignment {
            addr: worker.addr(),
            layers,
            fingerprint: stage.fingerprint().into(),
        });
        let id = driver.id();
        jobs.push(tokio::spawn(async move { stage.serve(&worker, id).await }));
    }
    let mut mesh = ModelMesh::connect(
        &driver,
        first,
        workers,
        Codec::Fp32ByteShuffleZstd,
        Link::default(),
    )
    .await?;
    for (pos, ids, expected) in trials {
        assert_eq!(mesh.verify_burst(pos, &ids).await?, expected);
        if ids.len() == 2 {
            mesh.rollback().await?;
        } else {
            mesh.commit(1).await?;
        }
    }
    mesh.cancel().await?;
    for job in jobs {
        job.await??;
    }
    fs::remove_file(path)?;
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[test]
fn kv_handoff_atomic_validation_and_retry() -> Result<()> {
    use model::{engine::GgufWeights, mlx::LayerRange};
    let path = std::env::temp_dir().join(format!("oxe-kv-import-{}.gguf", std::process::id()));
    testkit::mini_minicpm5_model(&path);
    let full = GgufWeights::open(&path, LayerRange::new(0, 3, 3), 128)?;
    let suffix = GgufWeights::open(&path, LayerRange::new(1, 3, 3), 128)?;
    let ids = [5, 4, 6, 2, 1];
    let mut stage = full.stage()?;
    stage.tokens(&ids)?;
    let expected = stage.tokens(&[8])?;
    stage.rewind(0)?;
    let hidden = stage.prefix(&ids, 1)?;
    let mut helper = suffix.stage()?;
    helper.hidden(&hidden)?;
    assert!(helper.export_kv_range(6).is_err());
    for fault in 0..7 {
        let mut p = helper.export_kv_range(5)?;
        match fault {
            0 => p.layers.start = 0,
            1 => p.dim += 1,
            2 => p.heads += 1,
            3 => p.dtype = "BF16".into(),
            4 => p.positions -= 1,
            5 => p.bytes[1] ^= 1,
            _ => {
                p.bytes.pop();
            }
        }
        assert!(stage.import_kv_range(1..3, p).is_err());
        assert!(stage.tokens(&[8]).is_err());
    }
    assert!(helper.export_kv_chunk(usize::MAX, 2).is_err());
    assert!(stage
        .import_kv_chunk(1..3, 0, helper.export_kv_chunk(1, 2)?)
        .is_err());
    assert!(stage
        .import_kv_chunk(1..3, 1, helper.export_kv_chunk(1, 2)?)
        .is_err());
    stage.import_kv_chunk(1..3, 0, helper.export_kv_chunk(0, 2)?)?;
    assert!(stage.tokens(&[8]).is_err());
    assert!(stage
        .import_kv_chunk(1..3, 0, helper.export_kv_chunk(0, 2)?)
        .is_err());
    assert!(stage.rewind(1).is_err());
    stage.import_kv_chunk(1..3, 2, helper.export_kv_chunk(2, 3)?)?;
    assert!(stage
        .tokens(&[8])?
        .iter()
        .zip(expected)
        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
    fs::remove_file(path)?;
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn handoff_loopback_exact() -> Result<()> {
    use model::{engine::GgufWeights, mlx::LayerRange};
    use oxe_mesh::{
        coordinator::GroupLinks,
        real::{serve_handoff_group, Handoff},
        wire::KvCodec,
    };
    let path = std::env::temp_dir().join(format!("oxe-kv-loop-{}.gguf", std::process::id()));
    testkit::mini_minicpm5_model(&path);
    let full = GgufWeights::open(&path, LayerRange::new(0, 3, 3), 256)?;
    let ids: Vec<_> = (0..131).map(|i| i % 64).collect();
    let (expected, last) = {
        let mut s = full.stage()?;
        let mut y = vec![];
        for part in ids.chunks(16) {
            y = s.tokens(part)?
        }
        (s.tokens(&[9])?, y.split_off(y.len() - 64))
    };
    for (mid, streaming_kv, drop_after) in [
        (1, false, None),
        (1, true, None),
        (1, true, Some(2)),
        (0, true, None),
        (0, true, Some(2)),
    ] {
        for codec in [KvCodec::Raw, KvCodec::ByteShuffleZstd] {
            let a = wire::handoff_endpoint(&Network::Local).await?;
            let b = wire::handoff_endpoint(&Network::Local).await?;
            let id = a.id();
            let addr = b.addr();
            let p = path.clone();
            let grouped = !streaming_kv && codec == KvCodec::Raw;
            let group = move || {
                grouped.then(|| GroupLinks {
                    direct: vec![None, None],
                    probe_budget: std::time::Duration::ZERO,
                })
            };
            let job = tokio::task::spawn_blocking(move || -> Result<()> {
                let weights = GgufWeights::open(&p, LayerRange::new(mid, 3, 3), 256)?;
                let mut s = weights.stage()?;
                tokio::runtime::Handle::current().block_on(serve_handoff_group(
                    &b,
                    id,
                    &mut s,
                    mid,
                    131,
                    drop_after,
                    group(),
                ))
            });
            let mut stage = full.stage()?;
            let handoff = Handoff {
                streaming_kv,
                serial: false,
                mid,
                chunk: 64,
                link: Link::default(),
                codec,
            };
            let (y, stats) = handoff
                .prefill_group(&a, addr, &mut stage, &ids, group())
                .await?;
            job.await??;
            assert_eq!(
                stats.fallback.is_some(),
                drop_after.is_some(),
                "{:?}",
                stats.fallback
            );
            if drop_after.is_some() {
                assert!(stats.returned_chunks >= 1);
            } else {
                assert_eq!(stats.returned_chunks, if streaming_kv { 3 } else { 1 });
                assert_eq!(stats.tail_tokens, if streaming_kv { 3 } else { 131 });
            }
            if grouped {
                use oxe_mesh::attune_kv::{Attention, Measurements, Model, Request, RopeKind};
                use std::time::Duration;
                let d = stage.desc();
                let hash = *blake3::Hash::from_hex(&stage.weights().info.model_sha256)?.as_bytes();
                let model = Model {
                    weight_hash: hash,
                    tokenizer_hash: hash,
                    rope: RopeKind::Fixed {
                        base: d.rope_freq_base as f64,
                    },
                    head_dim: d.head_dim as u32,
                    kv_heads: d.n_head_kv as u32,
                    kv_format: "gguf-f16-vt",
                    kv_bytes_per_token: (3 * d.n_head_kv * d.head_dim * 4) as u64,
                    layers: &[Attention::Full; 3],
                };
                let request = Request {
                    mode: oxe_core::Mode::Fast,
                    allow_approx: true,
                    sender: model,
                    receiver: model,
                    measured: Some(Measurements {
                        transport: Duration::from_millis(1),
                        recompute: Duration::from_millis(1),
                        probe: Duration::from_millis(1),
                        full_prefill: Duration::from_millis(10),
                    }),
                    source_start: 0,
                    receiver_start: 0,
                    max_position: 256,
                    available_bytes: 1 << 28,
                    recompute_scratch_bytes: 1 << 20,
                    percent: Some(10),
                };
                let mass = [1.; 131];
                for invalid in [
                    Request {
                        mode: oxe_core::Mode::Strict,
                        ..request
                    },
                    Request {
                        mode: oxe_core::Mode::Turbo,
                        ..request
                    },
                    Request {
                        available_bytes: 0,
                        ..request
                    },
                    Request {
                        receiver: Model {
                            rope: RopeKind::Unsupported,
                            ..model
                        },
                        ..request
                    },
                ] {
                    assert!(handoff
                        .attune(&stage, full.stage()?, &ids, invalid, &mass)
                        .is_err());
                }
                let mut receiver = full.stage()?;
                receiver.tokens(&[3])?;
                let (mut fast, row) = handoff.attune(
                    &stage,
                    receiver,
                    &ids,
                    Request {
                        receiver_start: 1,
                        ..request
                    },
                    &mass,
                )?;
                assert_eq!(row.len(), 64);
                assert!(fast.decode(9)?.iter().all(|v| v.is_finite()));
            }
            a.close().await;
            for (v, r) in [(y, &last), (stage.tokens(&[9])?, &expected)] {
                assert_eq!(v.len(), r.len());
                assert!(v
                    .iter()
                    .zip(r)
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
            }
        }
    }
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn long_context_keeps_small_frames() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("oxe-mesh-long-{}", std::process::id()));
    testkit::mlx_fixture(&dir, "qwen2", 4, true);
    let path = dir.join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
    config["max_position_embeddings"] = 65536.into();
    fs::write(path, config.to_string())?;
    let mut stage = ModelStage::open_with_context(&dir, 0..1, false, 65536)?;
    assert!(stage.tokens(&[0; 17]).is_err());
    for _ in 0..33 {
        stage.tokens(&[0; 16])?;
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn persistent_delta_loopback_exact() -> Result<()> {
    use model::{engine::GgufWeights, mlx::LayerRange};
    use oxe_mesh::{
        real::{Handoff, PersistentPrefix, PrefixMode, RemotePrefixes},
        wire::KvCodec,
    };
    let path = std::env::temp_dir().join(format!("oxe-delta-{}.gguf", std::process::id()));
    testkit::mini_minicpm5_context(&path, 64, 16384);
    let full = GgufWeights::open(&path, LayerRange::new(0, 3, 3), 8448)?;
    let ids: Vec<_> = (0..8272).map(|i| i % 64).collect();
    let a = wire::handoff_endpoint(&Network::Local).await?;
    let b = wire::handoff_endpoint(&Network::Local).await?;
    let addr = b.addr();
    let peer = a.id();
    let codec = KvCodec::ByteShuffleZstd;
    let mut owner = PersistentPrefix::new(full.stage()?, b.id(), PrefixMode::Strict, codec)?;
    let job = tokio::task::spawn_blocking(move || -> Result<()> {
        let weights = GgufWeights::open(&path, LayerRange::new(0, 3, 3), 8448)?;
        let mut helper = RemotePrefixes::new(
            vec![weights.stage()?, weights.stage()?],
            peer,
            PrefixMode::Strict,
            codec,
        )?;
        tokio::runtime::Handle::current().block_on(async {
            assert_eq!(helper.serve_next(&b).await?, 0);
            assert_eq!(helper.serve_next(&b).await?, 0);
            assert_eq!(helper.serve_next(&b).await?, 8208);
            assert_eq!(helper.serve_next(&b).await?, 0);
            for _ in 0..3 {
                assert_eq!(
                    helper.serve_next(&b).await.unwrap_err().to_string(),
                    "unknown or incompatible prefix"
                );
            }
            Result::<()>::Ok(())
        })?;
        fs::remove_file(path)?;
        Ok(())
    });
    let mut h = Handoff {
        streaming_kv: true,
        serial: false,
        mid: 0,
        chunk: 256,
        link: Link::default(),
        codec,
    };
    let (_, cold) = owner.prefill(&a, addr.clone(), &h, &ids[..8208]).await?;
    assert_eq!(cold.returned_chunks, 33);
    owner.decode(9)?;
    let mut other = PersistentPrefix::new(full.stage()?, addr.id, PrefixMode::Strict, codec)?;
    other.prefill(&a, addr.clone(), &h, &[2, 3, 4]).await?;
    let mut wrong = ids.clone();
    wrong[0] = 1;
    assert!(owner.prefill(&a, addr.clone(), &h, &wrong).await.is_err());
    h.codec = KvCodec::Raw;
    assert!(owner.prefill(&a, addr.clone(), &h, &ids).await.is_err());
    h.codec = codec;
    let (last, warm) = owner.prefill(&a, addr.clone(), &h, &ids).await?;
    let mut third = PersistentPrefix::new(full.stage()?, addr.id, PrefixMode::Strict, codec)?;
    third.append(&a, addr.clone(), &h, &[5, 6]).await?;
    // Touching the long prefix moved it ahead of the short one in the LRU.
    assert!(other.append(&a, addr.clone(), &h, &[7]).await.is_err());
    for (mode, wrong_codec) in [
        (PrefixMode::Fast, codec),
        (PrefixMode::Strict, KvCodec::Raw),
    ] {
        let mut wrong = PersistentPrefix::new(full.stage()?, addr.id, mode, wrong_codec)?;
        h.codec = wrong_codec;
        assert!(wrong.append(&a, addr.clone(), &h, &[7]).await.is_err());
    }
    job.await??;
    assert_eq!(warm.reused_tokens, 8208);
    assert_eq!(warm.returned_chunks, 1);
    assert_eq!(warm.tiles.len(), 1);
    assert_eq!(warm.transfer.raw * 8208, cold.transfer.raw * 64);
    assert!(warm.transfer.framed * 4 < cold.transfer.framed);
    let mut reference = full.stage()?;
    let mut logits = vec![];
    for tile in ids.chunks(16) {
        logits = reference.prompt_tile(tile, &[], reference.pos() + tile.len() == ids.len())?;
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&last), bits(&logits[logits.len() - 64..]));
    assert_eq!(bits(&owner.decode(9)?), bits(&reference.tokens(&[9])?));
    a.close().await;
    Ok(())
}
