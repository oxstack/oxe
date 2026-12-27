use super::testkit::{Fixture, MINI};
use super::*;
use crate::fitq_model::{reply_prior, FitqModel};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
#[test]
fn miniature() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    Fixture::write(path);
    let model = FitqModel::open(path, false).unwrap();
    let views = model.load().unwrap();
    let mut ple = views.ple(4096).unwrap();
    let mut data = [0.; 2048];
    ple.gather(
        std::array::from_fn(|i| if i % 2 == 0 { 15 } else { 16 }),
        &mut data,
    )
    .unwrap();
    assert_eq!(ple.reads(), 2);
    for (i, x) in data.iter().enumerate() {
        assert_eq!(*x, (15 + (i / 128) % 2) as f32 / 32.)
    }
    let mut plain = FitqQwen4Engine::load(
        &views,
        FitqExpertResidency::Resident,
        None,
        false,
        MINI,
        4096,
    )
    .unwrap();
    let mut draft = FitqQwen4Engine::load(
        &views,
        FitqExpertResidency::Streamed { hot_bytes: 1 },
        None,
        true,
        MINI,
        4096,
    )
    .unwrap();
    let prompt: Vec<_> = (1..=17).collect();
    assert!(plain.set_context(4096, 8960 * 2048).is_err());
    plain.set_context(4096, 8960 * 4096).unwrap();
    let mut logits = vec![];
    for &tok in &prompt {
        logits = plain.step(tok).unwrap()
    }
    let batch = draft.prefill(&mut Executor::Cpu, &prompt).unwrap();
    assert_eq!(logits, batch);
    // A later unprefilled bank must not consume the first bank's neural draft.
    let before = draft.last.clone();
    let mut chains = [
        batch::Chain {
            slot: None,
            ids: vec![1],
            neural: 1,
            rows: vec![],
        },
        batch::Chain {
            slot: Some(draft.new_slot()),
            ids: vec![2],
            neural: 0,
            rows: vec![],
        },
    ];
    assert!(draft.verify_chats(&mut Executor::Cpu, &mut chains).is_err());
    assert_eq!(chains[0].ids, [1]);
    assert!(!draft.broken);
    assert!(draft.checkpoint.is_none());
    assert_eq!(draft.last, before);
    let cpus = sched::online_allowed_cpus();
    if cpus.len() >= 2
        && cpus[..2].iter().all(|&id| {
            sched::placement::read_l2_cluster_from_sysfs(Path::new("/sys/devices/system/cpu"), id)
                .is_some()
        })
    {
        let pool = sched::Pool::new(&cpus[..2], std::time::Duration::ZERO).unwrap();
        let team = crate::fitq_experts::CpuTeam::new(&pool).unwrap();
        // Five heads on two workers exercise unequal, multi-token GDN
        // partitions. Each destination must see its own gate input.
        for t in [1, 4, 5, 17] {
            let n = 5 * 128;
            let mut gates: Vec<_> = (0..n * t).map(|i| i as f32).collect();
            crate::fitq_experts::columns(Some(&team), &mut gates, 128, t, true, |start, part| {
                let width = part.len() / t;
                for (i, x) in part.iter_mut().enumerate() {
                    let idx = (i / width) * n + start + i % width;
                    if *x != idx as f32 {
                        return Err(invalid());
                    }
                    *x = -*x;
                }
                Ok(())
            })
            .unwrap();
            assert!(gates.iter().enumerate().all(|(i, &x)| x == -(i as f32)));
        }
        for mode in [
            FitqExpertResidency::Resident,
            FitqExpertResidency::Streamed { hot_bytes: 1 },
        ] {
            let mut parallel =
                FitqQwen4Engine::load(&views, mode, None, false, MINI, 4096).unwrap();
            assert_eq!(
                parallel
                    .prefill(&mut Executor::CpuTeam(&team), &prompt)
                    .unwrap(),
                logits
            );
        }
    }
    let fast = FitqModel::open_preverified(path, true).unwrap();
    let fv = fast.load().unwrap();
    let mut fast_session = testkit::session(&fv).unwrap();
    for _ in 0..2 {
        assert_eq!(
            fast_session.prefill(&mut Executor::Cpu, &prompt).unwrap(),
            logits
        );
        fast_session.reset();
    }
    assert!(logits.iter().any(|x| *x != 0.));
    let mtp_len = |e: &FitqQwen4Engine<'_>| match &e.mtp.as_ref().unwrap().layer.attention {
        Attention::Qsa(qsa) => qsa.len(),
        Attention::Gdn(_) => unreachable!(),
    };
    assert_eq!(mtp_len(&draft), draft.position());
    assert_eq!(draft.experts.cold_reads(), 24);
    for _ in 0..4 {
        let token = greedy(&logits).unwrap() as u32;
        logits = plain.step(token).unwrap();
        assert_eq!(
            draft.verified_step(token).unwrap().0,
            greedy(&logits).unwrap()
        );
        assert_eq!(mtp_len(&draft), draft.position());
    }
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    assert!(draft.configure_greedy_draft(None, Some(f32::NAN)).is_err());
    assert!(draft.configure_greedy_draft(Some(16), None).is_err());
    for (k, margin) in [
        (3, None),
        (4, None),
        (5, None),
        (6, None),
        (7, None),
        (8, None),
        (8, Some(f32::MAX)),
        (8, Some(0.)),
    ] {
        draft.configure_greedy_draft(None, margin).unwrap();
        let mut token = greedy(&logits).unwrap() as u32;
        let burst = draft
            .speculative_step_with(&mut Executor::Cpu, token, k)
            .unwrap();
        let expected = if margin == Some(f32::MAX) { 3 } else { k };
        assert_eq!(draft.last_proposals(), expected);
        assert!(!burst.is_empty() && burst.len() <= expected + 1);
        for id in burst {
            logits = plain.step(token).unwrap();
            assert_eq!(id as usize, greedy(&logits).unwrap());
            token = id;
        }
        assert_eq!(plain.position(), draft.position());
        assert_eq!(mtp_len(&draft), draft.position());
    }
    let start = draft.position();
    let sampled = draft.sampled_step(3, 0.7, [0.5, 0.25, 0.75]).unwrap();
    draft.rewind_to(&mut Executor::Cpu, start, &[]).unwrap();
    assert_eq!(draft.position(), start);
    assert_eq!(mtp_len(&draft), start);
    let pool = sched::Pool::new(&cpus[..cpus.len().min(2)], std::time::Duration::ZERO).unwrap();
    let team = crate::fitq_experts::CpuTeam::new(&pool).unwrap();
    let mut exec = Executor::CpuTeam(&team);
    assert_eq!(
        draft
            .sampled_step_with(&mut exec, 3, 0.7, [0.5, 0.25, 0.75])
            .unwrap(),
        sampled
    );
    draft.rewind_to(&mut exec, start, &[]).unwrap();
    let ids = draft.speculative_step_with(&mut exec, 3, 5).unwrap();
    draft.rewind_to(&mut exec, start, &[3]).unwrap();
    assert_eq!(draft.position(), start + 1);
    assert_eq!(mtp_len(&draft), start + 1);
    assert_eq!(draft.step(ids[0]).unwrap(), {
        plain.step(3).unwrap();
        plain.step(ids[0]).unwrap()
    });
    assert!(sampled < MINI.vocab);
    // Fail after taking the MTP, specifically in draft vocabulary scoring.
    let width = draft.output.k;
    draft.output.k = width + 1;
    assert!(draft.verified_step(3).is_err());
    assert!(draft.mtp.is_some());
    draft.output.k = width;
    draft.reset();
    assert_eq!(mtp_len(&draft), 0);
    draft.step(1).unwrap();
    draft.verified_step(2).unwrap();
    let weights = model.active_weights().unwrap();
    drop(draft);
    drop(plain);
    drop(views);
    fs::remove_file(path.join("model-00003.safetensors")).unwrap();
    assert!(FitqModel::with_dflash2(path, &json!({"config_sha256":"b".repeat(64)})).is_err());
    let ext = FitqModel::with_dflash2(path, &json!({"config_sha256":"a".repeat(64)})).unwrap();
    assert!(ext.active_weights().unwrap().fixed < weights.fixed);
    ext.load().unwrap();
    assert!(model.load().is_err());
}
#[test]
fn prior() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reply-ref-00001.safetensors");
    let h = json!({"mu":{"shape":[40,256,512],"dtype":"F32","data_offsets":[0,40*256*512*4]}})
        .to_string();
    let mut file = fs::File::create(&path).unwrap();
    file.write_all(&(h.len() as u64).to_le_bytes()).unwrap();
    file.write_all(h.as_bytes()).unwrap();
    file.write_all(&3f32.to_le_bytes()).unwrap();
    file.write_all(&4f32.to_le_bytes()).unwrap();
    file.set_len(8 + h.len() as u64 + 40 * 256 * 512 * 4)
        .unwrap();
    let norms = reply_prior(&path).unwrap();
    assert_eq!(norms[0], 5.);
    assert!(norms[1..].iter().all(|&x| x == 0.))
}

#[test]
fn published_reply_prior() {
    use std::io::{Seek, SeekFrom, Write};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reply-ref-00001.safetensors");
    let mut h = json!({});
    let stride = 256 * (512 + 1) * 4;
    for l in 0..40 {
        let name = format!("model.layers.{l}.mlp.experts.reply_ref");
        let a = l * stride;
        h[format!("{name}.down_input_mean")] =
            json!({"shape":[256,512],"dtype":"F32","data_offsets":[a,a+256*512*4]});
        h[format!("{name}.rows")] =
            json!({"shape":[256],"dtype":"I32","data_offsets":[a+256*512*4,a+stride]});
    }
    let text = h.to_string();
    let mut file = fs::File::create(&path).unwrap();
    file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    file.write_all(text.as_bytes()).unwrap();
    let base = 8 + text.len() as u64;
    file.set_len(base + 40 * stride).unwrap();
    file.seek(SeekFrom::Start(base + 39 * stride + 7 * 2048))
        .unwrap();
    file.write_all(&(-7f32).to_le_bytes()).unwrap();
    assert_eq!(reply_prior(&path).unwrap()[39 * 256 + 7], 7.);
    file.set_len(base + 40 * stride - 1).unwrap();
    assert!(reply_prior(&path).is_err());
}

#[cfg(feature = "npu-device")]
#[test]
#[ignore = "requires a Hexagon v73 FITQ skeleton"]
fn live_fitq_prefill() {
    let dir = tempfile::tempdir().unwrap();
    Fixture::write(dir.path());
    let model = FitqModel::open(dir.path(), false).unwrap();
    let views = model.load().unwrap();
    let session = || {
        FitqQwen4Engine::load(
            &views,
            FitqExpertResidency::Resident,
            None,
            false,
            MINI,
            4096,
        )
        .unwrap()
    };
    let prompt: Vec<_> = (1..=17).collect();
    let baseline = session().prefill(&mut Executor::Cpu, &prompt).unwrap();
    let mut device = oxn::device::Device::open(1).unwrap();
    let result = {
        let mut stage =
            oxn::fitq::Staging::new(&mut device, crate::fitq_npu_prefill::CAPACITY).unwrap();
        session().prefill(&mut Executor::Hexagon(&mut stage), &prompt)
    };
    device.close().unwrap();
    let logits = result.unwrap();
    assert_eq!(greedy(&logits).unwrap(), greedy(&baseline).unwrap());
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
}

#[test]
fn frozen_native() {
    // Keep exact tensors but give every compressed matrix a synthetic t3p5
    // output-major stream and an FP16 scale vector in a signed v1 file.
    let dir = tempfile::tempdir().unwrap();
    Fixture::write(dir.path());
    let folder = fitq::container_v2::Folder::open(dir.path()).unwrap();
    let shards: Vec<_> = (0..5).map(|i| folder.load(i).unwrap()).collect();
    let mut root = json!({"format":"FITQ","version":1,"meta":{"snapshot":"1.0","names":folder.manifest()["meta"]["names"],"tensor_sha256":{},"signature":"0".repeat(64)},"tensors":{}});
    let mut body = vec![];
    for (name, r) in folder.manifest()["tensors"]
        .as_object()
        .unwrap()
        .iter()
        .collect::<std::collections::BTreeMap<_, _>>()
    {
        let mut rec = r.clone();
        let shard = &shards[folder.shard_for(name).unwrap()];
        let fields = rec.as_object_mut().unwrap();
        fields.remove("shard");
        fields.remove("tile_order");
        if r["kind"] == "packed" {
            for (key, v) in json!({"code":"t3p5","unit":0.25,"L":24,"kS":14,"V":4,"centre":21.0})
                .as_object()
                .unwrap()
            {
                rec[key] = v.clone()
            }
        }
        let mut digest = Sha256::new();
        for key in r["parts"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<std::collections::BTreeSet<_>>()
        {
            let data = match key.as_str() {
                "streams" => {
                    let p = folder.plan(name).unwrap();
                    vec![0x53; p.n * p.k / 256 * 112]
                }
                "s_row" => half::f16::from_f32(0.005)
                    .to_le_bytes()
                    .repeat(folder.plan(name).unwrap().n),
                _ => shard.part(name, key).unwrap().to_vec(),
            };
            body.resize(body.len().next_multiple_of(64), 0);
            rec["parts"][key] = json!([body.len(), data.len()]);
            digest.update(&data);
            body.extend(data);
        }
        root["meta"]["tensor_sha256"][name] = json!(format!("{:x}", digest.finalize()));
        root["tensors"][name] = rec;
    }
    root.sort_all_objects();
    root["meta"]["weights_sha256"] = json!(sha(
        json!({"tensor_sha256":root["meta"]["tensor_sha256"],"tensors":root["tensors"]})
            .to_string()
            .as_bytes()
    ));
    root.sort_all_objects();
    root["meta"]["signature"] = json!(sha(root.to_string().as_bytes()));
    let h = root.to_string();
    let base = (16 + h.len()).next_multiple_of(64);
    let mut data = b"FITQ\x01\x00\x00\x00".to_vec();
    data.extend(((base - 16) as u64).to_le_bytes());
    data.extend(h.bytes());
    data.resize(base, 32);
    data.extend(body);
    let path = dir.path().join("model.fitq");
    fs::write(&path, data).unwrap();
    let model = FitqModel::open(&path, false).unwrap();
    let views = model.load().unwrap();
    let mut session = FitqQwen4Engine::load(
        &views,
        FitqExpertResidency::Streamed { hot_bytes: 1 },
        None,
        true,
        MINI,
        4096,
    )
    .unwrap();
    let logits = session.prefill(&mut Executor::Cpu, &[1, 2, 3]).unwrap();
    session
        .verified_step(greedy(&logits).unwrap() as u32)
        .unwrap();
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
}

#[test]
fn bf16_preserves_fp32_order() {
    let (n, k) = (68, 128);
    let bytes: Vec<_> = (0..n * k)
        .flat_map(|i| half::bf16::from_f32(((i * 71 % 137) as f32 - 68.) / 73.).to_le_bytes())
        .collect();
    let w = Exact {
        dtype: "BF16",
        width: 2,
        bytes: &bytes,
    };
    let mut expanded = vec![0.; n * k];
    w.expand(0, &mut expanded);
    for t in [1, 3, 4, 5, 6, 8, 17, 57] {
        let x: Vec<_> = (0..t * k)
            .map(|i| ((i * 13 % 79) as f32 - 39.) / 41.)
            .collect();
        let mut out = vec![0.; n * t];
        w.project(&Executor::Cpu, &x, k, n, &mut out).unwrap();
        for (src, dst) in x.chunks_exact(k).zip(out.chunks_exact(n)) {
            for (&actual, weights) in dst.iter().zip(expanded.chunks_exact(k)) {
                assert_eq!(actual.to_bits(), dot(src, weights).to_bits());
            }
        }
    }
}

#[test]
fn burst_rejects_at_each_depth() {
    let dir = tempfile::tempdir().unwrap();
    Fixture::write(dir.path());
    let model = FitqModel::open(dir.path(), false).unwrap();
    let views = model.load().unwrap();
    let session = || {
        FitqQwen4Engine::load(
            &views,
            FitqExpertResidency::Resident,
            None,
            true,
            MINI,
            4096,
        )
        .unwrap()
    };
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(&cpus[..cpus.len().min(3)], std::time::Duration::ZERO).unwrap();
    let team = crate::fitq_experts::CpuTeam::for_test(&pool);
    let (mut plain, mut spec) = (session(), session());
    assert!(spec.reserve_verify(8, 1).is_err());
    spec.reserve_verify(8, 128 << 20).unwrap();
    spec.set_context_copy(true).unwrap();
    let mut committed = vec![3, 7, 1];
    let mut logits = plain.prefill(&mut Executor::Cpu, &[3, 7, 1]).unwrap();
    assert_eq!(
        spec.prefill(&mut Executor::Cpu, &[3, 7, 1]).unwrap(),
        logits
    );
    for accepted in [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 63, 126, 127] {
        let mut ids = vec![greedy(&logits).unwrap() as u32];
        let mut expected = Vec::new();
        for i in 0..=accepted {
            logits = plain.step(ids[i]).unwrap();
            let next = greedy(&logits).unwrap() as u32;
            expected.push(next);
            if i < accepted {
                ids.push(next);
            } else if i < 127 {
                ids.resize(
                    if accepted < 8 { 9 } else { 128 },
                    (next + 1) % MINI.vocab as u32,
                );
            }
        }
        assert_eq!(
            spec.verify_burst(&mut Executor::CpuTeam(&team), &ids)
                .unwrap(),
            expected
        );
        assert_eq!(plain.position(), spec.position());
        committed.extend_from_slice(&ids[..expected.len()]);
        assert_eq!(spec.copy.as_ref().unwrap().history, committed);
        assert_eq!(plain.last, spec.last);
        assert_eq!(plain.ple.prev, spec.ple.prev);
        assert_eq!(plain.ple.conv.history, spec.ple.conv.history);
        for i in 0..=plain.layers.len() {
            let a = plain
                .layers
                .get(i)
                .unwrap_or(&plain.mtp.as_ref().unwrap().layer);
            let b = spec
                .layers
                .get(i)
                .unwrap_or(&spec.mtp.as_ref().unwrap().layer);
            match (&a.attention, &b.attention) {
                (Attention::Gdn(x), Attention::Gdn(y)) => {
                    assert_eq!(x.state, y.state);
                    assert_eq!(x.conv.history, y.conv.history);
                }
                (Attention::Qsa(x), Attention::Qsa(y)) => {
                    assert_eq!(x.len(), y.len());
                    assert_eq!(x.mark(), y.mark());
                }
                _ => unreachable!(),
            }
        }
    }
    // Consume the pending bonus after the full 127-proposal burst.
    let pending = greedy(&logits).unwrap() as u32;
    let next = plain.step(pending).unwrap();
    assert_eq!(spec.step(pending).unwrap(), next);
    spec.reset();
    assert!(spec.copy.as_ref().unwrap().history.is_empty());
    plain.reset();
    let prompt = [4, 5, 6];
    let mut pending = greedy(&plain.prefill(&mut Executor::Cpu, &prompt).unwrap()).unwrap() as u32;
    spec.prefill(&mut Executor::Cpu, &prompt).unwrap();
    spec.identity = Some(PrefillIdentity::HexagonA8_128);
    assert!(spec
        .context_copy_step_with(&mut Executor::Cpu, pending, 1, 3)
        .is_err());
    assert_eq!(spec.position(), prompt.len());
    spec.identity = Some(PrefillIdentity::OryonA8_128);
    let mut accepted = 0;
    for k in [3, 4, 5, 8] {
        let ids = spec
            .context_copy_step_with(&mut Executor::Cpu, pending, k + 1, k)
            .unwrap();
        accepted += ids.len() - 1;
        for id in ids {
            assert_eq!(greedy(&plain.step(pending).unwrap()).unwrap() as u32, id);
            pending = id;
        }
    }
    assert_eq!(spec.position(), plain.position());
    assert_eq!(spec.context_copy_stats(), Some(([0; 4], 0)));
    assert_eq!(spec.context_copy_mtp_stats(), Some((accepted, 20)));
}

#[test]
#[cfg(target_arch = "aarch64")]
fn ordered_bf16_panels_match_across_token_tails() {
    let n = 136;
    for k in [128, 256, 2048, 8192] {
        let bytes: Vec<_> = (0..n * k)
            .flat_map(|i| half::bf16::from_f32(((i * 71 % 137) as f32 - 68.) / 73.).to_le_bytes())
            .collect();
        let w = Exact {
            dtype: "BF16",
            width: 2,
            bytes: &bytes,
        };
        let panels = exact::Panels::new(&w, k).unwrap();
        for t in (1..=9).chain([15, 16, 57]) {
            let x: Vec<_> = (0..t * k)
                .map(|i| ((i * 13 % 79) as f32 - 39.) / 41.)
                .collect();
            let mut reference = vec![0.; n * t];
            let mut actual = reference.clone();
            w.project(&Executor::Cpu, &x, k, n, &mut reference).unwrap();
            panels
                .project(&Executor::Cpu, &x, k, n, &mut actual)
                .unwrap();
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(&actual),
                bytemuck::cast_slice::<_, u32>(&reference)
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn delta_preserves_ordered_state_and_output() {
    unsafe extern "C" {
        fn fitq_delta(
            state: *mut f32,
            k: *const f32,
            q: *const f32,
            v: *const f32,
            y: *mut f32,
            decay: f32,
            b: f32,
        );
        fn fitq_delta_from(
            state: *mut f32,
            k: *const f32,
            q: *const f32,
            v: *const f32,
            y: *mut f32,
            prior: *const f32,
            decay: f32,
            b: f32,
        );
    }
    let sample = |i: usize| ((i * 73) % 257) as f32 / 181. - 0.8;
    let mut state: Vec<_> = (0..16384).map(sample).collect();
    let mut want = state.clone();
    let mut y = [0f32; 128];
    for t in 0..3 {
        let k: [f32; 128] = std::array::from_fn(|i| sample(i + t));
        let q: [f32; 128] = std::array::from_fn(|i| sample(23 * i + t));
        let v: [f32; 128] = std::array::from_fn(|i| sample(5 * i + t));
        let (decay, b) = (0.97, 0.22);
        let mut alternate = vec![f32::NAN; 16384];
        let mut result = [0.; 128];
        // SAFETY: disjoint complete input and output states, fixed-size rows.
        unsafe {
            fitq_delta_from(
                alternate.as_mut_ptr(),
                k.as_ptr(),
                q.as_ptr(),
                v.as_ptr(),
                result.as_mut_ptr(),
                state.as_ptr(),
                decay,
                b,
            );
        }
        assert_eq!(state, want);
        // SAFETY: disjoint full state and fixed-width input/output rows.
        unsafe {
            fitq_delta(
                state.as_mut_ptr(),
                k.as_ptr(),
                q.as_ptr(),
                v.as_ptr(),
                y.as_mut_ptr(),
                decay,
                b,
            );
        }
        assert_eq!(alternate, state);
        assert_eq!(result.map(f32::to_bits), y.map(f32::to_bits));
        for j in 0..128 {
            let mut delta = 0.;
            for i in 0..128 {
                delta += want[i * 128 + j] * k[i];
            }
            delta = b * (v[j] - decay * delta);
            let mut sum = 0.;
            for i in 0..128 {
                let s = &mut want[i * 128 + j];
                *s = *s * decay + delta * k[i];
                sum += *s * q[i];
            }
            assert_eq!(sum.to_bits(), y[j].to_bits());
        }
        assert_eq!(state, want);
    }
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
}

#[test]
fn batched_convolution_preserves_history_and_order() {
    let data = |n| {
        (0..n)
            .map(|i| ((i * 13 + 7) % 97) as f32 / 31. - 1.)
            .collect::<Vec<_>>()
    };
    for d in [1, 2, 4] {
        let make = || Conv {
            checkpoints: Vec::new(),
            recording: false,
            w: data(4 * 132),
            history: data(3 * 132 * d),
            dilation: d,
        };
        let (mut serial, mut batch) = (make(), make());
        let mut scratch = vec![];
        for rows in [1, 2, 4, 8, 9, 35, 129] {
            let mut x = data(rows * 132);
            let mut y = x.clone();
            for row in x.as_chunks_mut::<132>().0 {
                serial.step(row)
            }
            batch
                .step_batch(&Executor::Cpu, &mut y, &mut scratch)
                .unwrap();
            assert_eq!(x, y);
            assert_eq!(serial.history, batch.history);
        }
    }
}

#[test]
fn ordered_group_norm_rotation_and_router() {
    let data = |i: usize| (i * 71 % 137) as f32 / 73. - 0.75;
    for d in [128, 256, 2048] {
        let mut x: Vec<_> = (0..8 * d).map(data).collect();
        let w: Vec<_> = (0..4 * d).map(|i| data(i + 9)).collect();
        let mut expected = x.clone();
        for (i, r) in expected.chunks_exact_mut(d).enumerate() {
            rms(r, &w[i % 4 * d..]);
        }
        grouped(&mut x, &w, d);
        assert_eq!(
            bytemuck::cast_slice::<_, u32>(&x),
            bytemuck::cast_slice::<_, u32>(&expected)
        );
        for pos in [0, 16, 256, 2052, 4096, 4096, 1_048_575, 16] {
            for i in 0..32 {
                let (s, c) = (pos as f32 * 10000000f32.powf(-(i as f32) / 32.)).sin_cos();
                let (a, b) = (expected[i], expected[32 + i]);
                expected[i] = a * c - b * s;
                expected[32 + i] = b * c + a * s;
            }
            rope(&mut x, pos);
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(&x[..64]),
                bytemuck::cast_slice::<_, u32>(&expected[..64])
            );
        }
    }
    for row in [
        (0..256).map(data).collect(),
        vec![1.; 256],
        vec![-0., 0., -0., 0., 0., -0., 1., 1., 0.],
    ] {
        let mut all: Vec<_> = (0..row.len()).collect();
        all.sort_by(|&i, &j| row[j].total_cmp(&row[i]));
        for k in 1..=8 {
            let mut ids = vec![0; k];
            router_top(&row, &mut ids);
            assert_eq!(ids, all[..k]);
        }
    }
}

#[test]
fn verify_admission_matches_banks_and_partial_commit() -> Result<()> {
    use crate::fitq_admission::{checkpoint_bytes, verify_workspace};
    let dir = tempfile::tempdir()?;
    Fixture::write(dir.path());
    let model = FitqModel::open(dir.path(), false)?;
    let views = model.load()?;
    let bytes = |s: Shape, k| {
        let gdn = (0..s.layers).filter(|i| i % 4 != 3).count();
        let values = gdn * (s.values * 16384 + (s.keys * 2 + s.values) * 384) + 36 * s.d;
        checkpoint_bytes(values, gdn * 2 + 1, k).unwrap()
    };
    assert_eq!(verify_workspace(0)?, 0);
    assert_eq!(verify_workspace(1)?, 0);
    assert!(verify_workspace(9).is_err());
    for k in 2..=8 {
        assert_eq!(verify_workspace(k)?, bytes(QWEN, k));
        let mut target = testkit::mtp_session(&views)?;
        let budget = bytes(MINI, k);
        target.set_context_copy(true)?;
        assert!(target.reserve_verify(k, budget - 1).is_err());
        target.reserve_verify(k, budget)?;
        let allocated = |banks: &Vec<Vec<f32>>| {
            banks.capacity() * size_of::<Vec<f32>>()
                + banks
                    .iter()
                    .map(|b| b.capacity() * size_of::<f32>())
                    .sum::<usize>()
        };
        let mut actual = allocated(&target.ple.conv.checkpoints);
        for layer in &target.layers {
            if let Attention::Gdn(g) = &layer.attention {
                actual += allocated(&g.checkpoints) + allocated(&g.conv.checkpoints);
            }
        }
        assert_eq!(actual, budget);
        let mut plain = testkit::session(&views)?;
        let prompt = [1, 3, 5];
        let mut cpu = Executor::Cpu;
        let row = plain.prefill(&mut cpu, &prompt)?;
        target.prefill(&mut cpu, &prompt)?;
        let anchor = greedy(&row)? as u32;
        let hit = greedy(&plain.step(anchor)?)? as u32;
        let correction = greedy(&plain.step(hit)?)? as u32;
        let mut ids = vec![anchor, hit];
        ids.resize(k + 1, (correction + 1) % 128);
        assert_eq!(target.verify_linear(&mut cpu, &ids)?, [hit, correction]);
        assert!(target.last_verify_times().1.is_some(), "replayed depth {k}");
        assert_eq!(target.position(), plain.position());
        assert_eq!(target.step(correction)?, plain.step(correction)?);

        let (scored, _) = target.score_points(&mut cpu, 3, k)?;
        target.trim_points(&mut cpu, &scored[..2])?;
        assert!(target.last_verify_times().1.is_some());
        assert_eq!(
            target.copy.as_ref().unwrap().history.len(),
            target.position()
        );
        for &id in &scored[..2] {
            plain.step(id)?;
        }
        assert_eq!(target.step(4)?, plain.step(4)?);
    }
    Ok(())
}

#[cfg(feature = "npu-prefill")]
#[test]
fn qfloat_copy_linear_and_mtp_use_plain_decode_arithmetic() -> Result<()> {
    use oxn::fitq::{Code, Shape as Tile, Staging};
    let dir = tempfile::tempdir()?;
    Fixture::write(dir.path());
    let model = FitqModel::open(dir.path(), false)?;
    let views = model.load()?;
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(&cpus[..1], std::time::Duration::ZERO)?;
    let team = crate::fitq_experts::CpuTeam::for_test(&pool);
    let mut emu = oxn::emu::Emu::new(8 << 20, 1);
    let mut stage = Staging::new(
        &mut emu,
        Tile {
            m: 64,
            k: 128,
            n: 128,
            code: Code::Fq6,
        },
    )
    .map_err(Error::other)?;
    let mut exec = Executor::HybridQFloat(&team, &mut stage, 128);
    let mut target = testkit::mtp_session(&views)?;
    target.reserve_verify(5, 2 << 20)?;
    target.set_context_copy(true)?;
    let mut plain = testkit::session(&views)?;
    let prompt = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 1, 2, 3, 4, 5,
    ];
    assert_eq!(
        target.prefill(&mut exec, &prompt)?,
        plain.prefill(&mut exec, &prompt)?
    );
    assert_eq!(target.identity(), Some(PrefillIdentity::HexagonQFloat(128)));
    let mut token = 6;
    for source in 0..5 {
        let winners = match source {
            0 => target.context_copy_step_with(&mut exec, token, 16, 5)?,
            1 => target.greedy_step_with_sam(&mut exec, token, 16, 5, &[37; 15])?,
            2 => target.verify_linear(&mut exec, &[token, 121, 122, 123])?,
            3 => {
                let mut wide = [37; 64];
                wide[0] = token;
                target.verify_linear(&mut exec, &wide)?
            }
            _ => target.speculative_step_with(&mut exec, token, 5)?,
        };
        for winner in winners {
            assert_eq!(greedy(&plain.step(token)?)? as u32, winner);
            token = winner;
        }
        assert_eq!(target.position(), plain.position());
    }
    assert_eq!(
        target.context_copy_stats().unwrap().0.iter().sum::<usize>(),
        2
    );
    assert_eq!(target.step(token)?, plain.step(token)?);
    Ok(())
}
