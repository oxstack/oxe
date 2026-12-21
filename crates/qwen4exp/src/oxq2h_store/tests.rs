use super::*;
use crate::{
    qwen4_experts::TOP_K,
    stream::{FgExpertCall, FG_EXP_BATCH},
};
use std::fs;

const MINI: Shape = Shape {
    layers: 2,
    experts: 2,
    k: 256,
    n: 256,
};

// One Q4_K block per row. Zero gate rows exercise variable-length records.
fn fixture(path: &Path) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(6u64.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    let string = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    string(&mut bytes, "general.architecture");
    bytes.extend(8u32.to_le_bytes());
    string(&mut bytes, "qwen4exp");
    let mut data = Vec::new();
    for layer in 0..2 {
        for (part, name) in ["gate", "up", "down"].into_iter().enumerate() {
            string(&mut bytes, &format!("blk.{layer}.ffn_{name}_exps.weight"));
            bytes.extend(3u32.to_le_bytes());
            for d in [256u64, 256, 2] {
                bytes.extend(d.to_le_bytes());
            }
            bytes.extend(12u32.to_le_bytes());
            bytes.extend((data.len() as u64).to_le_bytes());
            for e in 0..2 {
                for row in 0..256 {
                    let mut block = [0u8; 144];
                    if part != 0 || row < 17 + layer * 2 + e {
                        block[..2].copy_from_slice(&half::f16::from_f32(1. / 128.).to_le_bytes());
                        block[4..8].fill(1);
                        block[12..16].fill(1);
                        for (j, v) in block[16..].iter_mut().enumerate() {
                            *v = (j * 71 + row * 31 + part * 29 + layer * 11 + e * 7) as u8;
                        }
                    }
                    data.extend(block);
                }
            }
        }
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend(data);
    fs::write(path, bytes).unwrap();
}

pub(crate) fn titan_fixture(model: &Path) -> stq::Sidecar {
    fixture(model);
    let files = [Gguf::open(model).unwrap()];
    let tensors: Vec<_> = files[0]
        .header
        .tensors
        .iter()
        .cloned()
        .map(|t| (0, t))
        .collect();
    let path = model.with_extension("qwen4.oxq2h");
    write_pack(&files, &tensors, MINI, &path, Profile::Titan48, Coding::Vq).unwrap();
    stq::Sidecar::ox_fixture(model, MINI, path.to_str().unwrap())
}

#[test]
fn oxq2h_gguf_to_fast_callback() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    fixture(&model);
    let files = [Gguf::open(&model).unwrap()];
    let tensors: Vec<_> = files[0]
        .header
        .tensors
        .iter()
        .cloned()
        .map(|t| (0, t))
        .collect();
    let id = stq::fingerprint(files.iter().map(Gguf::file)).unwrap();
    let path = model.with_extension("qwen4.oxq2h");
    let k = MINI.k;
    assert_eq!(discover(&model, None).unwrap(), None);
    assert_eq!(discover(&model, Some("auto".as_ref())).unwrap(), None);
    let missing = stq::Sidecar::ox_fixture(&model, MINI, path.to_str().unwrap());
    missing.prepare(false, false, 1, || unreachable!()).unwrap();
    assert!(missing.prepare(true, false, 1, || unreachable!()).is_err());
    for (profile, coding) in [
        (Profile::Titan32, Coding::Vq),
        (Profile::Titan48, Coding::Vq),
        (Profile::Titan32, Coding::Legacy),
    ] {
        write_pack(&files, &tensors, MINI, &path, profile, coding).unwrap();
        let off = stq::Sidecar::ox_fixture(&model, MINI, "off");
        off.prepare(true, false, 2, || unreachable!()).unwrap();
        assert!(!off.loaded());
        let side = stq::Sidecar::ox_fixture(&model, MINI, "auto");
        side.prepare(false, true, 2, || unreachable!()).unwrap();
        assert!(!side.loaded());
        side.prepare(true, true, 2, || Ok(())).unwrap();
        assert!(side.loaded() && side.allowed(true) && !side.active());
        #[cfg(target_os = "linux")]
        {
            assert!(side.advise_expert(1, 1));
            assert!(!side.advise_expert(2, 0));
        }
        for layer in 0..2 {
            let reference = [0, 1].map(|e| {
                let [gate, up, raw] = [0, 1, 2].map(|part| {
                    let data = files[0].tensor_data(&tensors[layer * 3 + part].1);
                    let mut v = vec![0.; k * k];
                    stq::expand(
                        12,
                        data.chunks_exact(data.len() / 2).nth(e).unwrap(),
                        &mut v,
                    )
                    .unwrap();
                    v
                });
                let down: Vec<_> = (0..k * k).map(|i| raw[i % k * k + i / k]).collect();
                Weights {
                    k,
                    gate: Some(&gate),
                    up: &up,
                    down: &down,
                }
                .pack_coded(profile, Rank::Product, id, coding, |_, _, _, _| None)
                .unwrap()
            });
            for m in (1..=9).chain([65]) {
                let input: Vec<_> = (0..m * k)
                    .map(|i| ((i * 13 % 37) as f32 - 15.) / 37.)
                    .collect();
                let ids: Vec<i32> = (0..m)
                    .flat_map(|_| [1, 0, -1, -1, -1, -1, -1, -1])
                    .collect();
                let mut dst = vec![f32::NAN; m * TOP_K * k];
                let mut call = FgExpertCall {
                    kind: FG_EXP_BATCH,
                    il: layer as i32,
                    ith: 0,
                    nth: 2,
                    n_tokens: m as i32,
                    ids: ids.as_ptr(),
                    ids_nb1: TOP_K * 4,
                    src: input.as_ptr(),
                    src_nb1: k * 4,
                    src_nb2: k * 4,
                    dst: dst.as_mut_ptr(),
                    dst_nb1: k * 4,
                    dst_nb2: k * TOP_K * 4,
                    router: std::ptr::null(),
                };
                side.enable(true);
                call.kind = crate::stream::FG_EXP_FETCH;
                assert!(unsafe { side.dispatch(&call) });
                call.kind = FG_EXP_BATCH;
                for ith in 0..2 {
                    call.ith = ith;
                    // SAFETY: contiguous token-major buffers with TOP_K disjoint outputs.
                    assert!(unsafe { side.dispatch(&call) });
                    let before = stq::allocations();
                    assert!(unsafe { side.dispatch(&call) });
                    assert_eq!(before, stq::allocations());
                }
                side.enable(false);
                assert!(!unsafe { side.dispatch(&call) });
                for (e, record) in reference.iter().enumerate() {
                    let expert = Expert::open(record, id).unwrap();
                    let expected: Vec<_> = input
                        .chunks(8 * k)
                        .flat_map(|panel| expert.forward(panel).unwrap())
                        .collect();
                    assert!(expected.iter().any(|&v| v != 0.));
                    for (t, row) in expected.chunks_exact(k).enumerate() {
                        let start = (t * TOP_K + 1 - e) * k;
                        assert!(dst[start..start + k]
                            .iter()
                            .zip(row)
                            .all(|(x, y)| x.to_bits() == y.to_bits()));
                    }
                }
            }
        }
        drop(side);
        let other = dir.path().join("other.gguf");
        fs::write(&other, b"other checkpoint").unwrap();
        let wrong = stq::Sidecar::ox_fixture(&other, MINI, path.to_str().unwrap());
        assert!(wrong
            .prepare(true, false, 1, || Ok(()))
            .unwrap_err()
            .contains("fingerprint"));
        let original = fs::read(&path).unwrap();
        for pos in [
            HEADER + 60,
            original.len() - 12,
            original.len() - 1,
            original.len(),
        ] {
            let mut damaged = original.clone();
            if pos == damaged.len() {
                damaged.pop();
            } else {
                damaged[pos] ^= 1;
            }
            fs::write(&path, damaged).unwrap();
            let bad = stq::Sidecar::ox_fixture(&model, MINI, "auto");
            assert!(bad.prepare(true, false, 1, || Ok(())).is_err());
            bad.enable(true);
            assert!(!bad.active());
        }
        fs::remove_file(&path).unwrap();
    }
}
