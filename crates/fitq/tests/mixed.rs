// SPDX-License-Identifier: MIT
use fitq::{
    code::CodeId,
    container_v2::Folder,
    pack::{encode, Writer},
    rco::{divergence, mixed_bytes, Budget},
    reference, rotation, Result,
};

fn draw(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed as i32 as f32 / 2147483648.
}

fn pack(weights: &[Vec<f32>], target: f64, out: &std::path::Path) -> Result<Folder> {
    let mut writer = Writer::new(out)?;
    let budget = Budget::Mixed(target);
    writer.start_budget(budget)?;
    for pass in 0..2 {
        for (i, w) in weights.iter().enumerate() {
            writer.tensor_rows(
                &format!("experts.{i}.up_proj.weight"),
                16,
                128,
                None,
                |r, x| {
                    x.copy_from_slice(&w[r * 128..][..128]);
                    Ok(())
                },
            )?;
        }
        if pass == 0 {
            writer.solve_rco(budget)?;
        }
    }
    writer.finish()?;
    Folder::open_with_options(out, Default::default())
}

#[test]
fn equal_byte_fitq() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut seed = 8321;
    let weights = [0.04, 0.4, 0.12, 0.22, 0.06, 0.8, 0.09, 0.16].map(|gain| {
        (0..2048)
            .map(|_| gain * draw(&mut seed))
            .collect::<Vec<_>>()
    });
    // At 3.258 the byte cap is exactly eight Fq3 matrices, their scales
    // and one shared input sign vector.
    let folder = pack(&weights, 3.258, &tmp.path().join("mixed"))?;
    let replay = pack(&weights, 3.258, &tmp.path().join("replay"))?;
    assert_eq!(folder.manifest(), replay.manifest());
    let audit = &folder.manifest()["meta"]["rco"];
    let mut baseline = Vec::new();
    let mut mixed = Vec::new();
    let mut bytes = 16;
    let mut codes = Vec::new();
    for (i, w) in weights.iter().enumerate() {
        let name = format!("experts.{i}.up_proj.weight");
        let uniform = encode(w, 128, CodeId::Fq3, None)?;
        let p = folder
            .mapped(folder.shard_for(&name).unwrap())
            .unwrap()
            .projection(&name)?;
        bytes += uniform.streams.len() + 4 * uniform.scales.len();
        codes.push(p.plan.code);
        let decode = |code: CodeId, streams: &[u8], scales: &[f32]| -> Result<Vec<f64>> {
            let mut out = vec![0.; 2048];
            for (j, tile) in streams.chunks_exact(code.spec().tile_bytes).enumerate() {
                for (k, q) in reference::decode(code, tile, 256)?.into_iter().enumerate() {
                    out[k / 16 * 128 + j * 16 + k % 16] =
                        reference::weight(code, q, code.spec().unit, scales[k / 16]) as f64;
                }
            }
            rotation::unrotate(&mut out, 128, (128, &[0; 16]), (1, &[]))?;
            Ok(out)
        };
        baseline.push(decode(uniform.code, &uniform.streams, &uniform.scales)?);
        mixed.push(decode(p.plan.code, p.weights, p.scales)?);
    }
    assert_ne!(codes[0], codes[5]);
    assert_eq!(audit["payload_bytes"], bytes);
    assert_eq!(audit["limit_bytes"], bytes);
    // Held-out dense probes in the original basis, independent of the
    // one-hot rotated calibration projections used by the packer.
    let inputs: Vec<[f64; 128]> = (0..64)
        .map(|_| std::array::from_fn(|_| draw(&mut seed) as f64))
        .collect();
    let eval = |label: &str, matrices: &[Vec<f64>]| {
        let (mut kl, mut power, mut error) = (0., 0., 0.);
        for (w, q) in weights.iter().zip(matrices) {
            let fp: Vec<_> = w.iter().copied().map(f64::from).collect();
            for x in &inputs {
                let dot = |m: &[f64]| -> [f64; 16] {
                    std::array::from_fn(|r| {
                        m[r * 128..][..128].iter().zip(x).map(|(a, b)| a * b).sum()
                    })
                };
                let (a, b) = (dot(&fp), dot(q));
                kl += divergence(a, b);
                for (v, y) in a.into_iter().zip(b) {
                    power += v * v;
                    error += (v - y).powi(2);
                }
            }
        }
        let mean = kl / (weights.len() * inputs.len()) as f64;
        let db = 10. * (power / error).log10();
        eprintln!("FITQ {label} {bytes} KL={mean:.10} SQNR={db:.6}");
        (mean, db)
    };
    let (kl, db) = eval("uniform", &baseline);
    eprintln!("FITQ mixed {codes:?}");
    let (new_kl, new_db) = eval("KLD", &mixed);
    assert!(new_kl < kl && new_db > db);
    Ok(())
}

#[test]
fn budgets_and_manifest() -> Result<()> {
    let mut seed = 31;
    let data = [0.125, 0.25, 0.5, 1.].map(|s| (0..2048).map(|_| s * draw(&mut seed)).collect());
    for bpw in [3., 3.5] {
        let dir = tempfile::tempdir()?;
        let folder = pack(&data, bpw, &dir.path().join("pack"))?;
        let audit = &folder.manifest()["meta"]["rco"];
        let mut actual = 0;
        let mut sums = [0.; 3];
        for name in folder.manifest()["tensors"].as_object().unwrap().keys() {
            let row = &audit["tensors"][name];
            let bytes = folder.tensor_bytes(name)?;
            actual += bytes;
            assert_eq!(row["bytes"], bytes);
            assert_eq!(row["output_rotation"], false);
            if folder.plan(name).is_some() {
                for (total, key) in sums.iter_mut().zip(["signal", "squared_error", "kl_sum"]) {
                    *total += row[key].as_f64().unwrap();
                }
            }
        }
        let cap = mixed_bytes(8192, bpw)?;
        assert!(actual <= cap && cap - actual < 128);
        assert_eq!(audit["weighted_bpw"], actual as f64 * 8. / 8192.);
        assert_eq!(audit["budgeted_bytes"], actual);
        assert_eq!(audit["limit_bytes"], cap);
        assert_eq!(audit["packed_quality"]["kl_sum"], sums[2]);
        assert_eq!(
            audit["packed_quality"]["sqnr_db"],
            10. * (sums[0] / sums[1]).log10()
        );
    }
    Ok(())
}
