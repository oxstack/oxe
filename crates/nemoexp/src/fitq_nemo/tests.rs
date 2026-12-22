use super::*;
use NemoFitqResidency::*;
#[test]
fn admission() {
    let gib = 1u64 << 30;
    // 28 trunk MoEs, 512 experts and two 768 x 4096 t3 projections.
    let payload = 28 * NANO.experts * 2 * NANO.latent * NANO.hidden * 3 / 8;
    let cold = payload as u64;
    let bytes = cold + 2 * gib;
    let resident = NemoFitqBudget::price(bytes, cold, Resident, 131072).unwrap();
    assert!((30 * gib..=35 * gib).contains(&resident.total));
    assert!(resident.admits(48 * gib) && resident.admits(64 * gib));
    assert!(!resident.admits(32 * gib));
    let streamed = NemoFitqBudget::price(
        bytes,
        cold,
        Streamed {
            hot_bytes: 21 << 30,
        },
        131072,
    )
    .unwrap();
    assert!(streamed.total <= 25 * gib && streamed.admits(32 * gib));
    assert!(!streamed.admits(streamed.total + crate::RESERVE - 1));
    assert!(NemoFitqBudget::price(u64::MAX, 0, Resident, 1).is_err());
    assert!(NemoFitqBudget::price(1, 2, Resident, 1).is_err());
    assert!(NemoFitqBudget::price(1, 0, Resident, usize::MAX).is_err());
}
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
mod native {
    use super::*;
    use layout::Kind;
    use std::process::{Command, Stdio};
    const MINI: Shape = Shape {
        d: 256,
        vocab: 128,
        heads: 2,
        dk: 128,
        dv: 64,
        q: 1,
        att: 128,
        idx: 128,
        ih: 4,
        top: 2,
        latent: 128,
        hidden: 256,
        dense: 256,
        experts: 16,
    };
    const BLOCKS: [Block; 2] = [
        Block {
            mixer: Mixer::Gdp,
            ffn: Ffn::Dense,
        },
        Block {
            mixer: Mixer::Dsa,
            ffn: Ffn::Moe,
        },
    ];
    fn fixture(dir: &Path, version: u8) -> std::path::PathBuf {
        let specs = schema(MINI, None, 0, false)
            .into_iter()
            .chain(schema(MINI, Some(BLOCKS[0]), 0, false))
            .chain(schema(MINI, Some(BLOCKS[1]), 2, false))
            .chain(schema(MINI, Some(BLOCKS[1]), 4, true))
            .map(|s| {
                (
                    s.name,
                    s.n,
                    s.k,
                    match s.kind {
                        Kind::Vector => "vector",
                        Kind::Conv => "conv",
                        Kind::Embedding => "embedding",
                        _ => "matrix",
                    },
                )
            })
            .collect::<Vec<_>>();
        let mut child = Command::new("python3")
            .args(["-I", "-c", include_str!("fixture.py")])
            .arg(dir)
            .arg(version.to_string())
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        serde_json::to_writer(child.stdin.take().unwrap(), &specs).unwrap();
        assert!(child.wait().unwrap().success());
        if version == 2 {
            dir.to_owned()
        } else {
            dir.join("text.fitq")
        }
    }
    #[test]
    fn admission_precedes_payload_validation() {
        for version in [1, 2] {
            let tmp = tempfile::tempdir().unwrap();
            let path = fixture(tmp.path(), version);
            if version == 2 {
                std::fs::remove_file(path.join("text.safetensors")).unwrap();
            } else {
                let file = std::fs::File::options().write(true).open(&path).unwrap();
                file.set_len(file.metadata().unwrap().len() - 1).unwrap();
            }
            for mode in [Resident, Streamed { hot_bytes: 0 }] {
                let load = |available| NemoFitq::load(&path, mode, 8, available, MINI, &BLOCKS);
                assert_eq!(load(0).err().unwrap().kind(), ErrorKind::OutOfMemory);
                assert_ne!(load(8 << 30).err().unwrap().kind(), ErrorKind::OutOfMemory);
            }
        }
    }
    fn bits(rows: &Batch) -> Vec<u32> {
        rows.iter().flatten().map(|x| x.to_bits()).collect()
    }
    fn parity(version: u8) {
        // Exercise the build filesystem rather than a possible tmpfs.
        let exe = std::env::current_exe().unwrap();
        let tmp = tempfile::tempdir_in(exe.parent().unwrap()).unwrap();
        let path = fixture(tmp.path(), version);
        let load = |mode| NemoFitq::load(&path, mode, 8, 8 << 30, MINI, &BLOCKS).unwrap();
        let mut model = load(Resident);
        assert!(NemoFitq::open(&path, Resident, 8, 8 << 30).is_err());
        let tokens = [1, 2, 3, 4, 7];
        let batch = model.prefill(&tokens).unwrap();
        assert_ne!(batch[0], batch[1]);
        assert!(batch.iter().flatten().all(|x| x.is_finite()));
        let draft = model.draft(6).unwrap();
        assert_eq!(draft, model.draft(6).unwrap());
        let next = model.decode(6).unwrap();
        model.reset();
        let rows = tokens.map(|t| model.decode(t).unwrap()).to_vec();
        assert_eq!(bits(&rows), bits(&batch));
        for (x, y) in rows.iter().zip(&batch) {
            assert_eq!(crate::engine::winner_row(x), crate::engine::winner_row(y));
        }
        assert_eq!(draft, model.draft(6).unwrap());
        assert_eq!(next, model.decode(6).unwrap());
        assert!(model.decode(128).is_err());
        assert!(model.prefill(&[1, 2, 3]).is_err());
        for hot_bytes in [0, 1 << 22] {
            let mut streamed = load(Streamed { hot_bytes });
            streamed
                .store
                .verify_cold(streamed.layers[1].1.first, 2 * MINI.experts)
                .unwrap();
            let got = streamed.prefill(&tokens).unwrap();
            assert_eq!(bits(&got), bits(&batch));
            let reads = streamed.cold_reads();
            assert!(reads >= 20);
            streamed.reset();
            assert_eq!(bits(&streamed.prefill(&tokens).unwrap()), bits(&batch));
            assert_eq!(
                streamed.cold_reads(),
                if hot_bytes == 0 { reads * 2 } else { reads }
            );
        }
        assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    }
    #[test]
    fn frozen_t3_t6() {
        parity(1)
    }
    #[test]
    fn folder_fq2p5_fq3p5_fq6() {
        parity(2)
    }

    #[cfg(feature = "oxn")]
    #[test]
    fn hexagon_tile_matches_native() {
        use oxn::fitq::{Code, Shape as DeviceShape, Staging};
        // Exercise the build filesystem rather than a possible tmpfs.
        let exe = std::env::current_exe().unwrap();
        let tmp = tempfile::tempdir_in(exe.parent().unwrap()).unwrap();
        let path = fixture(tmp.path(), 2);
        let mut model = NemoFitq::load(&path, Resident, 64, 8 << 30, MINI, &BLOCKS).unwrap();
        let tokens = std::array::from_fn(|i| i as u32);
        let cpu = model.prefill(&tokens).unwrap();
        model.reset();
        let mut emu = oxn::emu::Emu::new(1 << 20, 1);
        let shape = DeviceShape {
            m: 64,
            n: 256,
            k: 256,
            code: Code::Fq6,
        };
        let mut stage = Staging::new(&mut emu, shape).unwrap();
        let dsp = model.prefill_hexagon(&tokens, &mut stage).unwrap();
        assert!(bits(&cpu) == bits(&dsp));
        assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    }
}
