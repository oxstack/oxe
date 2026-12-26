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
        fixture_shape(dir, version, MINI)
    }
    fn fixture_shape(dir: &Path, version: u8, shape: Shape) -> std::path::PathBuf {
        let specs = schema(shape, None, 0, false)
            .into_iter()
            .chain(schema(shape, Some(BLOCKS[0]), 0, false))
            .chain(schema(shape, Some(BLOCKS[1]), 2, false))
            .chain(schema(shape, Some(BLOCKS[1]), 4, true))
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
        let mut state = vec![];
        model
            .transfer_state(fitq::state::Transfer::Save(&mut state), tokens.len())
            .unwrap();
        assert_eq!(model.state_layout().bytes(tokens.len()), state.len());
        let next = model.decode(6).unwrap();
        model.reset();
        model
            .transfer_state(fitq::state::Transfer::Load(&state), tokens.len())
            .unwrap();
        assert_eq!(model.draft(6).unwrap(), draft);
        let burst = model.speculative(6, 2).unwrap();
        assert_eq!(burst[0], crate::engine::winner_row(&next));
        model.rewind_verified(tokens.len(), &[]).unwrap();
        assert_eq!(model.draft(6).unwrap(), draft);
        assert_eq!(model.decode(6).unwrap(), next);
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
    fn placed_reuses_output_after_warmup() {
        let tmp = tempfile::tempdir().unwrap();
        let path = fixture(tmp.path(), 2);
        let model = NemoFitq::load(&path, Resident, 64, 8 << 30, MINI, &BLOCKS).unwrap();
        let x = vec![vec![1.; MINI.d]; 64];
        let run = || {
            let y = model.layers[0]
                .1
                .placed(
                    &model.store,
                    "up",
                    &x,
                    &mut Some(&mut |_, _, _, out| {
                        out.fill(3.);
                        Ok(())
                    }),
                )
                .unwrap();
            assert!(y.iter().flatten().all(|&v| v == 3.));
            model.store.team.scratch.lock().unwrap().hidden = y;
        };
        run();
        let before = crate::test_alloc::local_count();
        run();
        assert_eq!(crate::test_alloc::local_count(), before);
    }

    #[test]
    fn dflash_rewind_and_state() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = fixture(tmp.path(), 2);
        let mut model = NemoFitq::load(&path, Resident, 32, 8 << 30, MINI, &BLOCKS)?;
        let dir = tmp.path().join("companion");
        fitq::pack::draft_fixture(&dir, MINI.d, true, &"a".repeat(64))?;
        model.attach_dflash(fitq::dflash::DFlash2::open(&dir, 32, 1 << 30)?, 3)?;
        model.prefill_last(&[4, 3, 6])?;
        let mut state = vec![];
        model.transfer_state(fitq::state::Transfer::Save(&mut state), 3)?;
        let ids = model.speculative(5, 3)?;
        model.rewind_verified(3, &[])?;
        let mut id = 5;
        for &next in &ids {
            assert_eq!(next, crate::engine::winner_row(&model.decode(id)?));
            id = next;
        }
        model.transfer_state(fitq::state::Transfer::Load(&state), 3)?;
        assert_eq!(model.speculative(5, 3)?, ids);
        // Sampled trim on partial acceptance must keep the verification journal
        // armed so a subsequent stop/EOG/cancel rewind inside the kept span works.
        model.transfer_state(fitq::state::Transfer::Load(&state), 3)?;
        let (scored, rows) = model.score_points(5, 3)?;
        assert!(scored.len() >= 3 && rows.len() == scored.len());
        model.trim_verified(3, &scored[..2])?;
        model.rewind_verified(3, &[])?;
        assert_eq!(model.speculative(5, 3)?, ids);
        Ok(())
    }
    #[test]
    fn copy_replay_restores_teacher() {
        let tmp = tempfile::tempdir().unwrap();
        let path = fixture(tmp.path(), 2);
        let mut model = NemoFitq::load(&path, Resident, 132, 8 << 30, MINI, &BLOCKS).unwrap();
        assert!(model
            .store
            .team
            .routed(&model.store, 0, &[])
            .unwrap()
            .is_empty());
        let mut tokens = vec![1];
        for i in 0..128 {
            tokens.push(crate::engine::winner_row(&model.decode(tokens[i]).unwrap()));
        }
        for keep in [15, 64, 65, 104, 128] {
            model.reset();
            let mut draft = tokens[1..128].to_vec();
            if keep < 128 {
                draft[keep - 1] ^= 1;
            }
            assert_eq!(model.verify_copy(1, &draft).unwrap(), tokens[1..=keep]);
            let teacher = model.draft(7).unwrap();
            let next = model.decode(7).unwrap();
            model.reset();
            model.prefill_last(&tokens[..keep]).unwrap();
            assert_eq!(model.draft(7).unwrap(), teacher);
            assert_eq!(model.decode(7).unwrap(), next);
        }
    }

    #[test]
    fn chunked_prefix_and_tail() {
        let tmp = tempfile::tempdir().unwrap();
        let path = fixture(tmp.path(), 2);
        let mut model = NemoFitq::load(&path, Resident, 72, 8 << 30, MINI, &BLOCKS).unwrap();
        let tokens: [u32; 67] = std::array::from_fn(|i| i as u32);
        let rows = model.prefill(&tokens).unwrap();
        assert!(model.set_qfloat(true).is_err());
        let next = model.decode(7).unwrap();
        model.reset();
        assert_eq!(model.prefill_last(&tokens).unwrap(), rows[66]);
        assert_eq!(model.decode(7).unwrap(), next);
        model.reset();
        for (t, row) in tokens.into_iter().zip(rows) {
            assert_eq!(model.decode(t).unwrap(), row);
        }
        assert_eq!(model.decode(7).unwrap(), next);
    }
    #[test]
    fn frozen_t3_t6() {
        parity(1)
    }
    #[test]
    fn folder_fq2p5_fq3p5_fq6() {
        parity(2)
    }

    #[cfg(any(feature = "oxn", feature = "npu-prefill"))]
    #[test]
    fn oversized_dense_panels() {
        use oxn::fitq::{Code, Shape as DeviceShape, Staging};
        let shape = Shape {
            dense: 8320,
            ..MINI
        };
        let tmp = tempfile::tempdir().unwrap();
        let path = fixture_shape(tmp.path(), 2, shape);
        let mut model = NemoFitq::load(&path, Resident, 65, 8 << 30, shape, &BLOCKS).unwrap();
        let tokens = [7; 65];
        let cpu = model.prefill_last(&tokens).unwrap();
        model.reset();
        let mut emu = oxn::emu::Emu::new(8 << 20, 1);
        let mut stage = Staging::new(
            &mut emu,
            DeviceShape {
                m: 64,
                n: 8192,
                k: 384,
                code: Code::Plain8,
            },
        )
        .unwrap();
        let dsp = model.prefill_hexagon_last(&tokens, &mut stage).unwrap();
        assert_eq!(cpu, dsp);
        assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    }
    #[cfg(feature = "npu-device")]
    #[test]
    #[ignore = "requires attended v73 hardware"]
    fn live_tile() -> Result<()> {
        let mut device = oxn::device::Device::open(1).map_err(Error::other)?;
        let tokens = [1u32; 64];

        use oxn::fitq::{Code, Shape as DeviceShape, Staging};
        let tmp = tempfile::tempdir()?;
        let path = fixture(tmp.path(), 2);
        let mut model = NemoFitq::load(&path, Resident, 64, 8 << 30, MINI, &BLOCKS)?;
        let mut stage = Staging::new(
            &mut device,
            DeviceShape {
                m: 64,
                n: 768,
                k: 512,
                code: Code::Plain8,
            },
        )
        .map_err(Error::other)?;
        let mut run = || {
            model.reset();
            model.prefill_hexagon(&tokens, &mut stage)
        };

        let expected = run()?;
        let mut times = [0.; 5];
        for ms in &mut times {
            let start = std::time::Instant::now();
            let row = run()?;
            *ms = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(row, expected);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "64 rows median {:.3} ms, scalar fallbacks {}",
            times[2],
            fitq::counters::scalar_fallbacks()
        );
        model.reset();
        let native = model.prefill(&tokens)?;
        assert!(bits(&expected) == bits(&native));
        model.reset();
        model.set_qfloat(true)?;
        let approximate = model.prefill_hexagon(&tokens, &mut stage)?;
        assert!(approximate.iter().flatten().all(|v| v.is_finite()));
        assert_eq!(fitq::counters::scalar_fallbacks(), 0);
        Ok(())
    }
    #[cfg(any(feature = "oxn", feature = "npu-prefill"))]
    #[test]
    fn hexagon_tile_matches_native() {
        use oxn::fitq::{Code, Shape as DeviceShape, Staging};
        // Exercise the build filesystem rather than a possible tmpfs.
        let exe = std::env::current_exe().unwrap();
        let tmp = tempfile::tempdir_in(exe.parent().unwrap()).unwrap();
        let path = fixture(tmp.path(), 2);
        let mut model = NemoFitq::load(&path, Resident, 64, 8 << 30, MINI, &BLOCKS).unwrap();
        let tokens: [u32; 64] = std::array::from_fn(|i| i as u32);
        let cpu = model.prefill(&tokens).unwrap();
        model.reset();
        let mut emu = oxn::emu::Emu::new(1 << 20, 1);
        let shape = DeviceShape {
            m: 64,
            n: 768,
            k: 384,
            code: Code::Fq6,
        };
        let mut stage = Staging::new(&mut emu, shape).unwrap();
        hexagon::check_allocations(&model, &mut stage);
        let dsp = model.prefill_hexagon(&tokens, &mut stage).unwrap();
        model.reset();
        let expected = model.verify_copy(tokens[0], &tokens[1..]).unwrap();
        model.reset();
        assert_eq!(
            model
                .verify_copy_hexagon(tokens[0], &tokens[1..], &mut stage)
                .unwrap(),
            expected
        );
        assert!(bits(&cpu) == bits(&dsp));
        assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    }
}
