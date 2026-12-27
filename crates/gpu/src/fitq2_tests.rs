use super::*;
use std::time::Instant;

#[test]
fn cooperative_tuple_requires_fp32_accumulation() {
    use vk::ComponentTypeKHR as T;
    let valid = vk::CooperativeMatrixPropertiesKHR::default()
        .m_size(8)
        .n_size(8)
        .k_size(8)
        .scope(vk::ScopeKHR::SUBGROUP)
        .a_type(T::FLOAT16)
        .b_type(T::FLOAT16)
        .c_type(T::FLOAT32)
        .result_type(T::FLOAT32);
    assert!(matrix_shape(&valid));
    for other in [
        valid.m_size(16),
        valid.n_size(16),
        valid.k_size(16),
        valid.scope(vk::ScopeKHR::WORKGROUP),
        valid.saturating_accumulation(true),
        valid.a_type(T::FLOAT32),
        valid.b_type(T::FLOAT32),
        valid.c_type(T::FLOAT16),
        valid.result_type(T::FLOAT16),
    ] {
        assert!(!matrix_shape(&other));
    }
}

#[test]
fn cooperative_dispatch_respects_mode_panel_and_actual_rows() {
    use CodeId::*;
    for code in [Fq3, Fq3p5, Fq4, Fq6] {
        for (k, n) in [(2048, 512), (512, 2048), (2048, 2048), (2048, 16384)] {
            let shape = Shape { code, m: 64, k, n };
            for rows in 0..=64 {
                assert_eq!(
                    shape.cooperative_rows(rows),
                    rows == 8 || (rows == 4 && n != 16384)
                );
            }
            assert!(!Shape { m: 7, ..shape }.cooperative_rows(8));
            assert!(shape.cooperative_shader(Mode::Raw, n).is_none());
            assert!(shape.cooperative_shader(Mode::Scaled, n - 16).is_none());
            assert!(Shape { n: 8192, ..shape }
                .cooperative_shader(Mode::Scaled, 8192)
                .is_none());
            for other in [Fq2, Fq2p5, T1p5] {
                assert!(Shape {
                    code: other,
                    ..shape
                }
                .cooperative_shader(Mode::Scaled, n)
                .is_none());
            }
            // Adreno keeps its two four-row groups at these dimensions.
            assert_eq!(projection_rows(8, shape, false), 4);
        }
    }
}

#[test]
#[ignore = "live Vulkan 1.3 with integer dot, matrix extension optional"]
fn fitq_scalar_device_fallback() -> R<()> {
    use CodeId::*;
    // A GEMV-only plan never requests the optional device features. A
    // sibling on that device must remain usable even at a matrix width.
    let shape = Shape {
        code: Fq3p5,
        m: 1,
        k: 2048,
        n: 512,
    };
    let fill = |start: usize, dst: &mut [u32]| {
        for (i, v) in dst.iter_mut().enumerate() {
            *v = ((start + i) as u32).wrapping_mul(0x9e3779b9);
        }
        Ok(())
    };
    let gemv = Plan::load(shape, Mode::Scaled, fill)?;
    assert!(!gemv.panels[0].queue.owner.coop_fitq);
    for code in [Fq3, Fq3p5, Fq4, Fq6] {
        let shape = Shape {
            code,
            m: 8,
            ..shape
        };
        let mut scalar = Plan::load_sibling(shape, Mode::Scaled, shape.n, Some(&gemv), fill)?;
        let mut auto = Plan::load(shape, Mode::Scaled, fill)?;
        for m in [4, 8] {
            assert!(!scalar.uses_cooperative(m));
            let a: Vec<_> = (0..m * shape.k)
                .map(|i| [i8::MIN, i8::MAX, 0, 1][i / 128 % 4])
                .collect();
            let sums: Vec<_> = a
                .as_chunks::<128>()
                .0
                .iter()
                .map(|x| 128 * i32::from(x[0]))
                .collect();
            let x = Input {
                a_i8: &a,
                sum_a: &sums,
                alpha_b: &vec![0.123; sums.len()],
                s_row: &vec![0.789; shape.n],
                unit: 0.125,
            };
            let mut expected = vec![0.; m * shape.n];
            let mut actual = vec![0.; m * shape.n];
            scalar
                .submit_async(m, &x, false)?
                .finish(Output::Scaled(&mut expected))?;
            auto.submit_async(m, &x, false)?
                .finish(Output::Scaled(&mut actual))?;
            assert!(expected.iter().any(|&x| x != 0.));
            assert!(actual
                .iter()
                .zip(expected)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
    }
    Ok(())
}

// Replay the two recorded commands against identical resident buffers.
// No timed host packing, allocation, pipeline construction or readback.
fn arm(plan: &mut Plan, cmd: vk::CommandBuffer, m: usize, expected: &[f32]) -> R<u128> {
    let q = &mut plan.panels[0].queue;
    q.write(2, &vec![0xff; expected.len() * 4]);
    q.submit_cmd(cmd)?;
    q.wait()?;
    let mut times = [0; 31];
    for t in &mut times {
        let start = Instant::now();
        q.submit_cmd(cmd)?;
        q.wait()?;
        *t = start.elapsed().as_nanos();
    }
    let mut out = vec![0.; expected.len()];
    PendingBatch {
        plan,
        rows: m,
        submitted: false,
        output: PackedOutput::Full,
    }
    .finish(Output::Scaled(&mut out))?;
    assert!(out
        .iter()
        .zip(expected)
        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
    times.sort_unstable();
    Ok(times[15])
}

#[test]
#[ignore = "live Vulkan 1.3 + KHR cooperative matrix, run in release mode"]
fn fitq_cooperative_abba() -> R<()> {
    use CodeId::*;
    for code in [Fq3p5, Fq3, Fq4, Fq6] {
        for (k, n) in [(2048, 512), (512, 2048), (2048, 2048), (2048, 16384)] {
            let shape = Shape { code, m: 8, k, n };
            for seed in [11u32, 29, 47] {
                let random = |i: usize| {
                    let x = (i as u32).wrapping_add(seed).wrapping_mul(0x9e3779b9);
                    (x ^ (x >> 16)).wrapping_mul(0x85ebca6b).rotate_left(13)
                };
                let mut plan = Plan::load(shape, Mode::Scaled, |start, dst| {
                    for (i, v) in dst.iter_mut().enumerate() {
                        *v = random(start + i);
                    }
                    Ok(())
                })?;
                assert_eq!(plan.weight_bytes(), shape.stream_words()? * 4);
                let p = &mut plan.panels[0];
                let q = &p.queue;
                assert_eq!(
                    p.cooperative.take(),
                    Some(q.variants.len()),
                    "matrix pipeline required"
                );
                if matches!(code, Fq3p5) && n == 512 && seed == 11 {
                    let mut driver = vk::PhysicalDeviceDriverProperties::default();
                    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
                    // SAFETY: live physical device and an initialized properties chain.
                    unsafe {
                        q.owner
                            .context
                            .instance
                            .get_physical_device_properties2(q.owner.pd, &mut props);
                    }
                    eprintln!(
                        "device={:?} driver={:?} id={} subgroup={}",
                        props.properties.device_name_as_c_str().unwrap(),
                        driver.driver_info_as_c_str().unwrap(),
                        driver.driver_id.as_raw(),
                        plan.subgroup_size()
                    );
                }
                for m in [1, 4, 8] {
                    let mut a = Vec::with_capacity(m * k);
                    let mut sums = Vec::with_capacity(m * k / 128);
                    let mut alpha = Vec::with_capacity(m * k / 128);
                    for mb in 0..m * k / 128 {
                        // Include both FWHT and identity inputs in the forced
                        // comparison, even where automatic dispatch is scalar.
                        #[cfg(target_arch = "aarch64")]
                        if seed != 11 {
                            let x = std::array::from_fn(|i| {
                                (random(mb * 128 + i) as i16) as f32 / 17003.
                            });
                            let signs =
                                std::array::from_fn(|i| random(mb % (k / 128) * 16 + i + 83) as u8);
                            let act = fitq::activation::Activation128::prepare(
                                &x,
                                (seed == 29).then_some(&signs),
                            )
                            .unwrap();
                            a.extend_from_slice(&act.q);
                            sums.push(act.sum);
                            alpha.push(act.scale);
                            continue;
                        }
                        let q: [i8; 128] = std::array::from_fn(|i| random(mb * 128 + i + 77) as i8);
                        a.extend_from_slice(&q);
                        sums.push(q.iter().map(|&x| i32::from(x)).sum());
                        alpha.push((1 + mb % 17) as f32 / 101.);
                    }
                    let scales: Vec<_> = (0..n).map(|i| (1 + i % 31) as f32 / 103.).collect();
                    let x = Input {
                        a_i8: &a,
                        sum_a: &sums,
                        alpha_b: &alpha,
                        s_row: &scales,
                        unit: 0.03125,
                    };
                    let mut expected = vec![0.; m * n];
                    plan.submit_async(m, &x, false)?
                        .finish(Output::Scaled(&mut expected))?;
                    let q = &plan.panels[0].queue;
                    let a = q.variants[shape.bucket(m, Mode::Scaled).0].1;
                    let b = q.cmd;
                    assert!(a != b);
                    for block in 0..4 {
                        let mut ns = [0; 4];
                        for (t, cmd) in ns.iter_mut().zip([a, b, b, a]) {
                            *t = arm(&mut plan, cmd, m, &expected)?;
                        }
                        let [a1, b1, b2, a2] = ns;
                        eprintln!("ABBA,{code:?},{k},{n},{m},{seed},{block},{a1},{b1},{b2},{a2}");
                    }
                }
            }
        }
    }
    Ok(())
}
