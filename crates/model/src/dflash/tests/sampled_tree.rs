use super::*;

#[test]
fn spec_tree_arm_rows_commit_rewind_and_sampled_driver() {
    use crate::spec_tree::Tree;
    let dir = std::env::temp_dir().join(format!("oxe-sampled-tree-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("target.gguf");
    let draft = dir.join("draft.gguf");
    mini_minicpm5_model(&target);
    write_synthetic_dspark(&draft);
    let opt = LoadOptions {
        cache_dir: Some(dir.join("cache")),
        progress: false,
        threads: 2,
        ..LoadOptions::default()
    };
    let loaded = crate::load::open(&target, 2, 256, &opt).unwrap();
    let plan = &loaded.plan;
    let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
    let cfg = EngineConfig {
        n_ctx: 256,
        logits: true,
        trace: false,
        profile: false,
    };
    let serial = Engine::new(plan, &loaded.ws, cfg.clone()).unwrap();
    let mut eng = Engine::with_options(
        plan,
        &loaded.ws,
        cfg,
        EngineOptions {
            verify_lanes: 16,
            ..Default::default()
        },
    )
    .unwrap();
    let prompt = [1, 7, 13, 19, 23, 31, 41, 11];
    let mut c = CandidateTree::root_only(17);
    for i in 1..16 {
        c.push((i - 1) / 2, i as u32, 0.5f32.powi((i + 1).ilog2() as i32))
            .unwrap();
    }
    let t = Tree::pack(&c, 16, 15).unwrap();
    eng.prefill(&pool, &prompt, 8).unwrap();
    let winners = eng.verify_tree(&pool, t.tokens(), t.parents());
    let bits = |row: &[f32]| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for i in 0..16 {
        serial.reset();
        serial.prefill(&pool, &prompt, 8).unwrap();
        let mut chain = vec![i];
        while *chain.last().unwrap() != 0 {
            chain.push(t.parents()[*chain.last().unwrap()] as usize);
        }
        for &lane in chain.iter().rev() {
            assert_eq!(serial.step(&pool, t.tokens()[lane]), winners[lane]);
            assert_eq!(bits(serial.logits()), bits(eng.logits_lane(lane)));
        }
    }
    let path = t.walk(|i, _| match i {
        0 => 2,
        2 => 6,
        6 => 14,
        _ => 12,
    });
    assert_eq!(path.lanes(), [0, 2, 6, 14]);
    eng.commit_tree(path.lanes());
    eng.commit(3);
    serial.reset();
    serial.prefill(&pool, &prompt, 8).unwrap();
    for tok in [17, 2, 6, 9] {
        serial.step(&pool, tok);
    }
    eng.step(&pool, 9);
    assert_eq!(bits(eng.logits()), bits(serial.logits()));

    eng.reset();
    serial.reset();
    let draft = DsparkModel::load_with_quant(
        &draft,
        plan.desc.n_layer,
        plan.desc.n_embd,
        plan.desc.n_vocab,
        256,
        2,
        DsparkQuant::Q8_0,
    )
    .unwrap();
    let mut driver = DsparkDriver::new(&mut eng, draft, 7).unwrap();
    driver.tree_enabled = true;
    driver.model.markov_mode = MarkovMode::Top64;
    let mut x = driver.prefill_batched(&eng, &pool, &pool, &prompt, 8);
    serial.prefill(&pool, &prompt, 8).unwrap();
    let mut out = Vec::new();
    for round in 0..3 {
        if round == 0 {
            assert!(driver.try_sampled_tree(&eng, &pool, x, &mut out, |_, _, d| d.unwrap_or(7)));
            assert!(out.len() > 1);
        } else {
            driver.step_sampled(&eng, &pool, x, 0.8, || 0.375, &mut out);
        }
        let keep = if round == 0 { 1 } else { out.len() };
        for (&lane, &next) in driver.last_path()[..keep].iter().zip(&out) {
            serial.step(&pool, x);
            assert_eq!(bits(eng.logits_lane(lane)), bits(serial.logits()));
            x = next;
        }
        driver.rewind(&eng, keep);
        assert_eq!(driver.last_path().len(), keep);
        assert_eq!(driver.model.kv_len(), serial.pos());
        assert_eq!(driver.sam.len(), serial.pos());
        assert_eq!(eng.pos(), serial.pos());
    }
    std::fs::remove_dir_all(dir).unwrap();
}
