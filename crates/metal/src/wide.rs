//! Nanbeige target benchmark. Standalone graphs only.
use super::*;

// Only the causal prefix participates. Never expose a prediction or KV
// row belonging to padding, even when the next submission is shorter.
fn verify_width(n: usize) -> Result<usize, String> {
    match n {
        1 => Ok(1),
        2..=4 => Ok(4),
        5..=8 => Ok(8),
        9..=16 => Ok(16),
        _ => Err("expected 1 to 16 verifier rows".into()),
    }
}

#[test]
fn bounded_verifier_tiles() {
    for n in 1..=16 {
        let width = verify_width(n).unwrap();
        assert!(width >= n && [1, 4, 8, 16].contains(&width));
    }
    for n in [0, 17, usize::MAX] {
        assert!(verify_width(n).is_err());
    }
}

/// Exercise one command buffer per target submission, including all vocabulary
/// heads. Replay the same suffix so each timing starts at the same KV frontier.
pub fn wide_verify(path: &Path, input: &[u32]) -> Result<(), String> {
    use WideTile::*;
    let capacity = prompt_capacity(Some(input))?;
    if input.len() < 25 {
        return Err("expected a prompt and 16 teacher-forced tokens".into());
    }
    let model = model::load::open(path, 8, capacity, &Default::default())?;
    let mut graph = Graph::open(&model, false, capacity)?;
    let (prompt, tokens) = input.split_at(input.len() - 16);
    let pos = prompt.len();
    let pool = sched::Pool::new(&[7, 6, 5, 4, 3, 2, 1, 0], Duration::from_micros(50))
        .map_err(|e| e.to_string())?;
    let cpu = Engine::with_options(
        &model.plan,
        &model.ws,
        EngineConfig {
            n_ctx: capacity,
            logits: true,
            trace: false,
            profile: false,
        },
        EngineOptions {
            verify_lanes: 16,
            ..Default::default()
        },
    )?;
    cpu.prefill(&pool, prompt, capacity)
        .ok_or("CPU prefill failed")?;
    graph.seed(&cpu)?;
    let gold = cpu.verify(&pool, tokens);
    let mut audit = vec![0.; 16 * (VOCAB + TAPS)];
    let mut reference = vec![0.; audit.len()];
    let mut serial = vec![0.; VOCAB + TAPS];
    let mut ids = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        ids.extend(graph.run(
            pos + i,
            std::slice::from_ref(token),
            Some(&mut serial),
            None,
        )?);
        reference[i * VOCAB..(i + 1) * VOCAB].copy_from_slice(&serial[..VOCAB]);
        let start = 16 * VOCAB + i * TAPS;
        reference[start..start + TAPS].copy_from_slice(&serial[VOCAB..]);
    }
    let unequal = reference[..16 * VOCAB]
        .as_chunks::<VOCAB>()
        .0
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .zip(cpu.logits_lane(i))
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
        })
        .sum::<usize>();
    println!(
        "cpu_serial_hits={} unequal_logits={unequal}",
        ids.iter().zip(gold).filter(|(a, b)| **a == *b).count()
    );
    graph.wide_tile = Some(Integer);
    for n in (1..=16).rev() {
        let width = verify_width(n)?;
        let mut padded = [0; 16];
        padded[..n].copy_from_slice(&tokens[..n]);
        graph.valid = pos;
        let actual = graph.run(pos, &padded[..width], None, None)?;
        graph.valid = pos + n;
        if actual[..n] != ids[..n] {
            return Err(format!("padded replay mismatch at {n}"));
        }
    }
    for mode in [Integer, Split, Shared] {
        graph.wide_tile = Some(mode);
        graph.valid = pos;
        let actual = graph.run(pos, tokens, Some(&mut audit), None)?;
        if audit.iter().any(|x| !x.is_finite()) {
            return Err(format!("nonfinite {mode:?}"));
        }
        let mut quality = Quality::default();
        for (i, row) in audit[..16 * VOCAB]
            .as_chunks::<VOCAB>()
            .0
            .iter()
            .enumerate()
        {
            quality.observe(cpu.logits_lane(i), row)?;
        }
        println!(
            "mode={mode:?} mean_kl_from_cpu={} max_abs={}",
            quality.kl / 16.,
            quality.max_abs
        );
        let mut hash = Sha256::new();
        for v in &audit {
            hash.update(v.to_le_bytes());
        }
        println!(
            "mode={mode:?} prefix={pos} serial_hits={} logits_taps={:x}",
            actual.iter().zip(&ids).filter(|(a, b)| a == b).count(),
            hash.finalize()
        );
        if matches!(mode, Split) {
            reference.copy_from_slice(&audit);
        } else if audit
            .iter()
            .zip(&reference)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(format!("replay mismatch {mode:?}"));
        }
    }
    let cases = [
        (Integer, 1),
        (Integer, 4),
        (Integer, 8),
        (Integer, 16),
        (Split, 8),
        (Split, 16),
        (Shared, 16),
    ];
    for pass in 0..8 {
        for rows in [1, 4, 8, 16] {
            let start = Instant::now();
            let winners = cpu.verify(&pool, &tokens[..rows]);
            let us = start.elapsed().as_micros();
            if winners[..rows] != gold[..rows] {
                return Err("CPU replay mismatch".into());
            }
            if pass != 0 {
                println!("CPU {rows} {us}");
            }
        }
        for j in 0..cases.len() {
            let (mode, rows) = cases[(j + pass) % cases.len()];
            graph.wide_tile = Some(mode);
            graph.matrix_verify = !matches!(mode, Integer);
            graph.valid = pos;
            let start = Instant::now();
            graph.run(pos, &tokens[..rows], None, None)?;
            let us = start.elapsed().as_micros();
            if pass != 0 {
                println!("{mode:?} {rows} {us}");
            }
        }
    }
    Ok(())
}
