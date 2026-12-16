//! Manual greedy receipt for a local Qwen2.5 Instruct checkpoint.
use serde_json::json;
use sha2::{Digest, Sha256};
use std::time::Instant;

#[test]
#[ignore = "requires a real Qwen2.5 MLX checkpoint"]
fn greedy_receipt() {
    let dir =
        std::path::PathBuf::from(std::env::var_os("MLX_CHECKPOINT").expect("set MLX_CHECKPOINT"));
    let tok = tokenizer::Tokenizer::from_hf(&dir).unwrap();
    let model = model::mlx::Model::open(&dir).unwrap();
    let model = if std::env::var_os("MLX_SCALAR").is_some() {
        model.with_scalar_reference()
    } else {
        model
    };
    let receipt: serde_json::Value = serde_json::from_str(include_str!(
        "../../../docs/lab-notes/V080-MLX-SAFETENSORS-BENCH.json"
    ))
    .unwrap();
    let cases = receipt["plain"]["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        let question = case["prompt"].as_str().unwrap();
        let text = format!("<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n");
        let input = tok.encode(&text, false, true);
        let mut kv = model.cache(256).unwrap();
        let mut ids = vec![];
        let start = Instant::now();
        let mut logits = model.forward(&mut kv, &input).unwrap();
        ids.push(server::sampling::argmax(&logits));
        let ttft = start.elapsed().as_secs_f64();
        let decode = Instant::now();
        while ids.len() < 24 && !tok.is_eog(*ids.last().unwrap()) {
            logits = model.forward(&mut kv, &[*ids.last().unwrap()]).unwrap();
            ids.push(server::sampling::argmax(&logits));
        }
        let elapsed = decode.elapsed().as_secs_f64();
        let output = tok.decode(&ids, false);
        let digest = format!("{:x}", Sha256::digest(output.as_bytes()));
        assert_eq!(json!(input), case["input_ids"]);
        assert_eq!(json!(ids), case["output_ids"]);
        assert_eq!(digest, case["output_sha256"]);
        println!(
            "{}",
            json!({
                "prompt": question,
                "input_ids": input,
                "output_ids": ids,
                "output": output,
                "output_sha256": digest,
                "ttft_ms": ttft*1000.,
                "prefill_tps": input.len() as f64/ttft,
                "decode_tps": (ids.len()-1) as f64/elapsed
            })
        );
    }
}

/// Run CPU first to record full logits, then compare on the same greedy prefix.
/// Each backend also generates independently to catch divergent continuations.
#[test]
#[ignore = "requires MLX_CHECKPOINT and MLX_LOGITS scratch file"]
fn metal_receipt() {
    use std::io::{Read, Write};
    let dir = std::path::PathBuf::from(std::env::var_os("MLX_CHECKPOINT").unwrap());
    let tok = tokenizer::Tokenizer::from_hf(&dir).unwrap();
    let model = model::mlx::Model::open(&dir).unwrap();
    let gpu = std::env::var("OXE_METAL").as_deref() == Ok("on");
    let file = std::env::var_os("MLX_LOGITS").unwrap();
    let mut data = if gpu {
        std::fs::File::open(file)
    } else {
        std::fs::File::create_new(file)
    }
    .unwrap();
    let receipt: serde_json::Value = serde_json::from_str(include_str!(
        "../../../docs/lab-notes/V080-MLX-SAFETENSORS-BENCH.json"
    ))
    .unwrap();
    let mut cases: Vec<_> = receipt["plain"]["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["prompt"].as_str().unwrap().to_owned(), 24))
        .collect();
    for n in [128, 224] {
        cases.push((
            format!(
                "{}\nWrite a detailed story about the lighthouse keeper in at least 300 words.",
                "The waves rolled past the old lighthouse at dawn. ".repeat(n)
            ),
            128,
        ));
    }
    let mut kv = model.cache(256).unwrap();
    for (i, (question, limit)) in cases.into_iter().enumerate() {
        if i == 4 {
            drop(kv);
            kv = model.cache(4096).unwrap();
        }
        assert_eq!(kv.uses_metal(), gpu);
        kv.rewind(0).unwrap();
        let input = tok.encode(
            &format!("<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"),
            false,
            true,
        );
        let mut ids = vec![];
        let start = Instant::now();
        let mut logits = model.forward(&mut kv, &input).unwrap();
        ids.push(server::sampling::argmax(&logits));
        let ttft = start.elapsed().as_secs_f64();
        let decode = Instant::now();
        while ids.len() < limit && !tok.is_eog(*ids.last().unwrap()) {
            logits = model.forward(&mut kv, &[*ids.last().unwrap()]).unwrap();
            ids.push(server::sampling::argmax(&logits));
        }
        let elapsed = decode.elapsed().as_secs_f64();
        kv.rewind(0).unwrap();
        let mut max_abs = 0f32;
        let mut min_cos = 1f64;
        let mut matched = 0;
        let mut prev = 0;
        let mut cpu_ids = Vec::new();
        let mut kl_max = 0f64;
        for step in 0..limit {
            let mut bytes = [0; 4];
            let row = model
                .forward(
                    &mut kv,
                    if step == 0 {
                        &input
                    } else {
                        std::slice::from_ref(&prev)
                    },
                )
                .unwrap();
            if gpu {
                data.read_exact(&mut bytes).unwrap();
                prev = u32::from_le_bytes(bytes);
                cpu_ids.push(prev);
                matched += usize::from(server::sampling::argmax(&row) == prev);
                let mut buf = vec![0; row.len() * 4];
                data.read_exact(&mut buf).unwrap();
                let (mut aa, mut ab, mut bb) = (0., 0., 0.);
                for (&a, b) in row.iter().zip(buf.as_chunks::<4>().0) {
                    let b = f32::from_le_bytes(*b);
                    max_abs = max_abs.max((a - b).abs());
                    let (a, b) = (a as f64, b as f64);
                    aa += a * a;
                    ab += a * b;
                    bb += b * b;
                }
                min_cos = min_cos.min(ab / (aa * bb).sqrt());
                let cpu: Vec<_> = buf
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|v| f32::from_le_bytes(*v) as f64)
                    .collect();
                let log_z = |v: &[f64]| {
                    let peak = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    peak + v.iter().map(|x| (x - peak).exp()).sum::<f64>().ln()
                };
                let gpu_row: Vec<_> = row.iter().map(|&v| v as f64).collect();
                let za = log_z(&cpu);
                let zb = log_z(&gpu_row);
                let kl = cpu
                    .iter()
                    .zip(&gpu_row)
                    .map(|(&a, &b)| (a - za).exp() * (a - za - b + zb))
                    .sum::<f64>();
                kl_max = kl_max.max(kl);
            } else {
                prev = *ids.get(step).expect("missing CPU token");
                assert_eq!(server::sampling::argmax(&row), prev);
                data.write_all(&prev.to_le_bytes()).unwrap();
                data.write_all(&row.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                    .unwrap();
            }
            if tok.is_eog(prev) {
                break;
            }
        }
        let exact = cpu_ids.iter().zip(&ids).filter(|(a, b)| a == b).count();
        println!(
            "{}",
            json!({"case":i,"input":input.len(),"ids":ids,"ttft_ms":ttft*1000.,"decode_s":elapsed,"prefill_tps":input.len() as f64/ttft,"decode_tps":(ids.len()-1) as f64/elapsed,"comparison":gpu.then(||json!({"max_abs":max_abs,"min_cos":min_cos,"teacher_forced_matches":matched,"greedy_matches":exact,"cpu_tokens":cpu_ids.len(),"max_kl_cpu_gpu":kl_max}))})
        );
    }
}
