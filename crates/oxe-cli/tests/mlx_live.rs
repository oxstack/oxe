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
