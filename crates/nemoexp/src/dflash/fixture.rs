use super::*;
use std::fs;

fn shape() -> Shape {
    Shape {
        d: 32,
        vocab: 16,
        ..crate::NANO
    }
}

pub fn mini_dflash() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let mut header = json!({});
    let mut data = vec![];
    let mut seed = 337u32;
    let mut add = |key: &str, shape: &[usize]| {
        let start = data.len();
        for i in 0..shape.iter().product() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = if shape.len() == 1 || key.ends_with("base_kernel") && (i / 32) % 4 == 0 {
                1.
            } else if key.ends_with("predecessor_codebook")
                || key.ends_with("hidden_projection.weight")
            {
                0.25
            } else if key.ends_with("successor_codebook") {
                if i < 32 {
                    0.5
                } else {
                    0.
                }
            } else {
                ((seed >> 28) as f32 - 7.5) / 512.
            };
            data.extend(half::bf16::from_f32(x).to_le_bytes());
        }
        header[key] = json!({"shape":shape,"dtype":"BF16","data_offsets":[start,data.len()]});
    };
    add("fc.weight", &[32, 160]);
    add("hidden_norm.weight", &[32]);
    add("norm.weight", &[32]);
    for i in 0..5 {
        let mut layer = |key: &str, shape: &[usize]| add(&format!("layers.{i}.{key}"), shape);
        for stage in ["attention", "mlp"] {
            layer(&format!("{stage}_conv.base_kernel"), &[2, 4, 32]);
            layer(&format!("{stage}_conv.kernel_projection.weight"), &[16, 32]);
        }
        for name in ["input_layernorm", "post_attention_layernorm"] {
            layer(&format!("{name}.weight"), &[32]);
        }
        for (part, rows) in [("q", 32), ("k", 16), ("v", 16), ("o", 32)] {
            layer(&format!("self_attn.{part}_proj.weight"), &[rows, 32]);
        }
        for part in ["q", "k"] {
            layer(&format!("self_attn.{part}_norm.weight"), &[8]);
        }
        layer("mlp.gate_proj.weight", &[128, 32]);
        layer("mlp.up_proj.weight", &[128, 32]);
        layer("mlp.down_proj.weight", &[32, 128]);
    }
    add("candidate_selector.hidden_projection.weight", &[32, 32]);
    add("candidate_selector.predecessor_codebook", &[16, 32]);
    add("candidate_selector.successor_codebook", &[16, 32]);
    assert_eq!(header.as_object().unwrap().len(), 81);
    let mut header = header.to_string();
    while !header.len().is_multiple_of(8) {
        header.push(' ')
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(data);
    fs::write(dir.path().join("model.safetensors"), file).unwrap();
    fs::write(
        dir.path().join("config.json"),
        Geometry::new(shape()).contract().to_string(),
    )
    .unwrap();
    dir
}

#[test]
fn contract_and_math() {
    let dir = mini_dflash();
    let load = || Draft::load(dir.path(), shape(), 32, true, 0);
    let mut draft = load().unwrap();
    let g = draft.g;
    let x = vec![vec![1.; 160]; 6];
    draft.inject(&x);
    assert_ne!(&draft.layers[0].keys[..16], &draft.layers[0].keys[16..32]);
    assert_eq!(&draft.layers[4].keys[..16], &draft.layers[4].keys[16..32]);
    let input = vec![vec![1.; 32]; 16];
    let before = draft.forward(input.clone());
    draft.layers[0].values[..16].fill(100.);
    assert_eq!(before, draft.forward(input.clone()));
    draft.layers[4].values[..16].fill(100.);
    assert_ne!(before, draft.forward(input.clone()));
    let mut logits = vec![vec![0.; g.vocab]; 15];
    for row in &mut logits {
        row[1] = 1.
    }
    let tree = draft.select(2, &input, &logits, 3);
    assert_eq!(tree.path(&[]), [0, 0, 0]); // bilinear score reverses the unary winner
    assert!(tree.0.iter().any(|p| p[0] == 1));
    let mut config = g.contract();
    for key in ["no_rope_layers", "sliding_window", "dflash_config"] {
        let mut bad = config.clone();
        bad[key] = json!(null);
        fs::write(dir.path().join("config.json"), bad.to_string()).unwrap();
        assert!(load().is_err());
    }
    config["dflash_config"]["tap_mode"] = json!("hidden");
    fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    assert!(load().is_err());
}
#[test]
fn causal_four_tap_both_sides() {
    let dir = mini_dflash();
    let draft = Draft::load(dir.path(), shape(), 32, false, 0).unwrap();
    let conv = &draft.layers[0].att;
    let x: Batch = (1..=5).map(|i| vec![i as f32; 32]).collect();
    let delta = vec![(0..16).map(|i| i as f32).collect::<Row>(); 5];
    for side in 0..2 {
        let mut y = vec![vec![0.; 32]; 5];
        conv.add(&mut y, &x, &delta, side);
        for (b, row) in y.iter().enumerate() {
            for (j, a) in row.iter().enumerate() {
                let expected: f32 = (0..=b.min(3))
                    .map(|t| {
                        let k = side * 4 + t;
                        (conv.base[32 * k + j] + (k * 2 + j / 16) as f32) * (b + 1 - t) as f32
                    })
                    .sum();
                assert_eq!(*a, expected);
            }
        }
    }
}

#[test]
fn noncausal_block_and_window_boundary() {
    let dir = mini_dflash();
    let mut draft = Draft::load(dir.path(), shape(), 32, false, 0).unwrap();
    let g = draft.g;
    let layer = &mut draft.layers[0];
    layer.keys = vec![0.; 6 * g.kv];
    layer.values = vec![0.; 6 * g.kv];
    layer.values[2 * g.kv..3 * g.kv].fill(99.);
    layer.values[3 * g.kv..4 * g.kv].fill(19.);
    let q = vec![0.; g.d];
    let k = vec![vec![0.; g.kv]; 16];
    let mut v = k.clone();
    v[15].fill(38.);
    // Query at position 6 sees positions 3..5 and the entire mask block.
    let out = layer.attend(g, &q, &k, &v, 3);
    assert!(out.iter().all(|x| (*x - 3.).abs() < 1e-6));
}
