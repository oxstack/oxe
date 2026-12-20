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
    let before = forward(&mut draft, &input, 15);
    draft.layers[0].values[..16].fill(100.);
    assert_eq!(before, forward(&mut draft, &input, 15));
    draft.layers[4].values[..16].fill(100.);
    assert_ne!(before, forward(&mut draft, &input, 15));
    let mut logits = vec![vec![0.; g.vocab]; 15];
    for row in &mut logits {
        row[1] = 1.
    }
    let tree = draft.select(2, &input, &logits, 3);
    assert_eq!(tree.path(&[]), [0, 0, 0]); // bilinear score reverses the unary winner
    assert_eq!(tree.path(&[1]), [1, 0, 0]);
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
    let mut out = vec![];
    layer.attend(g, &q, (&k, &v), 3, &mut out, &mut vec![]);
    assert!(out.iter().all(|x| (*x - 3.).abs() < 1e-6));
}

#[test]
fn depth_requires_warm_accepts_and_respects_caps() {
    let mut d = Depth::default();
    assert_eq!(d.limit, 3);
    d.observe(3, 3, 1);
    assert_eq!(d.limit, 2);
    for next in 3..=5 {
        d.observe(1, 1, 0);
        d.observe(next - 1, next - 1, 0);
        assert_eq!(d.limit, next - 1);
        d.observe(next - 1, next - 1, 0);
        assert_eq!(d.limit, next);
    }
    d.observe(5, 5, 0);
    d.observe(5, 5, 0);
    assert_eq!(d.limit, 5);
    d.observe(5, 4, 50);
    assert_eq!(d.limit, 2);
}

#[test]
fn retained_rows_match_full_block() {
    let dir = mini_dflash();
    for had in [false, true] {
        let mut d = Draft::load_with(dir.path(), shape(), 32, true, 0, had, 16).unwrap();
        d.inject(&vec![vec![0.5; 160]; 7]);
        let input: Batch = (0..16)
            .map(|i| {
                (0..32)
                    .map(|j| ((i * 13 + j * 7) % 17) as f32 - 8.)
                    .collect()
            })
            .collect();
        let full = forward(&mut d, &input, 15);
        for depth in 1..=5 {
            let kept = forward(&mut d, &input, depth);
            assert_eq!(kept.len(), depth);
            for (a, b) in kept.iter().flatten().zip(full.iter().flatten()) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
            let tree = d.select(1, &kept, &vec![vec![0.; 4]; depth], depth);
            assert!(tree.primary.len + tree.alternate.len <= TREE_BUDGET);
            assert!(tree
                .primary
                .slice()
                .iter()
                .chain(tree.alternate.slice())
                .all(|&t| t < 4));
        }
    }
}

#[cfg(test)]
fn forward(d: &mut Draft, input: &[Row], depth: usize) -> Batch {
    let mut h = input.to_vec();
    d.forward(&mut h, depth);
    h[1..=depth].to_vec()
}

#[test]
fn q4_reused_panels_match_nano_projection() {
    for cols in [32, 128, 3072, 12288] {
        let bytes: Vec<_> = (0..8 * cols)
            .flat_map(|i| half::bf16::from_f32(((i * 37) % 131) as f32 / 64. - 1.).to_le_bytes())
            .collect();
        let m = Projection::pack(&bytes, 8, cols, true).unwrap();
        let x: Batch = (0..BLOCK)
            .map(|i| {
                (0..cols)
                    .map(|j| ((i * 97 + j) % 71) as f32 / 32. - 1.)
                    .collect()
            })
            .collect();
        let mut panels = q4::DraftPanels::default();
        let mut out = vec![vec![]; BLOCK];
        for n in [16, 4, 2, 3, 5, 6, 16] {
            m.run(&mut panels, &x, &mut out[..n], n == 16);
            let reference = m.apply(&q8::Shared::new(&x[..n]));
            assert_eq!(out[..n], reference);
        }
    }
}

#[test]
fn repeated_masks_match_independent_qkv_before_rope() {
    let dir = mini_dflash();
    for had in [false, true] {
        let d = Draft::load_with(dir.path(), shape(), 32, false, 0, had, 16).unwrap();
        let mut h = vec![vec![0.25; 32]; BLOCK];
        h[0].fill(-0.5);
        let mut w = Workspace::new();
        let l = &d.layers[0];
        l.att.prepare(&h, &mut w);
        assert_ne!(w.pre[3], w.pre[4]);
        for m in [&l.q, &l.k, &l.v] {
            let full = m.apply(&q8::Shared::new(&w.pre));
            let unique = m.apply(&q8::Shared::new(&w.pre[..5]));
            for (i, row) in full.iter().enumerate() {
                assert_eq!(row, &unique[i.min(4)]);
            }
        }
    }
}

#[test]
fn compact_q5_head_is_a_bitwise_prefix() {
    let cols = 128;
    let vocab = 96;
    let stride = cols / 32 * crate::q5::BYTES;
    let mut weights = vec![0; stride * vocab];
    for (i, dst) in weights.chunks_exact_mut(stride).enumerate() {
        let mut row: Row = (0..cols)
            .map(|j| ((i * 13 + j * 7) % 127) as f32 / 64. - 1.)
            .collect();
        crate::q5::pack_row(&mut row, dst).unwrap();
    }
    crate::q5::interleave(&mut weights, cols);
    let input: Batch = (0..15)
        .map(|i| {
            (0..cols)
                .map(|j| ((i * 31 + j) % 99) as f32 / 32. - 1.)
                .collect()
        })
        .collect();
    let mut buffers = crate::weights::Buffers::default();
    let mut project = |depth, rows| {
        q4::project::<true>(
            &q8::Shared::new(&input[..depth]),
            &weights,
            rows,
            &mut buffers,
        )
    };
    let full = project(15, vocab);
    for depth in 1..=5 {
        for rows in [32, 35, vocab] {
            let compact = project(depth, rows);
            assert_eq!(compact.len(), depth);
            for (row, reference) in compact.iter().zip(&full) {
                assert_eq!(row.len(), rows);
                assert!(row
                    .iter()
                    .zip(reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
}
