//! Allocation-free single-token references. Callers own all persistent state.
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

pub fn read<const N: usize>(streams: &[[f32; N]; 3], logits: [f32; 3], out: &mut [f32; N]) {
    out.fill(0.);
    for (row, r) in streams.iter().zip(logits.map(sigmoid)) {
        for (dst, &x) in out.iter_mut().zip(row) {
            *dst += r * x
        }
    }
}

/// Capture both pre-mixer inputs before any stream is updated. The two
/// projected inputs have separate RMSNorm weights in the checkpoint.
pub fn shortcut_moe_pos1<const N: usize>(
    streams: &[[f32; N]; 3],
    mixer: [f32; 3],
    router: [f32; 3],
    x: &mut [f32; N],
    shortcut: &mut [f32; N],
) {
    read(streams, mixer, x);
    read(streams, router, shortcut);
}

pub fn write<const N: usize>(
    streams: &mut [[f32; N]; 3],
    update: &[f32; N],
    write_logits: [f32; 3],
    retention: [f32; 3],
) {
    for i in 0..3 {
        let d = 1. - 0.1 * sigmoid(-retention[i]);
        let w = 2. * sigmoid(write_logits[i]);
        for (x, &v) in streams[i].iter_mut().zip(update) {
            *x = d * *x + w * v;
        }
    }
}

pub fn rms_norm<const N: usize>(x: &mut [f32; N], weights: &[f32; N]) {
    let inv = (x.iter().map(|v| v * v).sum::<f32>() / N as f32 + 1e-5)
        .sqrt()
        .recip();
    for (v, &w) in x.iter_mut().zip(weights) {
        *v = *v * inv * w;
    }
}
pub const DK: usize = 128;
pub const DV: usize = 64;
pub type State = [[f32; DK]; DV];

pub struct Step<'a> {
    pub decay: f32,
    pub beta: [f32; 3],
    /// L2-normalized after convolution and SiLU.
    pub keys: &'a [[f32; DK]; 3],
    pub values: &'a [[f32; DV]; 3],
    pub query: &'a [f32; DK],
}

fn dot(a: &[f32; DK], b: &[f32; DK]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// One GDP head. Rows are independent, but each reflection reads the
/// completed previous update. Decay and query each occur only once.
pub fn step(state: &mut State, input: &Step<'_>, out: &mut [f32; DV]) {
    for (i, row) in state.iter_mut().enumerate() {
        for x in row.iter_mut() {
            *x *= input.decay;
        }
        for j in 0..3 {
            let k = &input.keys[j];
            let d = input.beta[j] * (input.values[j][i] - dot(row, k));
            for (x, &v) in row.iter_mut().zip(k) {
                *x += d * v;
            }
        }
        out[i] = dot(row, input.query) / (DK as f32).sqrt();
    }
}
pub fn gated_norm(out: &mut [f32; DV], gate: &[f32; DV], weights: &[f32; DV]) {
    for (x, &g) in out.iter_mut().zip(gate) {
        *x *= g * sigmoid(g)
    }
    rms_norm(out, weights);
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Route {
    pub id: usize,
    pub weight: f32,
}

/// Bias affects selection only. Earlier IDs win ties. Fail closed on invalid
/// logits or a selected set with no representable probability mass.
pub fn route(logits: &[f32; 512], bias: &[f32; 512]) -> Option<[Route; 10]> {
    let mut selected = [Route { id: 0, weight: 0. }; 10];
    let mut scores = [f32::NEG_INFINITY; 10];
    for (id, (&x, &b)) in logits.iter().zip(bias).enumerate() {
        if !x.is_finite() || !b.is_finite() {
            return None;
        }
        let weight = sigmoid(x);
        let score = weight + b;
        if score <= scores[9] {
            continue;
        }
        let pos = scores.partition_point(|&v| v >= score);
        scores.copy_within(pos..9, pos + 1);
        selected.copy_within(pos..9, pos + 1);
        scores[pos] = score;
        selected[pos] = Route { id, weight };
    }
    let sum = selected.iter().map(|r| r.weight).sum::<f32>();
    if sum == 0. {
        return None;
    }
    for r in &mut selected {
        r.weight = r.weight / sum * 3.16;
    }
    Some(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_shortcut() {
        let mut streams = [[1., 2.], [3., 4.], [5., 6.]];
        let mut x = [0.; 2];
        let mut shortcut = x;
        shortcut_moe_pos1(&streams, [0.; 3], [1., 0., -1.], &mut x, &mut shortcut);
        assert_eq!(x, [4.5, 6.]);
        let project = |v: [f32; 2]| route(&std::array::from_fn(|i| v[i % 2]), &[0.; 512]).unwrap();
        let before = project(shortcut);
        write(&mut streams, &[100., -100.], [0.; 3], [0.; 3]);
        assert_eq!(streams[0], [100.95, -98.1]);
        read(&streams, [1., 0., -1.], &mut x);
        assert_ne!(project(x), before);
        assert_eq!(project(shortcut), before);
        assert_eq!(
            shortcut,
            [
                sigmoid(1.) + 1.5 + 5. * sigmoid(-1.),
                2. * sigmoid(1.) + 2. + 6. * sigmoid(-1.)
            ]
        );
    }
    #[test]
    fn rank_three_matrix_product() {
        // Independent dense 3x3 affine product on the active subspace,
        // with overlapping directions so simultaneous updates would fail.
        let mut keys = [[0.; DK]; 3];
        keys[0][..3].copy_from_slice(&[0.6, 0.8, 0.]);
        keys[1][..3].copy_from_slice(&[0., 0.8, 0.6]);
        keys[2][..3].copy_from_slice(&[0.8, 0., 0.6]);
        let mut q = [0.; DK];
        q[..3].copy_from_slice(&[1., -2., 3.]);
        let input = Step {
            decay: 0.75,
            beta: [0.25, 0.5, 1.5],
            keys: &keys,
            values: &[[2.; DV], [-1.; DV], [3.; DV]],
            query: &q,
        };
        let mut state = [[2.; DK]; DV];
        let mut out = [0.; DV];
        step(&mut state, &input, &mut out);
        let mut r = [1.5f64; 3];
        for (j, k) in keys.iter().enumerate() {
            let b = input.beta[j] as f64;
            r = std::array::from_fn(|i| {
                (0..3)
                    .map(|l| r[l] * (f64::from(i == l) - b * k[l] as f64 * k[i] as f64))
                    .sum::<f64>()
                    + b * input.values[j][0] as f64 * k[i] as f64
            });
        }
        for row in state {
            for (x, y) in row.iter().zip(r) {
                assert!((*x as f64 - y).abs() < 1e-6)
            }
            assert_eq!(row[3], 1.5);
        }
        assert!((out[0] as f64 - (r[0] - 2. * r[1] + 3. * r[2]) / 128f64.sqrt()).abs() < 1e-6);
    }
    #[test]
    fn linear_state_and_gate() {
        let run = |v| {
            let mut state = [[v; DK]; DV];
            let mut out = [0.; DV];
            step(
                &mut state,
                &Step {
                    decay: 0.5,
                    beta: [0.5; 3],
                    keys: &[[0.0625; DK]; 3],
                    values: &[[0.; DV]; 3],
                    query: &[1.; DK],
                },
                &mut out,
            );
            out
        };
        assert_ne!(run(1.)[0], 0.);
        assert_eq!(run(2.), run(1.).map(|v| 2. * v));
        let mut out = [1.; DV];
        let mut gate = [1.; DV];
        gate[0] = 0.;
        gated_norm(&mut out, &gate, &[2.; DV]);
        assert_eq!(out[0], 0.);
        let a = sigmoid(1.);
        assert!((out[1] - 2. * a / (a * a * 63. / 64. + 1e-5).sqrt()).abs() < 1e-5);
    }
    #[test]
    fn deterministic_score_bias() {
        let mut bias = [0.; 512];
        let mut logits = bias;
        bias[511] = 2.;
        logits[511] = -(3f32).ln();
        let r = route(&logits, &bias).unwrap();
        assert_eq!(r.map(|x| x.id), [511, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(r[0].weight * 2., r[1].weight);
        assert!((r.iter().map(|v| v.weight).sum::<f32>() - 3.16).abs() < 1e-6);
        assert!(route(&[f32::NAN; 512], &bias).is_none());
        assert!(route(&[-1000.; 512], &bias).is_none());
    }
}
