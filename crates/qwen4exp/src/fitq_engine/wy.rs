//! Chunked gated delta rule for the experimental QFloat graph only.
//! Per worker, reuse a fixed number of 64 x 128 panels across all heads.
use super::*;

const C: usize = 64;
type Row = [f32; 128];

pub(super) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("OXE_FITQ_WY").as_deref() == Ok("1"))
}

// Four independent time steps share one 16-lane load from the state.
// Fused arithmetic is intentional in this graph.
fn product(a: &[Row], b: &[Row], dst: &mut [Row]) {
    use std::arch::aarch64::*;
    assert_eq!(a.len(), dst.len());
    assert_eq!(b.len(), 128);
    for (src, out) in a.as_chunks::<4>().0.iter().zip(dst.as_chunks_mut::<4>().0) {
        for col in (0..128).step_by(16) {
            // SAFETY: all rows have 128 lanes. col + 4*j spans four
            // consecutive vectors within the same 16-column tile.
            unsafe {
                let mut acc = [[vdupq_n_f32(0.); 4]; 4];
                for (k, row) in b.iter().enumerate() {
                    for (j, lane) in acc.iter_mut().enumerate() {
                        let w = vld1q_f32(row.as_ptr().add(col + 4 * j));
                        for (value, input) in lane.iter_mut().zip(src) {
                            *value = vfmaq_n_f32(*value, w, input[k]);
                        }
                    }
                }
                for i in 0..4 {
                    for (j, lane) in acc.iter().enumerate() {
                        vst1q_f32(out[i].as_mut_ptr().add(col + 4 * j), lane[i]);
                    }
                }
            }
        }
    }
}

fn inner(a: &Row, b: &Row) -> f32 {
    let mut sums = [0f32; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for i in 0..8 {
            sums[i] = x[i].mul_add(y[i], sums[i]);
        }
    }
    sums.iter().sum()
}

struct Chunk {
    q: Vec<Row>,
    k: Vec<Row>,
    u: Vec<Row>,
    predicted: Vec<Row>,
    output: Vec<Row>,
    decay: [f32; C],
    beta: [f32; C],
}
impl Chunk {
    fn new() -> Self {
        Self {
            q: vec![[0.; 128]; C],
            k: vec![[0.; 128]; C],
            u: vec![[0.; 128]; C],
            predicted: vec![[0.; 128]; C],
            output: vec![[0.; 128]; C],
            decay: [0.; C],
            beta: [0.; C],
        }
    }
    fn solve(&mut self, state: &mut [Row]) {
        product(&self.k, state, &mut self.predicted);
        product(&self.q, state, &mut self.output);
        let mut prefix = 1.;
        for t in 0..C {
            prefix *= self.decay[t];
            let pred = &mut self.predicted[t];
            let y = &mut self.output[t];
            for i in 0..128 {
                pred[i] *= prefix;
                y[i] *= prefix;
            }
            // Forward substitution for the strictly lower-triangular K K^T
            // term. Form decay products backwards, avoiding division by a
            // potentially underflowed prefix.
            let mut weight = 1.;
            for s in (0..t).rev() {
                weight *= self.decay[s + 1];
                let kk = weight * inner(&self.k[t], &self.k[s]);
                let qk = weight * inner(&self.q[t], &self.k[s]);
                for i in 0..128 {
                    pred[i] = kk.mul_add(self.u[s][i], pred[i]);
                    y[i] = qk.mul_add(self.u[s][i], y[i]);
                }
            }
            let diag = inner(&self.q[t], &self.k[t]);
            for i in 0..128 {
                self.u[t][i] = self.beta[t] * (self.u[t][i] - pred[i]);
                y[i] = diag.mul_add(self.u[t][i], y[i]);
            }
        }
        // S' = decay * S + K^T U, with the suffix decay folded into U.
        let mut suffix = 1.;
        for t in (0..C).rev() {
            for x in &mut self.u[t] {
                *x *= suffix;
            }
            suffix *= self.decay[t];
        }
        for (j, row) in state.iter_mut().enumerate() {
            for x in row.iter_mut() {
                *x *= prefix;
            }
            for t in 0..C {
                let key = self.k[t][j];
                for (dst, &v) in row.iter_mut().zip(&self.u[t]) {
                    *dst = key.mul_add(v, *dst);
                }
            }
        }
    }
}

thread_local! {static CHUNK: std::cell::RefCell<Chunk> = std::cell::RefCell::new(Chunk::new());}

pub(super) fn head(
    shape: Shape,
    h: usize,
    state: &mut [f32; 16384],
    params: (f32, f32, &[f32]),
    inputs: [&[f32]; 3],
    dst: &mut [f32],
    width: usize,
) -> Result<()> {
    let [qkv, alpha, beta] = inputs;
    let nk = shape.keys * 128;
    let stride = 2 * nk + shape.values * 128;
    let off = h / (shape.values / shape.keys) * 128;
    let (a_log, dt, norm) = params;
    let rate = -a_log.exp();
    CHUNK.with_borrow_mut(|chunk| {
        for (batch, rows) in qkv.chunks_exact(C * stride).enumerate() {
            for (t, row) in rows.chunks_exact(stride).enumerate() {
                chunk.q[t].copy_from_slice(&row[off..off + 128]);
                chunk.k[t].copy_from_slice(&row[nk + off..nk + off + 128]);
                chunk.u[t].copy_from_slice(&row[2 * nk + h * 128..][..128]);
                let i = (batch * C + t) * shape.values + h;
                let a = alpha[i] + dt;
                chunk.decay[t] = (rate * (a.max(0.) + (-a.abs()).exp().ln_1p())).exp();
                chunk.beta[t] = sigmoid(beta[i]);
            }
            chunk.solve(state.as_chunks_mut::<128>().0);
            for (t, y) in chunk.output.iter_mut().enumerate() {
                for x in y.iter_mut() {
                    *x /= 128f32.sqrt();
                }
                rms(y, norm);
                if !y.iter().all(|x| x.is_finite()) {
                    return Err(invalid());
                }
                dst[(batch * C + t) * width..][..128].copy_from_slice(y);
            }
        }
        Ok(())
    })
}

#[test]
fn chunk_matches_serial_with_zero_decay() {
    let mut chunk = Chunk::new();
    let mut state = vec![[0.002; 128]; 128];
    let mut reference = state.clone();
    let mut expected = vec![[0f32; 128]; C];
    for (t, y) in expected.iter_mut().enumerate() {
        let decay = if t == 31 { 0. } else { 0.99 };
        chunk.decay[t] = decay;
        chunk.beta[t] = 0.75;
        for i in 0..128 {
            chunk.k[t][i] = ((t * 17 + i * 13) % 19) as f32 / 110. - 0.08;
            chunk.q[t][i] = ((t * 7 + i * 23) % 29) as f32 / 180. - 0.08;
            chunk.u[t][i] = ((t + i) % 31) as f32 / 31.;
        }
        for (j, z) in y.iter_mut().enumerate() {
            let p: f32 = reference
                .iter()
                .zip(chunk.k[t])
                .map(|(r, k)| r[j] * k)
                .sum();
            let d = chunk.beta[t] * (chunk.u[t][j] - decay * p);
            for (i, row) in reference.iter_mut().enumerate() {
                row[j] = decay * row[j] + chunk.k[t][i] * d;
                *z += row[j] * chunk.q[t][i];
            }
        }
    }
    chunk.solve(&mut state);
    for (x, y) in state
        .iter()
        .chain(&chunk.output)
        .flatten()
        .zip(reference.iter().chain(&expected).flatten())
    {
        assert!((x - y).abs() < 1e-5);
    }
}
