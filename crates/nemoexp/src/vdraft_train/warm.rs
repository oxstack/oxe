use super::*;

const WINDOW: usize = 512;
type Row = [f32; 256];

/// Two layers of FP16-rounded K/V, widened for SIMD. Stage the current
/// slot separately so a rejection cannot destroy a wrapped history row.
pub struct WarmKv {
    pos: u32,
    rows: [Vec<Row>; 2],
    pending: [Row; 2],
}
impl Default for WarmKv {
    fn default() -> Self {
        Self {
            pos: 0,
            rows: std::array::from_fn(|_| vec![[0.; 256]; WINDOW]),
            pending: [[0.; 256]; 2],
        }
    }
}
impl WarmKv {
    pub fn reset(&mut self) {
        self.pos = 0
    }
    fn commit(&mut self) {
        for (rows, row) in self.rows.iter_mut().zip(&self.pending) {
            rows[self.pos as usize % WINDOW] = *row
        }
        self.pos += 1;
    }
    pub(super) fn attend(&mut self, layer: usize, a: &mut Matrix, b: &mut Matrix) {
        let qkv = &mut a.y[..640];
        rope(qkv, 1., self.pos);
        for x in qkv.iter_mut() {
            *x = f16::from_f32(*x).to_f32()
        }
        self.pending[layer].copy_from_slice(&qkv[D..]);
        let slot = self.pos as usize % WINDOW;
        let row = |j: usize| {
            if j == slot {
                &self.pending[layer]
            } else {
                &self.rows[layer][j]
            }
        };
        let len = (self.pos as usize + 1).min(WINDOW);
        for (head, q) in qkv[..D].as_chunks::<64>().0.iter().enumerate() {
            let k = head / 3 * 64;
            let out = &mut b.x[head * 64..][..64];
            out.fill(0.);
            let mut scores = [0.; WINDOW];
            for (j, s) in scores[..len].iter_mut().enumerate() {
                *s = dot(q, &row(j)[k..][..64]) / 8.
            }
            let max = scores[..len]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            // v73 split-K with four HVX workers. Each worker maintains its
            // own running max over chunks tid, tid+4 before the final merge.
            const WORKERS: usize = 4;
            for tid in 0..WORKERS.min(len.div_ceil(64)) {
                let mut partial = [0.; 64];
                let mut denom = 0.;
                let mut local = f32::NEG_INFINITY;
                for (c, p) in scores[..len]
                    .chunks_mut(64)
                    .enumerate()
                    .skip(tid)
                    .step_by(WORKERS)
                {
                    let next = p.iter().copied().fold(local, f32::max);
                    if next > local && denom > 0. {
                        let correction = probabilities(&mut [local], next);
                        denom *= correction;
                        for v in &mut partial {
                            *v *= correction
                        }
                    }
                    local = next;
                    denom += probabilities(p, local);
                    for (j, &weight) in p.iter().enumerate() {
                        axpy(&mut partial, &row(c * 64 + j)[128 + k..][..64], weight)
                    }
                }
                let correction = probabilities(&mut [local], max);
                sum += correction * denom;
                axpy(out, &partial, correction);
            }
            let inv = reciprocal(sum);
            for x in out {
                *x *= inv
            }
        }
    }
}

impl Trainer {
    pub fn accepted_warm(
        &mut self,
        kv: &mut WarmKv,
        h: &[f32; H],
        edges: &[Edge],
    ) -> Result<usize, String> {
        if !(1..=T).contains(&edges.len())
            || !self.layers[0].param.m.is_empty()
            || kv.pos.checked_add(edges.len() as u32).is_none()
        {
            return Err("invalid warm evaluation".into());
        }
        for (i, e) in edges.iter().enumerate() {
            self.seeds[0] = self.index(e.seed);
            if self.seeds[0] == V {
                if i == 0 {
                    kv.reset()
                }
                return Ok(i);
            }
            self.forward(h, 1, true, Some(kv));
            if self.prefix(std::slice::from_ref(e))? == 0 {
                return Ok(i);
            }
            kv.commit();
        }
        Ok(edges.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wrap_and_reject() {
        let mut kv = WarmKv::default();
        let mut a = Matrix::new(SHAPES[1], &mut 0, true);
        let mut b = Matrix::new(SHAPES[2], &mut 0, true);
        // Uniform scores give an independent sliding mean oracle. Stage a
        // rejected outlier at each boundary before committing the real row.
        for pos in 0..516 {
            for value in [-1000., pos as f32] {
                a.y[512..640].fill(value);
                a.y[D] = 1.;
                a.y[D + 1] = 0.;
                kv.attend(0, &mut a, &mut b);
                if value >= 0. {
                    let expected = (pos + (pos + 1usize).saturating_sub(WINDOW)) as f32 * 0.5;
                    assert!(b.x[..D].iter().all(|v| (v - expected).abs() < 0.001));
                    assert_eq!(kv.pending[0][0], f16::from_f32((pos as f32).cos()).to_f32());
                    kv.commit()
                }
            }
        }
        kv.reset();
        a.y[512..640].fill(7.);
        kv.attend(0, &mut a, &mut b);
        assert!((b.x[0] - 7.).abs() < 1e-5);
    }
}
