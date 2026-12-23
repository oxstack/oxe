//! Native FP16/BF16 projections with the same eight ordered FP32 chains
//! as Matrix::native_dot. A failed stage leaves both CPU inputs intact.
use super::*;
use crate::weights::Matrix;

unsafe extern "C" {
    fn nemo_metal_stage(
        runs: *const Run,
        keys: *const u32,
        experts: u32,
        k: u32,
        ids: *mut u32,
    ) -> bool;
}

pub(crate) fn route_down(
    w: &Matrix,
    x: &[Row],
    p: &[f32],
    bias: &[f32],
    k: usize,
) -> Option<(Batch, Vec<u32>)> {
    let n = bias.len();
    if !(1..=8).contains(&x.len())
        || !(32..=512).contains(&n)
        || !n.is_multiple_of(32)
        || !(1..=10).contains(&k)
        || p.len() != n * x.len()
    {
        return None;
    }
    // Map total_cmp to unsigned order on the host, including -0 and
    // subnormals. Zero is reserved for removed lanes in the shader.
    let mut keys = Vec::with_capacity(p.len());
    for (row, &b) in p.chunks_exact(x.len()).zip(bias) {
        for &v in row {
            let score = v + b;
            if !score.is_finite() {
                return None;
            }
            let bits = score.to_bits();
            keys.push(if score.is_sign_negative() {
                !bits
            } else {
                bits ^ (1 << 31)
            });
        }
    }
    stage([(w, x)], &keys, n, k)
}

pub(crate) fn merge(down: &Matrix, h: &Batch, up: &Matrix, routed: &Batch) -> Option<Batch> {
    stage([(down, h), (up, routed)], &[], 0, 0).map(|v| v.0)
}

pub(crate) struct Projection<'a> {
    w: &'a Matrix,
    image: Image,
    input: Row,
    kind: u32,
    m: usize,
}

impl<'a> Projection<'a> {
    pub(crate) fn new(w: &'a Matrix, x: &[Row]) -> Option<Self> {
        let (cols, rows, m) = (w.cols, w.rows, x.len());
        if !(1..=8).contains(&m)
            || !(32..=NANO.dense).contains(&cols)
            || !cols.is_multiple_of(32)
            || !(32..=NANO.dense).contains(&rows)
            || !rows.is_multiple_of(32)
            || x.iter().any(|r| r.len() != cols)
        {
            return None;
        }
        let kind = w.native_metal_kind()?;
        let data = w.data.get(..rows * cols * 2)?;
        let mapping = Registration::map(&w.registration.0, data);
        if mapping == 0 {
            return None;
        }
        let image = Image {
            data: data.as_ptr(),
            bytes: data.len(),
            index: ptr::null(),
            weight: 1.,
            mapping,
            row_major: 0,
            auxiliary: 0,
        };
        Some(Self {
            w,
            image,
            input: x.concat(),
            kind,
            m,
        })
    }

    pub(super) fn run(&self, dst: *mut c_void) -> Run {
        Run {
            op: 3,
            shape: [
                self.w.cols as u32,
                self.w.rows as u32,
                self.kind,
                self.m as u32,
            ],
            images: &self.image,
            x: self.input.as_ptr().cast(),
            nx: self.input.len() * 4,
            y: dst,
            ny: self.m * self.w.rows * 4,
            aux: (&0u16 as *const u16).cast(),
            na: 2,
            ids: ptr::null_mut(),
            sparse: 0,
            rank: 0,
            trace: ptr::null_mut(),
        }
    }

    pub(super) fn output(&self) -> Batch {
        vec![vec![0.; self.w.rows]; self.m]
    }
}

fn stage<const N: usize>(
    pairs: [(&Matrix, &[Row]); N],
    keys: &[u32],
    experts: usize,
    k: usize,
) -> Option<(Batch, Vec<u32>)> {
    backend()?;
    if !matches!((N, keys.is_empty()), (1, false) | (2, true)) {
        return None;
    }
    let (first, x) = pairs[0];
    let m = x.len();
    let rows = first.rows;
    if !(1..=8).contains(&m) || !(1..=NANO.d).contains(&rows) || !rows.is_multiple_of(32) {
        return None;
    }
    let projections = pairs
        .into_iter()
        .map(|(w, x)| {
            if w.rows != rows || x.len() != m {
                return None;
            }
            Projection::new(w, x)
        })
        .collect::<Option<Vec<_>>>()?;
    let mut out = vec![0f32; m * rows];
    let mut ids = vec![0; m * k];
    let runs: Vec<_> = projections
        .iter()
        .map(|p| p.run(out.as_mut_ptr().cast()))
        .collect();
    // SAFETY: one projection with m*experts keys and m*k IDs, or two
    // projections with identical outputs. Reserved vectors keep all pointers
    // stable, and Metal joins before the output and weights are released.
    let ok = unsafe {
        nemo_metal_stage(
            runs.as_ptr(),
            if N == 1 { keys.as_ptr() } else { ptr::null() },
            experts as u32,
            k as u32,
            ids.as_mut_ptr(),
        )
    };
    (ok && out.iter().all(|v: &f32| v.is_finite()) && ids.iter().all(|&id| (id as usize) < experts))
        .then(|| (batch(out, rows), ids))
}
