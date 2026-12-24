//! Opt-in PHOTON-TURBO editing. Patch order and clean K/V live for one edit.
use crate::FlowInputs;
use image_dit::{
    fast_model::FastModel,
    model::{DitBackend, ModelInput},
};

/// Decode the latent tokens, then restore the source RGB outside the halo.
/// Convolution in a VAE can otherwise change pixels across patch boundaries.
pub struct Edit {
    pub latents: Vec<f32>,
    plan: Plan,
    width: usize,
}
impl Edit {
    pub fn restore_background(
        &self,
        original: &mut [[u8; 3]],
        decoded: &[[u8; 3]],
        patch_side: usize,
    ) -> Result<(), String> {
        let pixels = self
            .plan
            .alpha
            .len()
            .checked_mul(patch_side)
            .and_then(|v| v.checked_mul(patch_side));
        if patch_side == 0 || pixels != Some(decoded.len()) || decoded.len() != original.len() {
            return Err("invalid RGB dimensions".into());
        }
        let stride = patch_side * self.width;
        for (i, (dst, src)) in original.iter_mut().zip(decoded).enumerate() {
            let p = (i / stride / patch_side) * self.width + (i % stride) / patch_side;
            if self.plan.alpha[p] > 0. {
                *dst = *src
            }
        }
        Ok(())
    }
}

pub enum Selection<'a> {
    Mask(&'a [bool]),
    Velocity(f32),
}
struct Plan {
    order: Vec<usize>,
    alpha: Vec<f32>,
    live: usize,
}
impl Plan {
    fn new(mask: &[bool], width: usize, halo: usize) -> Result<Self, String> {
        let n = mask.len();
        if n == 0 || width == 0 || !n.is_multiple_of(width) || halo > 16 {
            return Err("invalid patch grid or halo".into());
        }
        let height = n / width;
        let mut alpha = vec![0f32; n];
        for (i, &dirty) in mask.iter().enumerate() {
            if !dirty {
                continue;
            }
            let (x, y) = (i % width, i / width);
            for yy in y.saturating_sub(halo)..=(y + halo).min(height - 1) {
                for xx in x.saturating_sub(halo)..=(x + halo).min(width - 1) {
                    let d = (xx.abs_diff(x) as f32).hypot(yy.abs_diff(y) as f32);
                    if d <= halo as f32 {
                        let a = 0.5 + 0.5 * (std::f32::consts::PI * d / (halo + 1) as f32).cos();
                        let v = &mut alpha[yy * width + xx];
                        *v = v.max(a);
                    }
                }
            }
        }
        let mut order: Vec<_> = (0..n).filter(|&i| alpha[i] > 0.).collect();
        let live = order.len();
        order.extend((0..n).filter(|&i| alpha[i] == 0.));
        if live > 3 * n / 4 {
            order = (0..n).collect()
        }
        Ok(Self { order, alpha, live })
    }
    fn count(&self, i: usize, steps: usize, refresh: bool) -> usize {
        if refresh || i == steps / 2 || self.live > 3 * self.order.len() / 4 {
            self.order.len()
        } else {
            self.live
        }
    }
    fn apply(&self, x: &mut [f32], v: &[f32], dt: f32) {
        let ch = x.len() / self.order.len();
        for (&p, row) in self.order.iter().zip(v.chunks_exact(ch)) {
            if self.alpha[p] == 0. {
                continue;
            }
            for (dst, &value) in x[p * ch..][..ch].iter_mut().zip(row) {
                *dst += dt * self.alpha[p] * value;
            }
        }
    }
}

/// Returns latent tokens in the original order. A full refresh still
/// composites only the selected patches and halo.
pub fn run_turbo(
    model: &mut FastModel<'_>,
    inp: &FlowInputs,
    width: usize,
    selection: Selection<'_>,
    halo: usize,
    budget: usize,
) -> Result<Edit, String> {
    let n = inp.n_img;
    let total = n.checked_add(inp.n_txt).ok_or("image size overflow")?;
    if n == 0
        || n > 65536
        || !model.valid_edit_shape(n, inp.n_txt, inp.img0.len(), inp.txt.len(), inp.pe.len())
        || inp.img0.is_empty()
        || !inp.img0.len().is_multiple_of(n)
        || !inp.pe.len().is_multiple_of(total)
    {
        return Err("invalid ROI input".into());
    }
    let ch = inp.img0.len() / n;
    let stride = inp.pe.len() / total;
    let mut x = inp.img0.clone();
    let mut start = 0;
    let mask = match selection {
        Selection::Mask(m) if m.len() == n => m.to_vec(),
        Selection::Velocity(eps) if eps.is_finite() && eps >= 0. && inp.steps() > 0 => {
            let (sigma, next) = inp.sigma_pair(0);
            let v = model.forward(&ModelInput {
                n_img: n,
                n_txt: inp.n_txt,
                img: x.clone(),
                txt: inp.txt.clone(),
                pe: inp.pe.clone(),
                timestep: sigma,
            });
            if v.len() != x.len() || v.iter().any(|a| !a.is_finite()) {
                return Err("invalid velocity".into());
            }
            let mask: Vec<_> = v
                .chunks_exact(ch)
                .map(|row| row.iter().fold(0f32, |s, &a| s.hypot(a)) > eps)
                .collect();
            let mut initial = Plan::new(&mask, width, halo)?;
            initial.order = (0..n).collect();
            initial.apply(&mut x, &v, next - sigma);
            start = 1;
            mask
        }
        _ => return Err("invalid ROI selection".into()),
    };
    let plan = Plan::new(&mask, width, halo)?;
    if plan.live == 0 || start >= inp.steps() {
        return Ok(Edit {
            latents: x,
            plan,
            width,
        });
    }
    let mut step = |i: usize,
                    refresh: bool,
                    forward: &mut dyn FnMut(&ModelInput) -> Result<Vec<f32>, String>|
     -> Result<(), String> {
        let rows = plan.count(i, inp.steps(), refresh);
        let (sigma, next) = inp.sigma_pair(i);
        let mut input = ModelInput {
            n_img: rows,
            n_txt: inp.n_txt,
            img: Vec::with_capacity(rows * ch),
            txt: inp.txt.clone(),
            pe: inp.pe[..inp.n_txt * stride].to_vec(),
            timestep: sigma,
        };
        for &p in &plan.order[..rows] {
            input.img.extend_from_slice(&x[p * ch..][..ch]);
            input
                .pe
                .extend_from_slice(&inp.pe[(inp.n_txt + p) * stride..][..stride]);
        }
        let v = forward(&input)?;
        if v.len() != rows * ch || v.iter().any(|a| !a.is_finite()) {
            return Err("ROI output shape".into());
        }
        plan.apply(&mut x, &v, next - sigma);
        Ok(())
    };
    let session = if plan.live <= 3 * n / 4 {
        model.roi_session(n, inp.n_txt, budget)
    } else {
        None
    };
    if let Some(mut session) = session {
        for i in start..inp.steps() {
            step(i, i == start, &mut |input| {
                session.forward(input).map_err(String::from)
            })?
        }
    } else {
        for i in start..inp.steps() {
            step(i, true, &mut |input| Ok(model.forward(input)))?
        }
    }
    Ok(Edit {
        latents: x,
        plan,
        width,
    })
}

#[test]
fn masked_refresh_preserves_background_bits() {
    let mut mask = [false; 64];
    mask[27] = true;
    let plan = Plan::new(&mask, 8, 1).unwrap();
    assert_eq!(plan.live, 5);
    let mut x = [-0f32; 64];
    let mut rows = 0;
    for i in 0..8 {
        let count = plan.count(i, 8, i == 0);
        rows += count;
        plan.apply(&mut x, &vec![1.; count], 1.);
    }
    assert_eq!(rows, 2 * 64 + 6 * 5);
    assert_eq!(x[27], 8.);
    assert!((x[26] - 4.).abs() <= 4. * f32::EPSILON);
    for (i, &v) in x.iter().enumerate() {
        if plan.alpha[i] == 0. {
            assert_eq!(v.to_bits(), (-0f32).to_bits())
        }
    }
    assert_eq!(Plan::new(&[true; 64], 8, 0).unwrap().count(1, 8, false), 64);
}

#[test]
fn rgb_composite_has_zero_background_drift() {
    let edit = Edit {
        latents: vec![],
        plan: Plan::new(&[true, false, false, false], 2, 0).unwrap(),
        width: 2,
    };
    let mut source = [[17, 22, 44]; 16];
    let decoded = [[255; 3]; 16];
    edit.restore_background(&mut source, &decoded, 2).unwrap();
    for (i, rgb) in source.iter().enumerate() {
        assert_eq!(
            *rgb,
            if [0, 1, 4, 5].contains(&i) {
                [255; 3]
            } else {
                [17, 22, 44]
            }
        )
    }
    assert!(edit
        .restore_background(&mut source, &decoded, usize::MAX)
        .is_err());
}

/// Dirty output rows for the reference-conditioned Ideogram graph. Infer
/// the highest-energy eighth on the first pass if no alpha mask was supplied.
pub(crate) struct Regions {
    pub active: Vec<bool>,
    pub explicit: bool,
    alpha: Vec<f32>,
    pub width: usize,
}
impl Regions {
    pub fn new(width: usize, mask: Option<Vec<bool>>) -> Result<Self, String> {
        let mut r = Self {
            width,
            active: Vec::new(),
            explicit: mask.is_some(),
            alpha: Vec::new(),
        };
        if let Some(m) = mask {
            r.expand(&m)?;
            // Expand the bounding rectangle by one tile on all sides.
            r.active.fill(false);
            let mut left = width;
            let mut right = 0;
            let mut top = m.len() / width;
            let mut bottom = 0;
            for (i, &dirty) in m.iter().enumerate() {
                if dirty {
                    left = left.min(i % width);
                    right = right.max(i % width);
                    top = top.min(i / width);
                    bottom = bottom.max(i / width);
                }
            }
            if left <= right {
                for row in top.saturating_sub(1)..=(bottom + 1).min(m.len() / width - 1) {
                    r.active[row * width + left.saturating_sub(1)
                        ..row * width + (right + 2).min(width)]
                        .fill(true);
                }
            }
        }
        Ok(r)
    }
    fn expand(&mut self, mask: &[bool]) -> Result<(), String> {
        let alpha = Plan::new(mask, self.width, 1)?.alpha;
        self.active = alpha.iter().map(|&a| a > 0.).collect();
        self.alpha = alpha;
        Ok(())
    }
    pub fn alpha(&self) -> &[f32] {
        &self.alpha
    }
    pub fn select(&mut self, v: &[f32]) -> Result<(), String> {
        if self.active.is_empty() {
            let mut energies: Vec<_> = v
                .as_chunks::<128>()
                .0
                .iter()
                .enumerate()
                .map(|(i, row)| (i, row.iter().map(|x| x * x).sum::<f32>()))
                .collect();
            energies.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut dirty = vec![false; energies.len()];
            for &(i, _) in &energies[..energies.len().div_ceil(8)] {
                dirty[i] = true;
            }
            self.expand(&dirty)?;
        }
        if self.active.len() * 128 != v.len() {
            return Err("ROI shape mismatch".into());
        }
        Ok(())
    }
}
