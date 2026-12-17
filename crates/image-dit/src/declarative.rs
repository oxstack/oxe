//! Batch-one CPU reference runner. Inputs and outputs are unpacked 16-channel CHW.
//! The caller supplies model time (1 - sigma for Z-Image, sigma for FLUX).
use crate::{
    reference::{self, rms_with_eps, silu},
    types::Dims,
};
use image_spec::{ArchitectureSpec, ExecutionStatus, Topology, Variant};
mod weights;
type Result<T> = std::result::Result<T, String>;
type Rows = Vec<f32>;
type Position = [usize; 3];

pub struct Runner {
    spec: ArchitectureSpec,
    dims: Dims,
    plan: Plan,
    w: weights::Weights,
}
/// Logical paths are compiled once in descriptor order, independent of the
/// physical file ordering and of fused versus split storage.
struct Plan {
    image: String,
    text: String,
    output: String,
    noise: Vec<String>,
    context: Vec<String>,
    joint: Vec<String>,
    double: Vec<[String; 2]>,
}
impl Plan {
    fn compile(spec: &ArchitectureSpec) -> Result<Self> {
        use image_spec::Role;
        let projection = |role: Role, width: u64| {
            spec.tensors
                .iter()
                .find(|t| t.role == role && t.primary.shape.get(1) == Some(&width))
                .and_then(|t| t.primary.name.strip_suffix(".weight"))
                .map(str::to_owned)
                .ok_or_else(|| format!("missing {role:?} projection"))
        };
        let mut plan = Self {
            image: projection(Role::ImageInput, spec.vae.packed_width)?,
            text: projection(Role::TextInput, spec.text.context_width)?,
            output: projection(Role::Output, spec.hidden)?,
            noise: vec![],
            context: vec![],
            joint: vec![],
            double: vec![],
        };
        for t in &spec.tensors {
            let name = &t.primary.name;
            match t.role {
                Role::Qkv if spec.topology == Topology::RefinerJointStream => {
                    let prefix = name
                        .strip_suffix(".attention.qkv.weight")
                        .ok_or("unknown joint projection")?;
                    let stack = match prefix.split('.').next() {
                        Some("noise_refiner") => &mut plan.noise,
                        Some("context_refiner") => &mut plan.context,
                        Some("layers") => &mut plan.joint,
                        _ => return Err(format!("unknown stack {prefix}")),
                    };
                    stack.push(prefix.to_owned());
                }
                Role::Qkv => {
                    if let Some(p) = name.strip_suffix(".img_attn.qkv.weight") {
                        plan.double.push([format!("{p}.txt"), format!("{p}.img")]);
                    }
                }
                Role::MlpInput => {
                    if let Some(p) = name.strip_suffix(".linear1.weight") {
                        plan.joint.push(p.to_owned())
                    }
                }
                _ => {}
            }
        }
        let counts = match spec.topology {
            Topology::RefinerJointStream => (2, 2, 0, spec.blocks),
            Topology::DoubleSingleStream => (0, 0, spec.blocks, spec.single_blocks),
            _ => return Err("unsupported topology".into()),
        };
        if (
            plan.noise.len(),
            plan.context.len(),
            plan.double.len() as u32,
            plan.joint.len() as u32,
        ) != counts
        {
            return Err("incomplete block schedule".into());
        }
        Ok(plan)
    }
}

pub struct Step<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    pub time: f32,
    /// Unpadded Qwen3 or T5 rows.
    pub context: &'a [f32],
    pub pooled: Option<&'a [f32]>,
    pub guidance: Option<f32>,
}
fn finite(x: &[f32]) -> bool {
    x.iter().all(|v| v.is_finite())
}
fn activate(mut x: Rows, f: fn(f32) -> f32) -> Rows {
    for v in &mut x {
        *v = f(*v)
    }
    x
}
fn gelu(x: f32) -> f32 {
    0.5 * x * (1. + (0.7978846 * x * (1. + 0.044715 * x * x)).tanh())
}
fn sinusoid(t: f32) -> Rows {
    let mut v = vec![0.; 256];
    for i in 0..128 {
        let a = t * 1000. * (-10000f32.ln() * i as f32 / 128.).exp();
        (v[i + 128], v[i]) = a.sin_cos();
    }
    v
}
fn modulate(x: &[f32], m: &[f32], h: usize) -> Rows {
    let mut y = vec![0.; x.len()];
    for (r, o) in x.chunks(h).zip(y.chunks_mut(h)) {
        reference::layer_norm_modulate(r, &m[..h], &m[h..2 * h], o)
    }
    y
}
fn residual(x: &mut [f32], y: &[f32], gate: &[f32]) {
    for ((v, a), g) in x.iter_mut().zip(y).zip(gate.iter().cycle()) {
        *v += a * g
    }
}
fn patch_indices(h: usize, w: usize, z: bool) -> impl Iterator<Item = usize> {
    (0..h * w * 16).map(move |i| {
        let (p, j) = (i / 64, i % 64);
        let (c, d) = if z { (j % 16, j / 16) } else { (j / 4, j % 4) };
        (c * h + 2 * (p / (w / 2)) + d / 2) * w + 2 * (p % (w / 2)) + d % 2
    })
}
impl Runner {
    pub fn spec(&self) -> &ArchitectureSpec {
        &self.spec
    }
    /// Scope is the loaded transformer with external conditioning, never pipeline registration.
    pub fn dit_status(&self) -> ExecutionStatus {
        match self.spec.variant {
            Variant::ZImageTurbo | Variant::Schnell => ExecutionStatus::ExecutionReady,
            _ => ExecutionStatus::RecognizedPending,
        }
    }
    pub fn velocity(&self, s: Step<'_>) -> Result<Rows> {
        let (h, w) = (s.height, s.width);
        let c = self.spec.text.context_width as usize;
        let z = self.spec.topology == Topology::RefinerJointStream;
        if h == 0
            || w == 0
            || h > 1024
            || w > 1024
            || !h.is_multiple_of(2)
            || !w.is_multiple_of(2)
            || h * w / 4 > 4096
            || s.latent.len() != h * w * 16
            || s.context.is_empty()
            || !s.context.len().is_multiple_of(c)
            || s.context.len() / c > 1024
            || !finite(s.latent)
            || !finite(s.context)
            || !(0.0..=1.).contains(&s.time)
        {
            return Err(
                "invalid latent, time or context (max 4096 patches, 1024 text rows)".into(),
            );
        }
        if s.pooled.map(|p| p.len() as u64) != self.spec.text.pooled_width
            || s.pooled.is_some_and(|p| !finite(p))
            || s.guidance.is_some() != (self.spec.variant == Variant::Dev)
            || s.guidance.is_some_and(|g| !g.is_finite())
        {
            return Err("expected pooled CLIP for FLUX.1 and guidance only for Dev".into());
        }
        let patches: Rows = patch_indices(h, w, z).map(|i| s.latent[i]).collect();
        let pos: Vec<_> = (0..patches.len() / 64)
            .map(|i| [0, i / (w / 2), i % (w / 2)])
            .collect();
        let out = if z {
            self.z_image(&s, &patches, pos)?
        } else {
            self.flux(&s, &patches, pos)?
        };
        if out.len() != patches.len() || !finite(&out) {
            return Err("invalid velocity".into());
        }
        let mut v = vec![0.; out.len()];
        for (i, a) in patch_indices(h, w, z).zip(out) {
            v[i] = a
        }
        Ok(v)
    }
    fn embed(&self, path: &str, x: &[f32]) -> Result<Rows> {
        let a = self.w.linear(&format!("{path}.in_layer"), x)?;
        self.w
            .linear(&format!("{path}.out_layer"), &activate(a, silu))
    }

    // Normalize each stream with its own scales before joint SDPA.
    fn qkv(&self, path: &str, mut y: Rows, z: bool) -> Result<Rows> {
        let h = self.dims.hidden;
        for (i, (short, long)) in [("q", "query"), ("k", "key")].into_iter().enumerate() {
            let key = if z {
                format!("{path}.norm_{short}.weight")
            } else {
                format!("{path}.norm.{long}_norm.scale")
            };
            let scale = self.w.get(&key)?;
            for r in y.chunks_mut(3 * h) {
                for head in r[i * h..(i + 1) * h].chunks_mut(self.dims.head_dim) {
                    rms_with_eps(head, &scale, if z { 1e-5 } else { 1e-6 })
                }
            }
        }
        Ok(y)
    }
    fn attention(&self, y: &[f32], pos: &[Position]) -> Rows {
        let (h, d) = (self.dims.hidden, self.dims.head_dim);
        let z = self.spec.topology == Topology::RefinerJointStream;
        let first = if z { d / 4 } else { d / 8 };
        let side = (d - first) / 2;
        let theta = if z { 256f32 } else { 10000. };
        let mut parts: [Rows; 3] = std::array::from_fn(|_| Vec::with_capacity(pos.len() * h));
        let mut pe = Vec::with_capacity(2 * d);
        for (r, p) in y.chunks(3 * h).zip(pos) {
            pe.clear();
            for (&id, n) in p.iter().zip([first, side, side]) {
                for j in (0..n).step_by(2) {
                    let (s, c) = (id as f32 * theta.powf(-(j as f32) / n as f32)).sin_cos();
                    pe.extend([c, -s, s, c]);
                }
            }
            for (i, (dst, src)) in parts.iter_mut().zip(r.chunks(h)).enumerate() {
                let start = dst.len();
                dst.extend_from_slice(src);
                if i < 2 {
                    for head in dst[start..].chunks_mut(d) {
                        reference::rope(head, &pe)
                    }
                }
            }
        }
        let [q, k, v] = parts;
        reference::attn_stage(self.dims, &q, &k, &v, pos.len(), 0, pos.len())
    }

    fn rms(&self, key: &str, mut x: Rows) -> Result<Rows> {
        let w = self.w.get(&format!("{key}.weight"))?;
        for r in x.chunks_mut(w.len()) {
            rms_with_eps(r, &w, 1e-5)
        }
        Ok(x)
    }
    fn z_block(
        &self,
        p: &str,
        x: &mut [f32],
        pos: &[Position],
        time: Option<&[f32]>,
    ) -> Result<()> {
        let (h, m) = (self.dims.hidden, self.dims.mlp);
        let params = if let Some(t) = time {
            self.w.linear(&format!("{p}.adaLN_modulation.0"), t)?
        } else {
            vec![0.; 4 * h]
        };
        for (kind, modulation) in ["attention", "ffn"].into_iter().zip(params.chunks(2 * h)) {
            let mut a = self.rms(&format!("{p}.{kind}_norm1"), x.to_vec())?;
            for (v, s) in a.iter_mut().zip(modulation[..h].iter().cycle()) {
                *v *= 1. + s
            }
            let y = if kind == "attention" {
                let path = format!("{p}.attention");
                let y = self.qkv(&path, self.w.linear(&format!("{path}.qkv"), &a)?, true)?;
                self.w
                    .linear(&format!("{path}.o"), &self.attention(&y, pos))?
            } else {
                let up = self.w.linear(&format!("{p}.feed_forward.gate_up"), &a)?;
                let mut gated = Vec::with_capacity(up.len() / 2);
                for r in up.chunks(2 * m) {
                    gated.extend((0..m).map(|i| silu(r[i]) * r[m + i]))
                }
                self.w.linear(&format!("{p}.feed_forward.w2"), &gated)?
            };
            let y = self.rms(&format!("{p}.{kind}_norm2"), y)?;
            let gate = if time.is_some() {
                activate(modulation[h..].to_vec(), f32::tanh)
            } else {
                vec![1.; h]
            };
            residual(x, &y, &gate);
        }
        Ok(())
    }
    fn z_image(&self, s: &Step, patches: &[f32], mut pos: Vec<Position>) -> Result<Rows> {
        let h = self.dims.hidden;
        let a = self.w.linear("t_embedder.mlp.0", &sinusoid(s.time))?;
        let time = self.w.linear("t_embedder.mlp.2", &activate(a, silu))?;
        let mut x = self.w.linear(&self.plan.image, patches)?;
        let mut txt = self.w.linear(
            &self.plan.text,
            &self.rms("cap_embedder.0", s.context.to_vec())?,
        )?;
        let real = x.len();
        for (a, key) in [(&mut x, "x_pad_token"), (&mut txt, "cap_pad_token")] {
            let pad = self.w.get(key)?;
            while !a.len().is_multiple_of(32 * h) {
                a.extend_from_slice(&pad)
            }
        }
        let tp: Vec<_> = (1..=txt.len() / h).map(|i| [i, 0, 0]).collect();
        for p in &mut pos {
            p[0] = tp.len() + 1
        }
        pos.resize(x.len() / h, [0; 3]);
        for (noise, context) in self.plan.noise.iter().zip(&self.plan.context) {
            self.z_block(noise, &mut x, &pos, Some(&time))?;
            self.z_block(context, &mut txt, &tp, None)?;
        }
        x.extend(txt);
        pos.extend(tp);
        for p in &self.plan.joint {
            self.z_block(p, &mut x, &pos, Some(&time))?
        }
        let mut params = vec![0.; h];
        params.extend(self.w.linear(
            "all_final_layer.2-1.adaLN_modulation.1",
            &activate(time, silu),
        )?);
        self.w
            .linear(&self.plan.output, &modulate(&x[..real], &params, h))
    }
    fn flux(&self, s: &Step, patches: &[f32], image_pos: Vec<Position>) -> Result<Rows> {
        let (h, m) = (self.dims.hidden, self.dims.mlp);
        let mut t = self.embed("time_in", &sinusoid(s.time))?;
        if let Some(g) = s.guidance {
            residual(&mut t, &self.embed("guidance_in", &sinusoid(g))?, &[1.])
        }
        residual(&mut t, &self.embed("vector_in", s.pooled.unwrap())?, &[1.]);
        let t = activate(t, silu);
        let mut txt = self.w.linear(&self.plan.text, s.context)?;
        let mut img = self.w.linear(&self.plan.image, patches)?;
        let offset = txt.len();
        let mut pos = vec![[0; 3]; offset / h];
        pos.extend(image_pos);
        for paths in &self.plan.double {
            let mut joint = Vec::new();
            let mut streams = Vec::new();
            for (p, x) in paths.iter().zip([&mut txt, &mut img]) {
                let params = self.w.linear(&format!("{p}_mod.lin"), &t)?;
                let y = self
                    .w
                    .linear(&format!("{p}_attn.qkv"), &modulate(x, &params, h))?;
                joint.extend(self.qkv(&format!("{p}_attn"), y, false)?);
                streams.push((p, x, params));
            }
            let attn = self.attention(&joint, &pos);
            for ((p, x, b), a) in streams.into_iter().zip([&attn[..offset], &attn[offset..]]) {
                residual(
                    x,
                    &self.w.linear(&format!("{p}_attn.proj"), a)?,
                    &b[2 * h..3 * h],
                );
                let up = self
                    .w
                    .linear(&format!("{p}_mlp.0"), &modulate(x, &b[3 * h..], h))?;
                let down = self.w.linear(&format!("{p}_mlp.2"), &activate(up, gelu))?;
                residual(x, &down, &b[5 * h..]);
            }
        }
        let mut x = txt;
        x.extend(img);
        for p in &self.plan.joint {
            let b = self.w.linear(&format!("{p}.modulation.lin"), &t)?;
            let y = self
                .w
                .linear(&format!("{p}.linear1"), &modulate(&x, &b, h))?;
            let mut qkv = Vec::with_capacity(3 * x.len());
            for r in y.chunks(3 * h + m) {
                qkv.extend_from_slice(&r[..3 * h])
            }
            let a = self.attention(&self.qkv(p, qkv, false)?, &pos);
            let mut cat = Vec::with_capacity(pos.len() * (h + m));
            for (row, r) in a.chunks(h).zip(y.chunks(3 * h + m)) {
                cat.extend_from_slice(row);
                cat.extend(r[3 * h..].iter().copied().map(gelu));
            }
            residual(
                &mut x,
                &self.w.linear(&format!("{p}.linear2"), &cat)?,
                &b[2 * h..],
            );
        }
        let b = self.w.linear("final_layer.adaLN_modulation.1", &t)?;
        self.w
            .linear(&self.plan.output, &modulate(&x[offset..], &b, h))
    }
}
