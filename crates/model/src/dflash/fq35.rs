//! Draft attention output only. Target projections and target KV never
//! consume these weights. Pack once from the original GGUF on model open.
use super::{qtype, read_selector_row_f32, GgmlType, Gguf, TensorInfo};
use fitq::{
    activation::Activation128,
    code::CodeId,
    cpu::Projection,
    descriptor::{MatrixPlan, TileOrder},
    metal::Head,
};

self_cell::self_cell!(
    struct Binding {
        owner: memmap2::Mmap,
        #[covariant]
        dependent: Head,
    }
);

pub(super) struct Draft {
    binding: Binding,
    scales: Vec<f32>,
    signs: Vec<u8>,
    plan: MatrixPlan,
    acts: Vec<Activation128>,
}

fn rotate(block: &mut [f32; 128]) {
    for bit in 0..7 {
        let step = 1 << bit;
        for pair in block.chunks_exact_mut(2 * step) {
            let (lo, hi) = pair.split_at_mut(step);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
    }
    for x in block {
        *x *= 0.088388346;
    }
}

impl Draft {
    pub(super) fn bytes(&self) -> usize {
        self.binding.borrow_owner().len()
            + 4 * self.scales.len()
            + self.signs.len()
            + 136 * self.acts.len()
    }

    pub(super) fn bind(g: &Gguf, ti: &TensorInfo) -> std::io::Result<Self> {
        let invalid = || std::io::Error::other("unsupported Fq3p5 draft projection");
        let &[k, n] = ti.shape.as_slice() else {
            return Err(invalid());
        };
        let (k, n) = (k as usize, n as usize);
        if !(128..=4096).contains(&k) || !(128..=2048).contains(&n) || (k | n) % 128 != 0 {
            return Err(invalid());
        }
        let stride = match ti.ty {
            GgmlType(30) | GgmlType::F16 => 2 * k,
            GgmlType::F32 => 4 * k,
            ty => qtype(ty)
                .filter(|q| k % q.qk() == 0)
                .ok_or_else(invalid)?
                .row_bytes(k),
        };
        let raw = g.tensor_data(ti);
        if raw.len() != stride * n {
            return Err(invalid());
        }
        let code = CodeId::Fq3p5;
        let plan = MatrixPlan {
            code,
            order: TileOrder::InputMajor,
            k,
            n,
            unit: code.spec().unit,
        };
        let size = plan.bytes()?;
        // SAFETY: sysconf reads a process constant and takes no pointers.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
        let rounded = size.checked_next_multiple_of(page).ok_or_else(invalid)?;
        let mut pages = memmap2::MmapMut::map_anon(rounded)?;
        let mut scales = vec![0f32; n];
        // Transform columns of W. The inverse output FWHT restores the
        // original coordinates. No input rotation is required.
        let mut w = vec![0f32; k * n];
        for (i, row) in w.chunks_exact_mut(k).enumerate() {
            read_selector_row_f32(raw, ti.ty, stride, k, i as u32, row);
        }
        for panel in w.chunks_exact_mut(k * 128) {
            for j in 0..k {
                let mut block = std::array::from_fn(|i| panel[i * k + j]);
                rotate(&mut block);
                for (i, x) in block.into_iter().enumerate() {
                    panel[i * k + j] = x;
                }
            }
        }
        for (row, scale) in w.chunks_exact(k).zip(&mut scales) {
            *scale = (row.iter().map(|x| x * x).sum::<f32>() / k as f32)
                .sqrt()
                .max(1e-12);
        }
        for (idx, tile) in pages[..size]
            .as_chunks_mut::<112>()
            .0
            .iter_mut()
            .enumerate()
        {
            let col = 16 * (idx / (n / 16));
            let row = 16 * (idx % (n / 16));
            let values = std::array::from_fn(|j| {
                let r = row + j / 16;
                w[r * k + col + j % 16] / (scales[r] * plan.unit)
            });
            tile.copy_from_slice(&fitq::pack::fq35(&values, &[1.; 256], 1)?.0);
        }
        let signs = vec![0; n / 8];
        let binding = Binding::try_new(pages.make_read_only()?, |mapping| {
            Head::new(
                mapping,
                &Projection {
                    plan,
                    weights: &mapping[..size],
                    scales: &scales,
                    out_signs: Some(&signs),
                },
            )
        })?;
        eprintln!("Fq3p5 draft attention output bound K={k} N={n}");
        Ok(Self {
            binding,
            scales,
            signs,
            plan,
            acts: vec![
                Activation128 {
                    q: [0; 128],
                    scale: 0.,
                    sum: 0
                };
                k / 8
            ],
        })
    }

    pub(super) fn fallback(reason: &str) -> std::io::Result<()> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        eprintln!("Fq3p5 draft CPU fallback #{count} ({reason})");
        if std::env::var("OXE_FORBID_FALLBACK").is_ok_and(|v| v.trim() == "1") {
            return Err(std::io::Error::other("Fq3p5 draft fallback forbidden"));
        }
        Ok(())
    }

    pub(super) fn project(&mut self, x: &[f32], y: &mut [f32]) -> std::io::Result<()> {
        for (input, out) in x
            .chunks(16 * self.plan.k)
            .zip(y.chunks_mut(16 * self.plan.n))
        {
            let acts = &mut self.acts[..input.len() / 128];
            Activation128::prepare_rows(input, self.plan.k, None, acts)?;
            let result = self
                .binding
                .with_dependent_mut(|_, head| head.submit(acts, false));
            match result {
                Ok(bits)
                    if bits.len() == out.len()
                        && bits.iter().all(|&b| f32::from_bits(b).is_finite()) =>
                {
                    for (v, b) in out.iter_mut().zip(bits) {
                        *v = f32::from_bits(b);
                    }
                }
                _ => {
                    Self::fallback("Metal dispatch failed or invalid output")?;
                    let matrix = Projection {
                        plan: self.plan,
                        weights: &self.binding.borrow_owner()[..self.plan.bytes()?],
                        scales: &self.scales,
                        out_signs: Some(&self.signs),
                    };
                    matrix.project(acts, out, fitq::cpu::Backend::Auto)?;
                }
            }
        }
        Ok(())
    }
}
