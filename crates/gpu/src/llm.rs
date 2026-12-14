//! Resident GGUF feed-forward layers. One fence covers gate/up/SwiGLU and down.
//! No CPU access to intermediate activations. This is approximate arithmetic.
use super::{image::open_compute, Queue};

const COOP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/llm_coop.spv"));
const SCALAR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/llm.spv"));
const MAX: usize = 256;
const HEADER: usize = 15 + MAX;
pub const LIMIT: usize = 512 << 20;

pub struct Layer<'a> {
    pub embedding: usize,
    pub hidden: usize,
    pub experts: usize,
    /// GGML type numbers. Gate and up share a format.
    pub formats: [u32; 2],
    pub weights: [&'a [u8]; 3],
}

struct Layout {
    de: usize,
    ff: usize,
    experts: usize,
    capacity: usize,
    expert_bytes: usize,
    descriptor: [u32; 7],
}

fn bytes(fmt: u32, elements: usize) -> Option<usize> {
    let block = match fmt {
        8 => 272,
        12 => 144,
        14 => 210,
        _ => return None,
    };
    (elements / 256).checked_mul(block)
}

impl Layer<'_> {
    fn layout(&self, offset: usize) -> Option<(Layout, usize)> {
        let (de, ff) = (self.embedding, self.hidden);
        // The dispatch width identifies the stage. Keep all GLSL signed
        // indices, byte offsets and indirect group counts representable.
        if de == ff
            || [de, ff]
                .iter()
                .any(|&v| !(256..=16384).contains(&v) || v % 256 != 0)
            || self.experts == 0
        {
            return None;
        }
        let elements = (de * ff).checked_mul(self.experts)?;
        if elements > i32::MAX as usize {
            return None;
        }
        let [g, d] = self.formats;
        let a = bytes(g, elements)?;
        let b = bytes(d, elements)?;
        let end = offset.checked_add(a)?.checked_add(a)?.checked_add(b)?;
        if end > LIMIT || self.weights.map(<[u8]>::len) != [a, a, b] {
            return None;
        }
        Some((
            Layout {
                de,
                ff,
                experts: self.experts,
                expert_bytes: (end - offset) / self.experts,
                // Up to 256 eight-row panels for small routed FFNs.
                capacity: if self.experts > 1 && de + ff <= 4096 {
                    8 * MAX
                } else if self.experts == 1 && de + ff <= 16384 {
                    2 * MAX
                } else {
                    MAX
                },
                descriptor: [
                    de as u32,
                    ff as u32,
                    offset as u32,
                    (offset + a) as u32,
                    (offset + 2 * a) as u32,
                    g,
                    d,
                ],
            },
            end,
        ))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    pub cooperative: bool,
    pub weight_bytes: usize,
    pub submissions: usize,
    /// Logical packed bytes per dispatched panel, not a DRAM counter.
    pub panel_bytes: u64,
    pub queue_time: std::time::Duration,
}

pub struct Resident {
    queue: Queue,
    layers: Vec<Layout>,
    stats: Stats,
}

impl Resident {
    /// Admit a whole-layer prefix within the caller's weight budget.
    pub fn open(input: &[Layer<'_>], budget: usize) -> Option<Self> {
        let mut layers = Vec::new();
        let (mut total, mut de, mut stride) = (0, 0, 0);
        for layer in input {
            let Some((layout, end)) = layer.layout(total) else {
                break;
            };
            if end > budget {
                break;
            }
            total = end;
            de = de.max(layout.de * layout.capacity);
            stride = stride.max((layout.de + layout.ff) * layout.capacity);
            layers.push(layout);
        }
        if total == 0 {
            return None;
        }
        let sizes = [4 * (HEADER + de), total, 4 * stride];
        let (mut queue, cooperative) = if let Some(q) = open_compute(COOP, sizes, None, true, true)
        {
            (q, true)
        } else {
            (open_compute(SCALAR, sizes, None, false, false)?, false)
        };
        // SAFETY: the validated concatenation exactly fills the fresh mapping.
        let weights = unsafe { queue.mapped::<u8>(1) };
        let mut pos = 0;
        for layer in &input[..layers.len()] {
            for w in layer.weights {
                weights[pos..pos + w.len()].copy_from_slice(w);
                pos += w.len();
            }
        }
        Some(Self {
            queue,
            layers,
            stats: Stats {
                cooperative,
                weight_bytes: total,
                ..Stats::default()
            },
        })
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }
    pub fn panel_capacity(&self, layer: usize) -> usize {
        self.layers.get(layer).map_or(0, |l| l.capacity / 8)
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Consecutive rows for the same expert share an 8-row panel. Callers
    /// retain the original route slots for the ordered CPU combine.
    pub fn run(&mut self, layer: usize, ids: &[usize], x: &[f32], out: &mut [f32]) -> bool {
        let Some(l) = self.layers.get(layer) else {
            return false;
        };
        if self.queue.failed
            || ids.is_empty()
            || ids.len() > l.capacity
            || ids.iter().any(|&e| e >= l.experts)
            || x.len() != ids.len() * l.de
            || out.len() != x.len()
        {
            return false;
        }
        let width = if self.stats.cooperative
            && ids.len().is_multiple_of(8)
            && ids
                .as_chunks::<8>()
                .0
                .iter()
                .all(|v| v.iter().all(|&e| e == v[0]))
        {
            if ids.len().is_multiple_of(32)
                && ids
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .all(|v| v.iter().all(|&e| e == v[0]))
            {
                32
            } else {
                8
            }
        } else {
            1
        };
        let panels = ids.len() / width;
        if panels > MAX {
            return false;
        }
        let hidden = l.ff * ids.len();
        // SAFETY: mapping is exclusive, coherent and idle. Header and rows
        // fit the allocation by construction, including the two indirects.
        unsafe {
            let h = self.queue.mapped::<u32>(0);
            h[..6].copy_from_slice(
                &[
                    l.ff / width.min(8),
                    panels,
                    1,
                    l.de / width.min(8),
                    panels,
                    1,
                ]
                .map(|v| v as u32),
            );
            h[6..13].copy_from_slice(&l.descriptor);
            h[13] = width as u32;
            h[14] = hidden as u32;
            for (i, chunk) in ids.chunks_exact(width).enumerate() {
                h[15 + i] = chunk[0] as u32;
            }
            self.queue.mapped::<f32>(0)[HEADER..HEADER + x.len()].copy_from_slice(x);
        }
        let now = std::time::Instant::now();
        if self.queue.dispatch().is_err() {
            return false;
        }
        self.stats.queue_time += now.elapsed();
        self.stats.panel_bytes += l.expert_bytes as u64 * panels as u64;
        self.stats.submissions += 1;
        self.queue.read(hidden, out);
        out.iter().all(|v| v.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_before_allocating() {
        let gate = vec![0; 512 * 144];
        let down = vec![0; 512 * 210];
        let mut layer = Layer {
            embedding: 256,
            hidden: 512,
            experts: 1,
            formats: [12, 14],
            weights: [&gate, &gate, &down],
        };
        let (_, size) = layer.layout(0).unwrap();
        assert_eq!(size, 512 * (144 * 2 + 210));
        assert!(layer.layout(LIMIT - size + 1).is_none());
        assert!(layer.layout(usize::MAX).is_none());
        layer.experts = usize::MAX;
        assert!(layer.layout(0).is_none());
        layer.experts = 1;
        layer.weights[2] = &down[1..];
        assert!(layer.layout(0).is_none());
    }

    #[test]
    #[ignore = "requires Vulkan hardware"]
    fn packed_bandwidth() {
        for fmt in [12, 14, 8] {
            let mut w = vec![0; bytes(fmt, 2048 * 8192).unwrap()];
            for (i, v) in w.iter_mut().enumerate() {
                *v = ((i * 37 + i / 11) % 32) as u8;
            }
            let layer = Layer {
                embedding: 2048,
                hidden: 8192,
                experts: 1,
                formats: [fmt, fmt],
                weights: [&w; 3],
            };
            let mut gpu = Resident::open(&[layer], LIMIT).unwrap();
            for n in [1, 8, 32] {
                let x = vec![0.01; 2048 * n];
                let mut y = vec![0.; x.len()];
                let ids = vec![0; n];
                assert!(gpu.run(0, &ids, &x, &mut y));
                let before = gpu.stats();
                for _ in 0..12 {
                    assert!(gpu.run(0, &ids, &x, &mut y));
                }
                let after = gpu.stats();
                let gb_s = (after.panel_bytes - before.panel_bytes) as f64
                    / (after.queue_time - before.queue_time).as_secs_f64()
                    / 1e9;
                eprintln!("fmt={fmt} rows={n} logical GB/s={gb_s:.2}");
            }
        }
    }
}
