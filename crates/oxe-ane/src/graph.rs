//! Fixed eight-row H14 graphs. A task index also names its result.
//! All dimensions are bounded before computing byte offsets.
use super::{f16, index, invalid, Chip, Program};
use std::{io, sync::Arc};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    Silu,
    Product,
    Down,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Op {
    Stage,
    Dot {
        input: usize,
        silu: bool,
        offset: usize,
    },
    Mul(usize, usize),
}
pub(crate) struct Node {
    pub op: Op,
    pub channels: usize,
    pub base: usize,
    pub end: usize,
    pub last: usize,
}

pub struct Graph {
    pub(crate) output: Output,
    pub(crate) nodes: Vec<Node>,
    pub(crate) program: Program,
}
impl Graph {
    /// Supply output-major gate, then up and down as required by the requested output.
    pub fn compile(
        chip: Chip,
        d: usize,
        h: usize,
        out: Output,
        matrices: &[&[f16]],
    ) -> io::Result<Self> {
        if chip != Chip::H14
            || !matches!((d, h), (256, 256) | (2048, 1024) | (3072, 512))
            || matrices.len()
                != match out {
                    Output::Silu => 1,
                    Output::Product => 2,
                    Output::Down => 3,
                }
            || matrices.iter().any(|w| w.len() != d * h)
        {
            return Err(invalid());
        }
        let mut nodes = Vec::<Node>::new();
        let mut packed = Vec::new();
        let mut push = |op: Op, channels: usize, bytes: usize| -> io::Result<()> {
            let id = nodes.len();
            let mut consume = |i: usize| -> io::Result<()> {
                nodes.get_mut(i).ok_or_else(invalid)?.last = id;
                Ok(())
            };
            match op {
                Op::Stage => {}
                Op::Dot { input, .. } => consume(input)?,
                Op::Mul(a, b) => {
                    consume(a)?;
                    consume(b)?;
                    if nodes[a].channels != nodes[b].channels {
                        return Err(invalid());
                    }
                }
            }
            // The in-place multiply is the final reader of Up. Other
            // results occupy separate contiguous regions.
            let base = if let (Op::Mul(_, b), Output::Down) = (op, out) {
                nodes[b].base
            } else {
                nodes.last().map_or(0, |n| n.end)
            };
            let end = base + bytes;
            if end > 32 * 65536 {
                return Err(invalid());
            }
            nodes.push(Node {
                op,
                channels,
                base,
                end,
                last: id,
            });
            Ok(())
        };
        push(Op::Stage, d, 16 * d)?;
        for (i, w) in matrices.iter().enumerate() {
            let (k, n, input) = if i == 2 { (h, d, 3) } else { (d, h, 0) };
            let offset = packed.len() * 2;
            pack(&mut packed, k, n, w, i == 0);
            let bytes = if out == Output::Down {
                16 * n
            } else {
                8 * (2 * n + 16)
            };
            push(
                Op::Dot {
                    input,
                    silu: i == 0,
                    offset,
                },
                n,
                bytes,
            )?;
            if i == 1 {
                push(Op::Mul(1, 2), h, 16 * h)?;
            }
        }
        // Aliasing is legal only at the last use of the in-place operand.
        for (id, node) in nodes.iter().enumerate() {
            for (prior, src) in nodes[..id].iter().enumerate() {
                if src.last >= id
                    && src.end > node.base
                    && node.end > src.base
                    && !(matches!(node.op,Op::Mul(_,b) if b==prior)
                        && src.last == id
                        && node.end <= src.end)
                {
                    return Err(invalid());
                }
            }
        }
        let n = nodes.last().unwrap().channels;
        Ok(Self {
            output: out,
            nodes,
            program: Program {
                chip,
                rows: 8,
                width: d,
                k: d,
                n,
                weights: Arc::from(packed),
            },
        })
    }
    pub(crate) fn pages(&self, id: usize) -> u32 {
        self.nodes[..=id]
            .iter()
            .filter(|n| n.last > id)
            .fold(0, |mask, n| {
                let high = (1u64 << n.end.div_ceil(65536)) - 1;
                let low = (1u64 << (n.base / 65536)) - 1;
                mask | (high ^ low) as u32
            })
    }
}

fn pack(dst: &mut Vec<f16>, k: usize, n: usize, w: &[f16], silu: bool) {
    let prefix = if silu { 64 } else { 0 };
    let lane = k * n / 16;
    let start = dst.len();
    dst.resize(start + 16 * (lane + prefix), f16::ZERO);
    if silu {
        for chunk in dst[start..].chunks_exact_mut(lane + prefix) {
            chunk[..prefix].copy_from_slice(&SILU.map(f16::from_bits));
        }
    }
    for (c, col) in w.chunks_exact(k).enumerate() {
        for (r, &v) in col.iter().enumerate() {
            let at = index(n, k, r, c);
            dst[start + at + (1 + at / lane) * prefix] = v;
        }
    }
}

// H14 SiLU coefficient bits, reconstructed from public unary_silu_c512
// FP16 measurements. See the Track 2 lab note for provenance and digest.
const SILU: [u16; 64] = [
    0xc91a, 0x7c00, 0x0, 0x7c00, 0x98cd, 0x9c5e, 0x9e65, 0xa0ef, 0xa37b, 0xa5a9, 0xa83b, 0xaa45,
    0xac8e, 0xae85, 0xb088, 0xb210, 0xb3a9, 0xb470, 0xb460, 0xb284, 0x96fb, 0x34be, 0x39d0, 0x3ce4,
    0x3f0b, 0x409f, 0x41b7, 0x42cc, 0x43dc, 0x4473, 0x44f8, 0x457a, 0x45fc, 0x467e, 0x46fe, 0x477f,
    0x47ff, 0x945d, 0xa191, 0x3c00, 0x9c00, 0x1, 0x1, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
];

#[cfg(all(test, target_os = "linux"))]
#[test]
#[ignore = "requires live H14"]
fn live_chain() -> io::Result<()> {
    use crate::{drm::*, emu::Emu};
    let dev = Device::open(Chip::H14)?;
    for (d, h) in [(256, 256), (2048, 1024), (3072, 512)] {
        let x: Vec<_> = (0..8 * d)
            .map(|i| f16::from_f32(((i * 13 % 251) as f32 - 125.) / 32.))
            .collect();
        let mut w = vec![f16::ZERO; d * h];
        for i in 0..h {
            w[i * d + i] = f16::ONE;
        }
        let mut down = vec![f16::ZERO; d * h];
        for i in 0..d {
            down[i * h + i % h] = f16::ONE;
        }
        for (out, len) in [(Output::Silu, 1), (Output::Product, 2), (Output::Down, 3)] {
            eprintln!("{d} {h} {out:?}");
            let g = Graph::compile(Chip::H14, d, h, out, &[&w[..], &w, &down][..len])?;
            let mut r = ResidentGraph::load(&dev, &g)?;
            let mut y = vec![f16::ZERO; 8 * g.program.n];
            let mut cpu = y.clone();
            r.run(&x, &mut y)?;
            Emu.graph(&g, &x, &mut cpu)?;
            let mut max = 0f32;
            let mut err = 0.;
            let mut norm = 0.;
            for (a, b) in y.iter().zip(&cpu) {
                let e = a.to_f32() - b.to_f32();
                max = max.max(e.abs());
                err += e * e;
                norm += b.to_f32().powi(2);
            }
            eprintln!("max {max} rel {}", (err / norm).sqrt());
            assert!((err / norm).sqrt() < 0.01);
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn bounded_plan_and_reference() -> io::Result<()> {
    use crate::emu::Emu;
    let mut w = vec![f16::ZERO; 256 * 256];
    for i in 0..256 {
        w[i * 257] = f16::ONE;
    }
    assert!(Graph::compile(Chip::H13, 256, 256, Output::Silu, &[&w]).is_err());
    assert!(Graph::compile(Chip::H14, usize::MAX, 256, Output::Silu, &[&w]).is_err());
    assert!(Graph::compile(Chip::H14, 256, 256, Output::Down, &[&w]).is_err());
    assert!(Graph::compile(Chip::H14, 256, 256, Output::Silu, &[&w[1..]]).is_err());
    let mut up = w.clone();
    for i in 0..256 {
        up[i * 257] = f16::from_f32(-2.);
    }
    let g = Graph::compile(Chip::H14, 256, 256, Output::Down, &[&w, &up, &w])?;
    assert_eq!(
        g.nodes.iter().map(|n| n.last).collect::<Vec<_>>(),
        [2, 3, 3, 4, 4]
    );
    assert_eq!(g.nodes[2].base, g.nodes[3].base);
    assert_eq!(g.pages(4), 0);
    let x = vec![f16::ONE; 2048];
    let mut y = vec![f16::ZERO; 2048];
    assert!(Emu.graph(&g, &x[1..], &mut y).is_err());
    Emu.graph(&g, &x, &mut y)?;
    assert!(y
        .iter()
        .all(|&v| v == f16::from_f32(-2. / (1. + (-1f32).exp()))));
    Ok(())
}
