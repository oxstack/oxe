//! Reproducible scenarios, not hardware measurements.
use super::{Branch, Curve, Forest, Result};
pub const MODELS: [(&str, u16, usize); 3] =
    [("MiniCPM5", 160, 16), ("Qwen4", 256, 8), ("Nanbeige", 0, 0)];
pub const CHIPS: [&str; 4] = [
    "Apple M4 Pro",
    "Snapdragon X Elite",
    "Snapdragon X Plus",
    "Apple M2",
];
pub fn scenario(chip: usize) -> Curve {
    let (base, slope, step, expert, fork, kv) = [
        (800., 19., 38., 0.32, 11., 3.),
        (1500., 45., 105., 0.75, 26., 6.),
        (1800., 62., 138., 0.92, 32., 8.),
        (1200., 46., 80., 0.56, 21., 5.),
    ][chip];
    Curve {
        width: std::array::from_fn(|i| base + slope * i as f64 + step * (i / 8) as f64),
        expert,
        fork,
        kv,
    }
}
pub fn synthetic(model: usize) -> Forest {
    let (_, experts, top) = MODELS[model];
    let mut seed = 753u32;
    let mut route = |parent: Option<&[Vec<u16>]>| -> Vec<Vec<u16>> {
        (0..32)
            .map(|l| {
                let mut ids = vec![];
                if let Some(prev) = parent {
                    for &id in &prev[l] {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        if seed >> 29 < 5 {
                            ids.push(id)
                        }
                    }
                }
                while ids.len() < top {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let id = (seed >> 16) as u16 % experts;
                    if !ids.contains(&id) {
                        ids.push(id)
                    }
                }
                ids
            })
            .collect()
    };
    let mut f = Forest {
        root: route(None),
        nodes: vec![],
    };
    for i in 0usize..32 {
        let parent = (i / 2).checked_sub(1);
        let (mass, prev) = parent.map_or((1., &f.root), |p| (f.nodes[p].mass, &f.nodes[p].routes));
        f.nodes.push(Branch {
            parent,
            token: i as u32,
            mass: mass * if i % 2 == 0 { 0.78 } else { 0.16 },
            routes: route(Some(prev)),
        });
    }
    f
}
/// TSV rows: parent (- for root), token, unconditional mass, one
/// comma-separated expert list per layer (- for dense). First row is root.
pub fn trace(s: &str) -> Result<Forest> {
    if s.len() > 4 << 20 || s.lines().count() > 1025 {
        return Err("oversized trace");
    }
    let mut rows = s.lines();
    let parse = |line: &str| -> Result<Branch> {
        let mut w = line.split_whitespace();
        let parent = match w.next() {
            Some("-") => None,
            Some(p) => Some(p.parse().map_err(|_| "bad parent")?),
            None => return Err("empty row"),
        };
        let token = w.next().ok_or("token")?.parse().map_err(|_| "token")?;
        let mass = w.next().ok_or("mass")?.parse().map_err(|_| "mass")?;
        if w.clone().count() > 256 {
            return Err("too many layers");
        }
        let routes = w
            .map(|layer| {
                if layer.len() > 1536 {
                    return Err("oversized route");
                }
                if layer == "-" {
                    Ok(vec![])
                } else {
                    layer
                        .split(',')
                        .map(|id| id.parse().map_err(|_| "expert"))
                        .collect()
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Branch {
            parent,
            token,
            mass,
            routes,
        })
    };
    let root = parse(rows.next().ok_or("empty trace")?)?;
    if root.parent.is_some() || root.mass != 1. {
        return Err("bad root");
    }
    let nodes = rows.map(parse).collect::<Result<_>>()?;
    Ok(Forest {
        root: root.routes,
        nodes,
    })
}
pub fn curve(s: &str) -> Result<Curve> {
    let values = s
        .split_whitespace()
        .map(|v| v.parse::<f64>().map_err(|_| "invalid number"))
        .collect::<Result<Vec<_>>>()?;
    if !matches!(values.len(), 36 | 68) {
        return Err("expected expert fork kv then 33 or 65 latencies");
    }
    Ok(Curve {
        expert: values[0],
        fork: values[1],
        kv: values[2],
        width: std::array::from_fn(|i| values[(3 + i).min(values.len() - 1)]),
    })
}
