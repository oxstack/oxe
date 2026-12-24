use hydra::{replay::*, Curve, Forest};
use std::{collections::BTreeSet, io::Read};
fn run(label: &str, f: &Forest, c: &Curve, updates: &[Vec<f64>]) -> hydra::Result<()> {
    let mut union: Vec<BTreeSet<u16>> =
        f.root.iter().map(|r| r.iter().copied().collect()).collect();
    for m in 1..=32.min(f.nodes.len()) {
        let p = f.plan(c, m)?;
        for (u, r) in union.iter_mut().zip(&f.nodes[m - 1].routes) {
            u.extend(r)
        }
        let mean = union.iter().map(BTreeSet::len).sum::<usize>() as f64 / union.len() as f64;
        println!(
            "{label}\t{m}\t{mean:.3}\t{:?}\t{:.6}\t{:.4}\t{:.3}\t{:?}",
            p.active,
            p.commits,
            p.micros,
            p.rate() * 1e6,
            p.thresholds
        );
    }
    let mut p = f.plan(c, 32)?;
    let mut posterior = f.clone();
    for (step, l) in [6, 8].into_iter().enumerate() {
        if l < f.root.len() {
            if let Some(masses) = updates.get(step) {
                if masses.len() != posterior.nodes.len() {
                    return Err("wrong posterior length");
                }
                for (node, mass) in posterior.nodes.iter_mut().zip(masses) {
                    node.mass = *mass
                }
            }
            p = posterior.prune(c, &p, l)?;
            eprintln!("{label} L{l} kept {:?} cost_us {:.3}", p.active, p.micros)
        }
    }
    Ok(())
}
fn read(path: &str) -> std::io::Result<String> {
    let mut s = String::new();
    std::fs::File::open(path)?
        .take((4 << 20) + 1)
        .read_to_string(&mut s)?;
    if s.len() > 4 << 20 {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    Ok(s)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("scenario\tM\tmean_union_with_root\tactive\tcommits\tus\ttok_s\tbreak_even_mass");
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => {
            for (m, (name, ..)) in MODELS.iter().enumerate() {
                for (i, chip) in CHIPS.iter().enumerate() {
                    run(
                        &format!("synthetic {chip} {name}"),
                        &synthetic(m),
                        &scenario(i),
                        &[],
                    )?
                }
            }
        }
        [a, b, rest @ ..] if rest.len() <= 2 => {
            let mut updates = vec![];
            for path in rest {
                updates.push(
                    read(path)?
                        .split_whitespace()
                        .map(str::parse)
                        .collect::<Result<Vec<f64>, _>>()?,
                );
            }
            run("trace", &trace(&read(a)?)?, &curve(&read(b)?)?, &updates)?
        }
        _ => return Err("usage: hydra-sim [TRACE CURVE [L6_MASSES [L8_MASSES]]]".into()),
    }
    Ok(())
}
