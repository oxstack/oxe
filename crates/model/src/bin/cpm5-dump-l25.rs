//! Strict teacher forcing over one stream of little-endian u32 target IDs.
use model::engine::{Engine, EngineConfig};
use std::fs::File;
use std::io::{BufWriter, Read, Write};

const H: usize = 2048;
const V: usize = 12800;
const MAX: usize = 32768;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn shortlist(tokens: &[u32], vocab: usize) -> Result<Vec<u32>> {
    if !(V..=1_048_576).contains(&vocab) || tokens.iter().any(|&x| x as usize >= vocab) {
        return Err("invalid target vocabulary or token".into());
    }
    let mut ids = tokens.to_vec();
    ids.sort_unstable();
    ids.dedup();
    if ids.len() > V {
        return Err("too many distinct tokens for OXVD02".into());
    }
    let mut next = 0;
    let mut extra = Vec::with_capacity(V - ids.len());
    while ids.len() + extra.len() < V {
        if ids.binary_search(&next).is_err() {
            extra.push(next);
        }
        next += 1;
    }
    ids.extend(extra);
    ids.sort_unstable();
    Ok(ids)
}

fn words(out: &mut impl Write, values: impl IntoIterator<Item = u32>) -> std::io::Result<()> {
    for x in values {
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn record(
    out: &mut impl Write,
    hidden: &[f32],
    pair: [u32; 2],
    logits: &[f32],
    ids: &mut [u32],
    k: usize,
) -> Result<()> {
    if hidden.len() != H
        || !hidden.iter().chain(logits).all(|x| x.is_finite())
        || !(1..=V).contains(&k)
        || k > ids.len()
    {
        return Err("invalid teacher record".into());
    }
    let order = |a: &u32, b: &u32| {
        logits[*b as usize]
            .total_cmp(&logits[*a as usize])
            .then(a.cmp(b))
    };
    ids.select_nth_unstable_by(k - 1, order);
    let top = &mut ids[..k];
    top.sort_unstable_by(order);
    words(out, hidden.iter().map(|v| v.to_bits()))?;
    words(out, [pair[0], pair[1], k as u32])?;
    words(out, top.iter().copied())?;
    words(out, top.iter().map(|&i| logits[i as usize].to_bits()))?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [model, input, output, map, k] = args.as_slice() else {
        return Err(
            "usage: cpm5-dump-l25 MODEL.gguf TOKENS.u32 TEACHER.bin VOCAB.u32 TOP_K".into(),
        );
    };
    let k: usize = k.to_str().ok_or("invalid top-k")?.parse()?;
    if !(1..=V).contains(&k) {
        return Err("top-k must be 1..12800".into());
    }
    let mut raw = Vec::new();
    File::open(input)?
        .take((MAX * 4 + 1) as u64)
        .read_to_end(&mut raw)?;
    let (chunks, tail) = raw.as_chunks::<4>();
    if !tail.is_empty() || chunks.len() < 2 {
        return Err("expected 2..32768 little-endian u32 IDs".into());
    }
    let tokens: Vec<_> = chunks.iter().copied().map(u32::from_le_bytes).collect();
    let cpus = sched::online_allowed_cpus();
    let cpus = &cpus[..cpus.len().min(8)];
    let n_ctx = tokens.len().next_multiple_of(256);
    let loaded = model::load::open(model.as_ref(), cpus.len(), n_ctx, &Default::default())?;
    let d = &loaded.plan.desc;
    if d.arch != "minicpm5_moe" || d.n_layer != 28 || d.n_embd != H || d.n_recurrent() != 0 {
        return Err("expected 28-layer MiniCPM5".into());
    }
    let ids = shortlist(&tokens, d.n_vocab)?;
    let mut order: Vec<_> = (0..d.n_vocab as u32).collect();
    let pool = sched::Pool::new(cpus, std::time::Duration::from_micros(200))?;
    let mut engine = Engine::new(
        &loaded.plan,
        &loaded.ws,
        EngineConfig {
            n_ctx,
            logits: true,
            trace: false,
            profile: false,
        },
    )?;
    engine.set_hidden_tap(&[25]);
    let mut out = BufWriter::with_capacity(1 << 20, File::create_new(output)?);
    let mut vocab = BufWriter::new(File::create_new(map)?);
    words(&mut vocab, ids.iter().copied())?;
    vocab.flush()?;
    for &[prev, next] in tokens.array_windows::<2>() {
        engine.step(&pool, prev);
        record(
            &mut out,
            engine.tapped_lane(0),
            [prev, next],
            engine.logits(),
            &mut order,
            k,
        )?;
        if !order[..k].iter().any(|id| ids.binary_search(id).is_ok()) {
            return Err("teacher missed shortlist, discard output and increase top-k".into());
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout() {
        let mut bytes = vec![];
        record(
            &mut bytes,
            &[1.25; H],
            [4, 5],
            &[1., 3., 2.],
            &mut [0, 1, 2],
            2,
        )
        .unwrap();
        assert_eq!(
            &bytes[4 * H..],
            [4, 5, 2, 1, 2, 3f32.to_bits(), 2f32.to_bits()]
                .map(u32::to_le_bytes)
                .as_flattened()
        );
        let ids = shortlist(&[3, 42000], 50000).unwrap();
        assert_eq!(ids.len(), V);
        assert_eq!(ids.last(), Some(&42000));
    }

    #[test]
    #[ignore = "requires Python with NumPy"]
    fn python_roundtrip() {
        use std::process::{Command, Stdio};
        let mut child = Command::new("python3")
            .current_dir("../../tools")
            .args([
                "-c",
                r#"
import sys, io, numpy as np, vtcm_drafter_distill_v2 as d
data=sys.stdin.buffer
ids=d.vocab_map(np.frombuffer(data.read(4*d.V),'<u4'))
assert ids[-1]==42000
blob=data.read()
(h,p,n,i,l),=d.records(io.BytesIO(blob),True)
assert np.all(h==1.25) and (p,n)==(3,42000) and list(i)==[2,1] and list(l)==[4.,2.]
assert len(list(d.batches(d.records(io.BytesIO(blob),True),ids,1,1)))==1
"#,
            ])
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        let mut input = BufWriter::new(child.stdin.take().unwrap());
        words(&mut input, shortlist(&[3, 42000], 50000).unwrap()).unwrap();
        record(
            &mut input,
            &[1.25; H],
            [3, 42000],
            &[1., 2., 4.],
            &mut [0, 1, 2],
            2,
        )
        .unwrap();
        drop(input);
        assert!(child.wait().unwrap().success());
    }
}
