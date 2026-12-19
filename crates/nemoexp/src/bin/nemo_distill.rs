//! In-process native Nano teacher and VTCM student. See docs/nemo-distill.md.
use half::f16;
use nemoexp::vdraft_train::{Edge, Trainer, H, K, V};
use nemoexp::NemoSession;
use std::time::{Duration, Instant};
use std::{
    error::Error,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};
use tokenizer::{attr, Tokenizer};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn best(logits: &[f32], scratch: &mut Vec<(u32, f32)>) -> Result<u32> {
    if logits.len() != 262144 || !logits.iter().all(|x| x.is_finite()) {
        return Err("bad Nano logits".into());
    }
    scratch.clear();
    scratch.extend((0u32..).zip(logits.iter().copied()));
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    scratch.select_nth_unstable_by(K, cmp);
    scratch.truncate(K);
    scratch.sort_unstable_by(cmp);
    Ok(scratch[0].0)
}

fn corpus(
    tok: &Tokenizer,
    path: &str,
    mut visit: impl FnMut(u32, &[u32]) -> Result<bool>,
) -> Result<()> {
    let mut input = BufReader::new(File::open(path)?);
    let mut line = String::new();
    for seq in 0..u32::MAX {
        line.clear();
        if input.by_ref().take(1048577).read_line(&mut line)? == 0 {
            return Ok(());
        }
        if line.len() > 1048576 {
            return Err("prompt line exceeds 1 MiB".into());
        }
        if line.trim().is_empty() {
            continue;
        }
        let obj: serde_json::Value;
        let text = if path.ends_with(".jsonl") {
            obj = serde_json::from_str(&line)?;
            obj["text"]
                .as_str()
                .or_else(|| obj["prompt"].as_str())
                .ok_or("expected text or prompt")?
        } else {
            line.trim_end_matches(['\r', '\n'])
        };
        let mut ids = tok.encode(text, false, false);
        if let Some(bos) = tok.bos {
            ids.insert(0, bos)
        }
        if visit(seq, &ids)? {
            return Ok(());
        }
    }
    Err("too many prompts".into())
}

fn shortlist(counts: &[u64], special: impl Fn(u32) -> bool) -> Result<Vec<u32>> {
    if !(V..=262144).contains(&counts.len()) {
        return Err("cannot fit Tekken specials and fill shortlist".into());
    }
    let mut ids: Vec<_> = (0..counts.len() as u32).collect();
    ids.sort_unstable_by_key(|&i| {
        if special(i) {
            (false, 0, i)
        } else {
            (true, u64::MAX - counts[i as usize], i)
        }
    });
    if ids.get(V).is_some_and(|&i| special(i)) {
        return Err("too many specials".into());
    }
    ids.truncate(V);
    Ok(ids)
}

fn build(tok: &Tokenizer, path: &str, dest: &str) -> Result<()> {
    let mut counts = vec![0; tok.n_vocab()];
    corpus(tok, path, |_, ids| {
        for &id in ids {
            counts[id as usize] += 1
        }
        Ok(false)
    })?;
    let ids = shortlist(&counts, |id| {
        tok.token_attr(id) & (attr::CONTROL | attr::USER_DEFINED | attr::UNKNOWN) != 0
            || tok.bos == Some(id)
            || tok.is_eog(id)
    })?;
    let mut file = BufWriter::new(File::create(dest)?);
    if dest.ends_with(".json") {
        serde_json::to_writer(&mut file, &ids)?
    } else {
        for id in ids {
            file.write_all(&id.to_le_bytes())?
        }
    }
    file.flush()?;
    Ok(())
}

const USAGE: &str = "nemo_distill --build-shortlist tekken.json corpus map.json|map.bin
nemo_distill --synthetic-test | --live tekken.json corpus pack available_MiB
  [--shortlist map] [--out draft.oxvd01 | --eval draft.oxvd01]
  [--unroll 1..3] [--steps 30] [--lr 0.0001] [--checkpoint-every N]";

fn read(path: &str, limit: u64) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        return Err("oversized input".into());
    }
    Ok(data)
}

fn map(path: &str) -> Result<Vec<u32>> {
    let data = read(path, 1 << 20)?;
    if path.ends_with(".json") {
        return Ok(serde_json::from_slice(&data)?);
    }
    if data.len() != V * 4 {
        return Err("invalid map size".into());
    }
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect())
}

fn save(model: &Trainer, path: &str) -> Result<Trainer> {
    let bytes = model.export()?;
    let restored = Trainer::load(&bytes)?;
    let cos = model.verify(&restored)?;
    let path = Path::new(path);
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
    file.write_all(&bytes)?;
    file.persist(path)?;
    println!("verified {} bytes min_cos={cos:.7}", bytes.len());
    Ok(restored)
}

#[derive(Default)]
struct Stats {
    bursts: usize,
    hits: [usize; 3],
    tokens: usize,
    elapsed: Duration,
    skipped: usize,
}
impl Stats {
    fn eval(&mut self, model: &mut Trainer, h: &[f32; H], edges: &[Edge]) -> Result<()> {
        let accepted = model.accepted(h, edges)?;
        self.bursts += 1;
        for hit in &mut self.hits[..accepted] {
            *hit += 1
        }
        Ok(())
    }
    fn report(&self) -> Result<()> {
        if self.bursts == 0 {
            return Err("no complete bursts".into());
        }
        let [a, b, c] = self.hits.map(|v| v as f64 / self.bursts as f64);
        let mean = a + b + c;
        println!("bursts={} top1={a:.5} prefix2={b:.5} prefix3={c:.5} E[α]={mean:.5} tokens/verify={:.5}",self.bursts,1.+mean);
        Ok(())
    }
}

// Two disjoint three-edge sequences. Each step changes token. The evaluation
// split uses different hidden perturbations and the same transition rule.
fn synthetic(i: usize, h: &mut [f32; H], edges: &mut [Edge]) {
    let base = (i % 2) as u32 * 4;
    for (j, x) in h.iter_mut().enumerate() {
        *x = f16::from_f32(
            (if j % 2 == 0 { 0.01 } else { -0.01 }) + ((i + j) % 127) as f32 * 0.00001,
        )
        .to_f32();
    }
    for (t, edge) in edges.iter_mut().enumerate() {
        edge.seed = base + t as u32;
        edge.top = std::array::from_fn(|k| {
            (
                (edge.seed + 1 + k as u32) % 32,
                if k == 0 { 14. } else { 0. },
            )
        });
    }
}

fn benchmark(model: &mut Trainer) -> Result<()> {
    let mut stats = Stats::default();
    let mut h = [0.; H];
    let mut edges = [Edge::default(), Edge::default(), Edge::default()];
    for i in 100..108 {
        synthetic(i, &mut h, &mut edges);
        stats.eval(model, &h, &edges)?;
    }
    stats.report()
}

fn live(
    args: &[String],
    width: usize,
    mut visit: impl FnMut(&[f32; H], &[Edge]) -> Result<bool>,
) -> Result<()> {
    let tok = Tokenizer::from_tekken(&args[0])?;
    if tok.n_vocab() != 262144 {
        return Err("expected Nano Tekken vocabulary".into());
    }
    let available = args[3]
        .parse::<u64>()?
        .checked_mul(1 << 20)
        .and_then(|v| v.checked_sub(256 << 20))
        .ok_or("insufficient memory budget")?;
    let mut session = NemoSession::open(Path::new(&args[2]), 4096, available)?;
    let mut top = Vec::with_capacity(262144);
    let mut h = [0.; H];
    let mut edges = vec![Edge::default(); width];
    corpus(&tok, &args[1], |seq, ids| {
        if ids.is_empty() || ids.len() + 96 > session.context() {
            return Err(format!("invalid prompt length at line {}", seq + 1).into());
        }
        session.reset();
        let logits = session.prefill(ids)?;
        let mut prev = best(&logits, &mut top)?;
        session.recycle_logits(logits);
        for _ in 0..96 / width {
            // Capture once, BEFORE consuming the seed, as in the DSP STEP call.
            if session.last_hidden().len() != H {
                return Err("bad hidden state".into());
            }
            for (dst, &x) in h.iter_mut().zip(session.last_hidden()) {
                *dst = f16::from_f32(x).to_f32();
                if !dst.is_finite() {
                    return Err("hidden state outside fp16 range".into());
                }
            }
            for edge in &mut edges {
                if tok.is_eog(prev) {
                    return Ok(false);
                }
                edge.seed = prev;
                let logits = session.decode(prev)?;
                prev = best(&logits, &mut top)?;
                session.recycle_logits(logits);
                edge.top.copy_from_slice(&top);
            }
            if visit(&h, &edges)? {
                return Ok(true);
            }
        }
        Ok(false)
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mode = args.first().ok_or(USAGE)?.as_str();
    if mode == "--build-shortlist" && args.len() == 4 {
        return build(&Tokenizer::from_tekken(&args[1])?, &args[2], &args[3]);
    }
    // Enter the pool once so each matrix operation avoids the external Rayon job queue.
    rayon::ThreadPoolBuilder::new()
        .use_current_thread()
        .build_global()?;
    let synth = mode == "--synthetic-test";
    let flags = if synth {
        &args[1..]
    } else if mode == "--live" && args.len() >= 5 {
        &args[5..]
    } else {
        return Err(USAGE.into());
    };
    let (mut out, mut eval, mut shortlist) = ("draft.oxvd01", None, None);
    let (mut steps, mut width, mut lr, mut every) = (30usize, 3usize, 0.0001f32, 0usize);
    for pair in flags.chunks(2) {
        let val = pair.get(1).ok_or(USAGE)?.as_str();
        match pair[0].as_str() {
            "--out" => out = val,
            "--eval" => eval = Some(val),
            "--shortlist" => shortlist = Some(val),
            "--steps" => steps = val.parse()?,
            "--unroll" => width = val.parse()?,
            "--lr" => lr = val.parse()?,
            "--checkpoint-every" => every = val.parse()?,
            _ => return Err(USAGE.into()),
        }
    }
    if steps == 0 || !(1..=3).contains(&width) {
        return Err(USAGE.into());
    }
    if let Some(path) = eval {
        let mut model = Trainer::load(&read(path, 6_926_464)?)?;
        if synth {
            return benchmark(&mut model);
        }
        let mut stats = Stats::default();
        live(&args[1..5], 3, |h, e| {
            stats.eval(&mut model, h, e)?;
            Ok(false)
        })?;
        return stats.report();
    }
    let ids = match shortlist {
        Some(path) => map(path)?,
        None if synth => (0..V as u32).collect(),
        None => return Err("provide --shortlist".into()),
    };
    let mut model = Trainer::new(ids)?;
    if synth {
        benchmark(&mut Trainer::load(&model.export()?)?)?
    }
    let mut stats = Stats::default();
    let mut train = |h: &[f32; H], edges: &[Edge]| -> Result<bool> {
        let start = Instant::now();
        let Some(loss) = model.train(h, edges, steps, lr)? else {
            stats.skipped += 1;
            return Ok(false);
        };
        stats.elapsed += start.elapsed();
        stats.tokens += edges.len();
        stats.bursts += 1;
        println!("update={} loss={loss:.8}", stats.bursts);
        if every > 0 && stats.bursts.is_multiple_of(every) && stats.bursts < steps {
            save(&model, out)?;
        }
        Ok(stats.bursts == steps)
    };
    if synth {
        let mut h = [0.; H];
        let mut edges = vec![Edge::default(); width];
        for i in 0..steps {
            synthetic(i, &mut h, &mut edges);
            train(&h, &edges)?;
        }
    } else {
        live(&args[1..5], width, train)?
    }
    if stats.tokens == 0 {
        return Err("no trainable bursts".into());
    }
    let speed = stats.tokens as f64 / stats.elapsed.as_secs_f64();
    println!(
        "student tokens={} skipped={} {:.2} tok/s {:.3} effective GFLOP/s",
        stats.tokens,
        stats.skipped,
        speed,
        speed * 6. * 6832128. / 1e9
    );
    let mut restored = save(&model, out)?;
    if synth {
        benchmark(&mut restored)?
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranked() {
        let mut counts = vec![0; V + 4];
        counts[V] = 10;
        let ids = shortlist(&counts, |i| i < 3).unwrap();
        assert_eq!(&ids[..5], &[0, 1, 2, V as u32, 3]);
        assert_eq!(ids.len(), V);
        assert!(shortlist(&counts, |_| true).is_err());
    }
    #[test]
    fn top_ties() {
        let mut v = vec![0.; 262144];
        v[9000] = 1.;
        let mut top = vec![];
        assert_eq!(best(&v, &mut top).unwrap(), 9000);
        assert_eq!(top[31].0, 30);
    }
}
