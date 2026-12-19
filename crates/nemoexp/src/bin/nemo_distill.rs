//! In-process native Nano teacher and VTCM student. See docs/nemo-distill.md.
use half::f16;
use nemoexp::vdraft_train::{Edge, Trainer, WarmKv, H, K, V};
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

const BUILTIN: &str = "--builtin-corpus";
const TRAIN: &[&str] = &[
    "[INST]Describe a winter ferry crossing in the first person. Include three sounds.[/INST]",
    "[INST]Implement a Rust iterator over nonempty CSV fields with lifetimes and a test.[/INST]",
    "[INST]Write Python to group timestamped log entries by hour without pandas.[/INST]",
    "[INST]Implement a bounded circular queue in C with push and pop.[/INST]",
    "[INST]Return a JSON array of five books with title, year and a list of themes.[/INST]",
    "[AVAILABLE_TOOLS][{\"name\":\"weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}][/AVAILABLE_TOOLS][INST]Check the weather in Bergen.[/INST][TOOL_CALLS]",
    "[INST]How many ways can four people sit around a round table? Explain.[/INST][THINK]",
    "[INST]Summarize the water cycle for a primary school class.[/INST]",
    "[INST]Write a Rust function that merges sorted slices into a Vec.[/INST]",
    "[INST]Show Python tests for a function that finds duplicate filenames.[/INST]",
    "[INST]Write a C function to calculate the median of three integers.[/INST]",
    "[INST]Generate a JSON object describing three trains with stops and times.[/INST]",
    "[INST]Call search_books with query and limit to find two astronomy books.[/INST][TOOL_CALLS]",
    "[INST]A tank fills in six hours and drains in nine. Find the net filling time.[/INST][THINK]",
];
const HELD: &[&str] = &[
    "[INST]Write a letter from a lighthouse keeper to a retiring teacher.[/INST]",
    "[INST]Parse a hex color string into Result<[u8; 3], String> in Rust.[/INST]",
    "[INST]Write a Python generator for overlapping windows of a sequence.[/INST]",
    "[INST]Show a C function to reverse a singly linked list.[/INST]",
    "[INST]Return only JSON for an invoice with three line items, currency and total.[/INST]",
    "[INST]Call route with origin and destination to plan travel from Oslo to Lund.[/INST][TOOL_CALLS]",
    "[INST]Count the positive divisors of 360 and justify your answer.[/INST][THINK]",
];
fn corpus(
    tok: &Tokenizer,
    path: &str,
    held: bool,
    mut visit: impl FnMut(u32, &[u32]) -> Result<bool>,
) -> Result<()> {
    if path == BUILTIN {
        for (i, text) in (if held { HELD } else { TRAIN }).iter().enumerate() {
            let mut ids = tok.encode(text, false, true);
            if let Some(bos) = tok.bos {
                ids.insert(0, bos)
            }
            if visit(i as u32, &ids)? {
                break;
            }
        }
        return Ok(());
    }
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

fn ranked_ids(tok: &Tokenizer, path: &str) -> Result<Vec<u32>> {
    let mut counts = vec![0; tok.n_vocab()];
    corpus(tok, path, false, |_, ids| {
        for &id in ids {
            counts[id as usize] += 1
        }
        Ok(false)
    })?;
    shortlist(&counts, |id| {
        tok.token_attr(id) & (attr::CONTROL | attr::USER_DEFINED | attr::UNKNOWN) != 0
            || tok.bos == Some(id)
            || tok.is_eog(id)
    })
}
fn build(tok: &Tokenizer, path: &str, dest: &str) -> Result<()> {
    let ids = ranked_ids(tok, path)?;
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
nemo_distill --synthetic-test | --live tekken.json corpus|--builtin-corpus pack available_MiB
  [--shortlist map] [--out draft.oxvd01 | --eval draft.oxvd01]
  [--qat] [--eval-warm-kv] [--stress] [--unroll 1..3] [--steps 30] [--lr 0.0001] [--checkpoint-every N]";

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
    kv: Option<WarmKv>,
    bursts: usize,
    hits: [usize; 3],
    tokens: usize,
    elapsed: Duration,
    skipped: usize,
}
impl Stats {
    fn eval(&mut self, model: &mut Trainer, h: &[f32; H], edges: &[Edge]) -> Result<usize> {
        let accepted = if let Some(kv) = &mut self.kv {
            model.accepted_warm(kv, h, edges)?
        } else {
            model.accepted(h, edges)?
        };
        self.bursts += 1;
        for hit in &mut self.hits[..accepted] {
            *hit += 1
        }
        Ok(accepted)
    }
    fn report(&self) -> Result<()> {
        if self.bursts == 0 {
            return Err("no complete bursts".into());
        }
        let [a, b, c] = self.hits.map(|v| v as f64 / self.bursts as f64);
        let mean = a + b + c;
        println!("kv={} bursts={} top1={a:.5} prefix2={b:.5} prefix3={c:.5} alpha_1={a:.5} alpha_2={b:.5} alpha_3={c:.5} E[L]={mean:.5} tokens/verify={:.5}",if self.kv.is_some(){"warm"}else{"cold"},self.bursts,1.+mean);
        Ok(())
    }
}

// Two disjoint three-edge sequences (eight under stress). Each step changes token. The evaluation
// split uses different hidden perturbations and the same transition rule.
fn synthetic(i: usize, stress: bool, h: &mut [f32; H], edges: &mut [Edge]) {
    let base = (i % if stress { 8 } else { 2 }) as u32 * 4;
    let mut state = i as u64 + 1;
    for (j, x) in h.iter_mut().enumerate() {
        if stress {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *x = f16::from_f32((state >> 32) as i32 as f32 * 1e-12).to_f32();
            continue;
        }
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

fn benchmark(
    model: &mut Trainer,
    mut master: Option<&mut Trainer>,
    warm: bool,
    stress: bool,
) -> Result<()> {
    let mut stats = Stats {
        kv: warm.then(WarmKv::default),
        ..Stats::default()
    };
    let (mut fp, mut packed) = (0., 0.);
    let mut h = [0.; H];
    let mut edges = [Edge::default(), Edge::default(), Edge::default()];
    for i in 10000..10000 + if stress { 64 } else { 8 } {
        synthetic(i, stress, &mut h, &mut edges);
        if let Some(m) = master.as_deref_mut() {
            fp += m.score(&h, &edges)?;
            packed += model.score(&h, &edges)?
        }
        stats.eval(model, &h, &edges)?;
    }
    if master.is_some() {
        let n = stats.bursts as f64;
        println!(
            "cold fp32_loss={:.8} packed_loss={:.8} export_delta={:.8}",
            fp / n,
            packed / n,
            (packed - fp) / n
        )
    }
    stats.report()
}

fn live(
    args: &[String],
    width: usize,
    held: bool,
    warm: bool,
    mut visit: impl FnMut(bool, &[f32; H], &[Edge]) -> Result<Option<usize>>,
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
    let limit = if warm { 3072 } else { 96 };
    let mut session = NemoSession::open(Path::new(&args[2]), 4096, available)?;
    let mut top = Vec::with_capacity(262144);
    let mut states = vec![[0.; H]; width];
    let mut edges = vec![Edge::default(); width];
    corpus(&tok, &args[1], held, |seq, ids| {
        if ids.is_empty() || ids.len() + limit > session.context() {
            return Err(format!("invalid prompt length at line {}", seq + 1).into());
        }
        session.reset();
        let logits = session.prefill(ids)?;
        let mut prev = best(&logits, &mut top)?;
        session.recycle_logits(logits);
        let mut filled = 0;
        let mut skip = false;
        let mut first = true;
        for _ in 0..limit {
            if tok.is_eog(prev) {
                break;
            }
            if session.last_hidden().len() != H {
                return Err("bad hidden state".into());
            }
            for (dst, &x) in states[filled].iter_mut().zip(session.last_hidden()) {
                *dst = f16::from_f32(x).to_f32();
                if !dst.is_finite() {
                    return Err("hidden state outside fp16 range".into());
                }
            }
            edges[filled].seed = prev;
            let logits = session.decode(prev)?;
            prev = best(&logits, &mut top)?;
            session.recycle_logits(logits);
            if skip {
                skip = false;
                continue;
            }
            edges[filled].top.copy_from_slice(&top);
            filled += 1;
            if filled == width {
                let Some(advance) = visit(first, &states[0], &edges)? else {
                    return Ok(true);
                };
                first = false;
                // Reuse teacher lookahead after a miss. Full acceptance consumes
                // one additional token (the final verified proposal).
                skip = advance > width;
                let used = advance.min(width);
                states.rotate_left(used);
                edges.rotate_left(used);
                filled -= used;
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
    let (mut qat, mut warm, mut stress) = (false, false, false);
    let mut flags = flags.iter().map(String::as_str);
    while let Some(flag) = flags.next() {
        match flag {
            "--qat" => {
                qat = true;
                continue;
            }
            "--eval-warm-kv" => {
                warm = true;
                continue;
            }
            "--stress" => {
                stress = true;
                continue;
            }
            _ => {}
        }
        let val = flags.next().ok_or(USAGE)?;
        match flag {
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
    let builtin = !synth && args[2] == BUILTIN;
    if (stress && !synth)
        || (qat && eval.is_some())
        || (warm && !builtin && !synth && eval.is_none())
        || steps == 0
        || !(1..=3).contains(&width)
    {
        return Err(USAGE.into());
    }
    let evaluate = |model: &mut Trainer| -> Result<()> {
        let mut stats = Stats {
            kv: warm.then(WarmKv::default),
            ..Stats::default()
        };
        live(&args[1..5], 3, true, warm, |first, h, e| {
            if first {
                if let Some(kv) = &mut stats.kv {
                    kv.reset()
                }
            }
            let n = stats.eval(model, h, e)?;
            Ok(Some(if warm { 1 + n } else { 3 }))
        })?;
        stats.report()
    };
    if let Some(path) = eval {
        let mut model = Trainer::load(&read(path, 6_926_464)?)?;
        return if synth {
            benchmark(&mut model, None, warm, stress)
        } else {
            evaluate(&mut model)
        };
    }
    let ids = match shortlist {
        Some(path) => map(path)?,
        None if builtin => ranked_ids(&Tokenizer::from_tekken(&args[1])?, BUILTIN)?,
        None if synth => (0..V as u32).collect(),
        None => return Err("provide --shortlist".into()),
    };
    let mut model = Trainer::new(ids)?;
    if synth {
        benchmark(&mut Trainer::load(&model.export()?)?, None, warm, stress)?
    }
    if qat {
        model.enable_qat()?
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
            synthetic(i, stress, &mut h, &mut edges);
            train(&h, &edges)?;
        }
    } else {
        live(&args[1..5], width, false, false, |_, h, e| {
            Ok((!train(h, e)?).then_some(width))
        })?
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
    model.disable_qat();
    let mut restored = save(&model, out)?;
    if synth {
        benchmark(&mut restored, Some(&mut model), warm, stress)?
    } else if builtin {
        drop(model);
        evaluate(&mut restored)?
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_is_disjoint() {
        assert!(HELD.iter().all(|prompt| !TRAIN.contains(prompt)));
        for split in [TRAIN, HELD] {
            for tag in ["Rust", "Python", " C ", "JSON", "[TOOL_CALLS]", "[THINK]"] {
                assert!(split.iter().any(|text| text.contains(tag)), "{tag}");
            }
        }
    }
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
