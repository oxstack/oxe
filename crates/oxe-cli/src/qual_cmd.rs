//! Full-vocabulary, teacher-forced distribution checks and free-running contract probes.
use serde_json::{json, Value};
use server::{
    engine::{token_lock_tier, Engine, FastConfig, FastMode, TOKEN_LOCK_HARD},
    generate::{build_token_lock_tiers, collect_strict_tokens, GenParams, Worker},
    oxe_engine::OxeEngine,
    sampling::SamplingParams,
};
use tokenizer::Tokenizer;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn log_z(row: &[f32]) -> Result<f64> {
    if row.is_empty() || row.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite or missing logits".into());
    }
    let m = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    Ok(m + row
        .iter()
        .map(|&x| (f64::from(x) - m).exp())
        .sum::<f64>()
        .ln())
}
fn kl(p: &[f32], q: &[f32]) -> Result<f64> {
    if p.len() != q.len() {
        return Err("vocabulary changed".into());
    }
    let (a, b) = (log_z(p)?, log_z(q)?);
    let v = p
        .iter()
        .zip(q)
        .map(|(&x, &y)| {
            let l = f64::from(x) - a;
            l.exp() * (l - (f64::from(y) - b))
        })
        .sum::<f64>();
    Ok(v.max(0.))
}
fn winner(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .rev()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32
}
// Stable token ID tie-break, with no full-vocabulary sort.
fn top5(row: &[f32]) -> [usize; 5] {
    let mut ids = [usize::MAX; 5];
    for (i, &x) in row.iter().enumerate() {
        if let Some(j) = ids.iter().position(|&id| id == usize::MAX || x > row[id]) {
            ids[j..].rotate_right(1);
            ids[j] = i;
        }
    }
    ids.sort_unstable();
    ids
}
fn metrics(rows: &mut [f64]) -> (f64, f64) {
    rows.sort_by(f64::total_cmp);
    (
        rows.iter().sum::<f64>() / rows.len() as f64,
        rows[(99 * rows.len()).div_ceil(100) - 1],
    )
}
fn exact(p: &[f32], q: &[f32]) -> bool {
    p.iter()
        .map(|x| x.to_bits())
        .eq(q.iter().map(|x| x.to_bits()))
}
fn contract(kind: &str, text: &str) -> bool {
    let s = text.trim();
    match kind {
        "json" => {
            serde_json::from_str::<Value>(s).is_ok_and(|v| v == json!({"count":17,"ok":true}))
        }
        "tool" => s
            .strip_prefix("<tool_call>")
            .and_then(|s| s.strip_suffix("</tool_call>"))
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .is_some_and(|v| v == json!({"name":"lookup","arguments":{"id":17}})),
        "copy" => text == "if (id != 17) { return false; }",
        "edit" => s == "@@ -1 +1 @@\n-return x + 1\n+return x + 2",
        key if key.starts_with("needle:") => s == &key[7..],
        _ => false,
    }
}
fn generate<E: Engine>(
    w: &mut Worker<E>,
    tok: &Tokenizer,
    prompt: &[u32],
    mode: FastMode,
) -> Result<server::generate::GenResult> {
    let gp = GenParams {
        n_predict: 64,
        special: true,
        cache_prompt: true,
        fast_mode: mode,
        sampling: SamplingParams {
            temperature: 0.,
            ..Default::default()
        },
        ..Default::default()
    };
    w.generate(tok, prompt, &gp, &mut |_| true)
        .map_err(|e| format!("generation failed {e:?}").into())
}
pub fn run(mut args: impl Iterator<Item = String>, json_lines: bool) -> Result<()> {
    let path = args
        .next()
        .ok_or("usage: oxe qual MODEL.gguf [strict|fast|turbo|all] [context]")?;
    if path == "--help" {
        println!("oxe qual MODEL.gguf [strict|fast|turbo|all] [context]");
        return Ok(());
    }
    let requested = args.next().unwrap_or_else(|| "all".into());
    let requested = requested.strip_prefix(':').unwrap_or(&requested);
    let ctx = args.next().map_or(Ok(8192), |s| s.parse::<usize>())?;
    if !(1024..=1_048_576).contains(&ctx)
        || args.next().is_some()
        || !matches!(requested, "strict" | "fast" | "turbo" | "all")
    {
        return Err("invalid mode or context".into());
    }
    let tok = Tokenizer::from_gguf(&path).map_err(|e| format!("{e:?}"))?;
    let tiers = build_token_lock_tiers(&tok);
    let mut engine = OxeEngine::open(path.as_ref(), &sched::online_allowed_cpus(), ctx)?;
    engine.set_token_lock_tiers(&tiers);
    engine.set_strict_tokens(&collect_strict_tokens(&tok));
    let prompt = tok.encode(
        "Return one valid tool call with a JSON object and integer id.\n",
        true,
        true,
    );
    let answer=tok.encode("<tool_call>{\"name\":\"lookup\",\"arguments\":{\"id\":17}}</tool_call>\nif x != 0 && x < 10 { return true }",false,true);
    if answer.is_empty() || answer.len().saturating_mul(tok.n_vocab()) > 32 << 20 {
        return Err("invalid or oversized logit fixture".into());
    }
    let mut keys = std::collections::HashSet::new();
    for key in ["name", "arguments", "id", "count", "ok"] {
        keys.extend(tok.encode(key, false, true));
    }
    let locked = |t| token_lock_tier(&tiers, t) == TOKEN_LOCK_HARD || keys.contains(&t);
    let mut passed = true;
    let mut results = Vec::new();
    let mut gold = Vec::new();
    engine.set_fast_mode(FastMode::Strict);
    engine.prefill(&prompt)?;
    for &t in &answer {
        let row = engine.decode(t)?;
        log_z(row)?;
        gold.push(row.to_vec());
    }
    let mut cases = vec![
        ("copy", tok.encode("Copy the following exactly, with no extra whitespace or explanation.\nif (id != 17) { return false; }\n",true,true)),
        ("json", tok.encode("Return only JSON with count 17 and ok true.",true,true)),
        ("tool", tok.encode("Emit only <tool_call> followed by JSON with name lookup and arguments containing id 17, then </tool_call>.",true,true)),
        ("edit",tok.encode("Return only a unified diff hunk starting @@ -1 +1 @@ changing return x + 1 to return x + 2.",true,true)),
    ];
    let filler = tok.encode("The sky is clear. ", false, false);
    if filler.is_empty() {
        return Err("empty filler".into());
    }
    for (fraction, label) in [
        (1, "needle:731942"),
        (5, "needle:482103"),
        (9, "needle:927530"),
    ] {
        let mut p = tok.encode("Find the unique six digit key. ", true, true);
        let n = ctx - 256;
        for i in 0..n {
            if i == n * fraction / 10 {
                p.extend(tok.encode(&format!("The key is {}. ", &label[7..]), false, false));
            }
            p.push(filler[i % filler.len()]);
        }
        p.extend(tok.encode("Return only the six digit key.\n", false, false));
        cases.push((label, p));
    }
    for mode in [
        FastMode::Strict,
        FastMode::NearLossless(FastConfig::default_near_lossless()),
        FastMode::Turbo(FastConfig::default_turbo()),
    ] {
        if mode.is_fast() && requested != "all" && requested != mode.as_str() {
            continue;
        }
        engine.set_fast_mode(FastMode::Strict);
        engine.reset();
        engine.prefill(&prompt)?;
        let anchor = engine.snapshot()?;
        engine.select_decode_mode(mode, false)?;
        let mut rows = Vec::new();
        let mut violations = 0;
        let (mut one, mut five) = (0, 0);
        for (&t, p) in answer.iter().zip(&gold) {
            let q = engine.decode(t)?;
            rows.push(kl(p, q)?);
            if !mode.is_fast() && !exact(p, q) {
                return Err("strict bit mismatch".into());
            }
            let (a, b) = (winner(p), winner(q));
            one += usize::from(a == b);
            five += usize::from(top5(p) == top5(q));
            if a != b && (locked(a) || locked(b)) {
                violations += 1
            }
        }
        engine.set_fast_mode(FastMode::Strict);
        engine.restore(&anchor)?;
        for (&t, p) in answer.iter().zip(&gold) {
            if !exact(p, engine.decode(t)?) {
                return Err("strict replay mismatch".into());
            }
        }
        let (mean, p99) = metrics(&mut rows);
        let limit = if mode.is_turbo() {
            0.22
        } else if mode.is_fast() {
            0.05
        } else {
            0.
        };
        let mut ok = mean <= limit && p99 <= limit && violations == 0;
        engine.reset();
        let mut worker = Worker::new(engine, 4);
        let mut hits = [0; 5];
        let mut indexed = 0;
        for (kind, tokens) in &cases {
            let syncs = worker.engine.quest_sync_count();
            let output = generate(&mut worker, &tok, tokens, mode)?;
            let i = match *kind {
                "json" => 0,
                "tool" => 1,
                "edit" => 2,
                "copy" => 4,
                _ => 3,
            };
            if i == 3 && worker.engine.quest_sync_count() != syncs {
                indexed += 1;
            }
            hits[i] += usize::from(contract(kind, &output.text));
            if mode.is_fast() && i == 0 {
                let mut extended = tokens.clone();
                extended.extend(output.tokens.iter().take(16));
                let cap = worker.cache.fast_taint_pos.unwrap_or(tokens.len());
                let replay = generate(&mut worker, &tok, &extended, FastMode::Strict)?;
                if replay.timings.cache_n > cap {
                    return Err("tainted reuse".into());
                }
                worker.engine.reset();
                worker = Worker::new(worker.engine, 4);
                if replay.tokens != generate(&mut worker, &tok, &extended, FastMode::Strict)?.tokens
                {
                    return Err("warm strict replay mismatch".into());
                }
            }
        }
        engine = worker.engine;
        ok &= hits == [1, 1, 1, 3, 1];
        passed &= ok;
        let result = json!({
            "mode":mode.as_str(),
            "top1_agreement":one as f64/rows.len() as f64,
            "top5_set_agreement":five as f64/rows.len() as f64,
            "exact_copy":hits[4]==1,
            "mean_kl":mean, "p99_kl":p99,"kl_limit":limit,
            "lock_violations":violations,"json":hits[0],"tool":hits[1],
            "edit_pass_rate":hits[2],"quest_indexed_probes":indexed,
            "niah_recall":hits[3] as f64/3.,"passed":ok
        });
        if json_lines {
            println!("{result}");
        } else {
            results.push(result);
        }
    }
    if !json_lines {
        println!(
            "{}",
            json!({"passed":passed,"modes":results,"forge_hits":model::forge_hits(),"forge_fallbacks":model::forge_fallbacks()})
        );
    }
    if !passed {
        return Err("quality contract failed".into());
    }
    Ok(())
}
#[test]
fn gates() {
    assert_eq!(top5(&[0., 1., 3., 2., 1., 1., 1.]), [1, 2, 3, 4, 5]);
    assert!(contract("copy", "if (id != 17) { return false; }"));
    assert!(!contract("copy", "if (id != 17) { return false; } "));
    assert!(!exact(&[0.], &[-0.]));
    assert!(kl(&[f32::NAN], &[1.]).is_err());
    assert_eq!(kl(&[1000., -1000.], &[1000., -1000.]).unwrap(), 0.);
    assert!(kl(&[1., 0.], &[0., 1.]).unwrap() > 0.22);
    assert!(!contract("tool", "<tool_call>{}</tool_call>"));
    assert!(contract("json", r#"{"ok":true,"count":17}"#));
    let mut rows = [0.; 100];
    rows[0] = 1.;
    rows[1] = 0.5;
    assert_eq!(metrics(&mut rows).1, 0.5);
}
