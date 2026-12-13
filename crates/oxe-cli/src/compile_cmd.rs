//! Offline compiler. The experimental action can only emit a census.
use gguf::oxe2::{Archive, Source};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Read},
    path::Path,
};

const HELP: &str = "oxe compile [--strict] [--dense] MODEL.gguf --out MODEL.oxe2
oxe compile --verify MODEL.oxe2 [--out RESTORED.gguf]
oxe compile MODEL.gguf --prune-report TRACE.json|TRACE.csv --out REPORT.json
Use --dense for v2 serving. Keep MODEL.gguf next to MODEL.oxe2.
Outputs must be new files. See docs/OXE2.md for trace schema and qualification.";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn run(args: &[String]) {
    if let Err(e) = command(args) {
        super::die(&e.to_string());
    }
}

fn command(args: &[String]) -> Result<()> {
    if args == ["--help"] {
        println!("{HELP}");
        return Ok(());
    }
    let mut input = None;
    let mut output = None;
    let mut trace = None;
    let mut mode = None;
    let mut dense = false;
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        match arg {
            "--strict" | "--verify" | "--prune-report" if mode.is_none() => {
                mode = Some(arg);
                if arg == "--prune-report" {
                    trace = Some(args.next().ok_or(HELP)?);
                }
            }
            "--dense" if !dense => dense = true,
            "--out" if output.is_none() => output = Some(Path::new(args.next().ok_or(HELP)?)),
            _ if !arg.starts_with('-') && input.is_none() => input = Some(arg),
            _ => return Err(HELP.into()),
        }
    }
    let input = input.ok_or(HELP)?;
    if dense && matches!(mode, Some("--verify" | "--prune-report")) {
        return Err(HELP.into());
    }
    if mode == Some("--verify") {
        let archive = Archive::open(input)?;
        if let Some(path) = output {
            publish(path, |file, _| {
                archive.reconstruct(BufWriter::new(file))?;
                Ok(())
            })?;
        }
        println!("verified {:?}", archive.stats());
        return Ok(());
    }
    let path = output.ok_or(HELP)?;
    let source = Source::open(input)?;
    if let Some(trace) = trace {
        if !path.extension().is_some_and(|e| e == "json") {
            return Err("report must end in .json".into());
        }
        let report = census(&source, trace)?;
        publish(path, |file, _| {
            serde_json::to_writer_pretty(file, &report)?;
            Ok(())
        })?;
        println!("Experimental census only. Qual Board signoff required for a separately versioned oxstack model.");
    } else {
        publish(path, |file, tmp| {
            if dense {
                source.compile_dense(BufWriter::new(file))?;
            } else {
                source.compile(BufWriter::new(file))?;
            }
            let archive = Archive::open(tmp)?;
            if archive.source_sha256() != source.digest() {
                return Err("source changed".into());
            }
            println!("verified {:?}", archive.stats());
            Ok(())
        })?;
    }
    Ok(())
}

// Publish a verified sibling atomically without clobbering any existing model.
fn publish(path: &Path, build: impl FnOnce(&File, &Path) -> Result<()>) -> Result<()> {
    let tmp = path.with_file_name(format!(".oxe2-{}.tmp", std::process::id()));
    let file = File::create_new(&tmp)?;
    let result = (|| {
        build(&file, &tmp)?;
        file.sync_all()?;
        fs::hard_link(&tmp, path)?;
        Ok(())
    })();
    fs::remove_file(tmp)?;
    result
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Route {
    layer: u32,
    expert: u32,
}

fn census(source: &Source, path: &str) -> Result<serde_json::Value> {
    let mut layers = BTreeMap::new();
    let mut total = 0;
    for t in &source.header().tensors {
        let Some(name) = t.name.strip_prefix("blk.") else {
            continue;
        };
        let Some((layer, kind)) = name.split_once('.') else {
            continue;
        };
        if !matches!(
            kind,
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
        ) {
            continue;
        }
        let layer = layer.parse::<u32>()?;
        let [_, _, count] = t.shape[..] else {
            return Err("expected rank-3 expert tensor".into());
        };
        if count > 65536 {
            return Err("expert dimension exceeds census limit".into());
        }
        let count = count as usize;
        let hits = layers.entry(layer).or_insert_with(|| {
            total += count;
            vec![0u64; count]
        });
        if hits.len() != count || total > 262144 {
            return Err("inconsistent or excessive expert geometry".into());
        }
    }
    if layers.is_empty() {
        return Err("no expert layers".into());
    }
    let mut data = Vec::new();
    const MAX: usize = 8 << 20;
    File::open(path)?
        .take(MAX as u64 + 1)
        .read_to_end(&mut data)?;
    if data.len() > MAX {
        return Err("trace exceeds 8 MiB".into());
    }
    let mut record = |Route { layer, expert }: Route| -> Result<()> {
        let n = layers
            .get_mut(&layer)
            .and_then(|v| v.get_mut(expert as usize))
            .ok_or("route outside model")?;
        *n += 1;
        Ok(())
    };
    if path.ends_with(".json") {
        for event in serde_json::from_slice::<Vec<Route>>(&data)? {
            record(event)?;
        }
    } else if path.ends_with(".csv") {
        let mut lines = std::str::from_utf8(&data)?.lines();
        if lines.next() != Some("layer,expert") {
            return Err("expected layer,expert".into());
        }
        for line in lines {
            let (l, e) = line.split_once(',').ok_or("bad CSV route")?;
            record(Route {
                layer: l.parse()?,
                expert: e.parse()?,
            })?;
        }
    } else {
        return Err("expected JSON or CSV trace".into());
    }
    let mut report = Vec::new();
    for (layer, hits) in layers {
        if hits.iter().all(|n| *n == 0) {
            return Err(format!("no trace coverage for layer {layer}").into());
        }
        let never: Vec<_> = hits
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (n == 0).then_some(i))
            .collect();
        report.push(json!({"layer":layer,"counts":hits,"never_routed_in_trace":never}));
    }
    let digest = source
        .digest()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    Ok(
        json!({"profile":"oxstack.experimental.census.v1","source_sha256":digest,
        "trace_sha256":format!("{:x}",Sha256::digest(&data)),"layers":report,
        "qual_board_signoff":null,"pruning_authorized":false,"requires_separate_model_version":true}),
    )
}
