//! Read-only model survey and standalone tokenizer audit.
use nemoexp::{
    vocab_mask::{self, Class},
    xray::{self, Thresholds},
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    path::Path,
};
use tokenizer::{
    gguf_meta::{self, Meta},
    Tokenizer,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const HELP:&str="nemo_xray MODEL [--atlas path.json] [--purity 0.92] [--max-keep-mass 0.001] [--output xray_profile.json]
nemo_xray --vocab-only MODEL_OR_TOKENIZER
Atlas JSON maps category names to arrays of prompt strings.
Categories: en_everyday en_world no_general nordic_eu coding cjk arabic other_nonlatin";

fn read(path: &Path, max: u64) -> Result<Value> {
    let f = File::open(path)?;
    if f.metadata()?.len() > max {
        return Err("oversize JSON".into());
    }
    Ok(serde_json::from_reader(std::io::BufReader::new(
        f.take(max),
    ))?)
}
fn piece(text: &str, byte_level: bool, special: bool) -> Class {
    if byte_level && !special {
        if let Some(bytes) = text
            .chars()
            .map(tokenizer::unicode::cpt_to_byte)
            .collect::<Option<Vec<_>>>()
        {
            return vocab_mask::classify(&bytes, false);
        }
    }
    vocab_mask::classify(
        text.trim_start_matches("##").replace('▁', " ").as_bytes(),
        special,
    )
}
fn byte_level(node: &Value) -> bool {
    match node {
        Value::Array(a) => a.iter().any(byte_level),
        Value::Object(o) => node["type"] == "ByteLevel" || o.values().any(byte_level),
        _ => false,
    }
}
fn json_vocab(doc: &Value) -> Result<Vec<Class>> {
    let byte = byte_level(&doc["decoder"]) || byte_level(&doc["pre_tokenizer"]);
    let vocab = doc
        .pointer("/model/vocab")
        .or_else(|| doc.get("vocab"))
        .unwrap_or(doc);
    let mut ids = BTreeMap::new();
    if let Some(obj) = vocab.as_object() {
        for (text, id) in obj {
            let id = id.as_u64().ok_or("expected numeric vocabulary ID")?;
            if ids.insert(id, piece(text, byte, false)).is_some() {
                return Err("duplicate vocabulary ID".into());
            }
        }
    } else if let Some(list) = vocab.as_array() {
        for (i, entry) in list.iter().enumerate() {
            let text = entry
                .as_str()
                .or_else(|| entry[0].as_str())
                .ok_or("expected token string")?;
            ids.insert(i as u64, piece(text, byte, false));
        }
    } else {
        return Err("missing vocabulary".into());
    }
    for item in doc["added_tokens"].as_array().into_iter().flatten() {
        let id = item["id"].as_u64().ok_or("expected added ID")?;
        let text = item["content"].as_str().ok_or("expected added token")?;
        ids.insert(id, piece(text, false, item["special"] == true));
    }
    Ok(ids.into_values().collect())
}
fn audit(path: &Path) -> Result<Vec<Class>> {
    if path.ends_with("tekken.json") || path.is_dir() && path.join("tekken.json").is_file() {
        return Ok(vocab_mask::classes(&Tokenizer::from_gguf(path)?));
    }
    if path.is_dir() {
        return audit(&path.join("tokenizer.json"));
    }
    if path.extension().is_some_and(|e| e == "json") {
        return json_vocab(&read(path, 64 << 20)?);
    }
    let md = gguf_meta::read_metadata(path)?;
    if let Ok(tok) = Tokenizer::from_metadata(&md) {
        return Ok(vocab_mask::classes(&tok));
    }
    let tokens = md
        .get("tokenizer.ggml.tokens")
        .and_then(Meta::as_array)
        .ok_or("missing GGUF tokens")?;
    let types = md
        .get("tokenizer.ggml.token_type")
        .and_then(Meta::as_array)
        .unwrap_or_default();
    let byte = md.get("tokenizer.ggml.model").and_then(Meta::as_str) == Some("gpt2");
    tokens
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let special = matches!(types.get(i).and_then(Meta::as_i64), Some(2..=6));
            Ok(piece(
                t.as_str().ok_or("expected GGUF token string")?,
                byte,
                special,
            ))
        })
        .collect()
}
fn print_audit(classes: &[Class]) -> Result<()> {
    use Class::*;
    if classes.is_empty() {
        return Err("empty vocabulary".into());
    }
    println!("Vocabulary    {} IDs", classes.len());
    for class in [
        Ascii,
        Latin,
        Symbols,
        Special,
        Bytes,
        Mixed,
        Cjk,
        Arabic,
        Cyrillic,
        Indic,
        OtherNonLatin,
    ] {
        let n = classes.iter().filter(|&&c| c == class).count();
        println!(
            "{:16} {n:8} {:9.4}%",
            format!("{class:?}"),
            100. * n as f64 / classes.len() as f64
        );
    }
    let n = classes.iter().filter(|c| c.skip()).count();
    let tiles = classes
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|g| g.iter().all(|c| c.skip()))
        .count();
    println!(
        "Pure non-Latin {n} ({:.4}%), skippable complete tiles {tiles}/{}",
        100. * n as f64 / classes.len() as f64,
        classes.len() / 4
    );
    Ok(())
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut atlas = None;
    let mut out = String::from("xray_profile.json");
    let mut only = false;
    let mut t = Thresholds {
        purity: 0.92,
        max_keep_mass: 0.001,
    };
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or("missing option value");
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--atlas" => atlas = Some(value()?),
            "--output" => out = value()?,
            "--vocab-only" => only = true,
            "--purity" => t.purity = value()?.parse()?,
            "--max-keep-mass" => t.max_keep_mass = value()?.parse()?,
            "--model" if model.is_none() => model = Some(value()?),
            s if !s.starts_with('-') && model.is_none() => model = Some(arg),
            _ => return Err(HELP.into()),
        }
    }
    let path = Path::new(model.as_deref().ok_or(HELP)?);
    if only {
        return print_audit(&audit(path)?);
    }
    let tok = Tokenizer::from_gguf(path)?;
    print_audit(&vocab_mask::classes(&tok))?;
    let atlas = match atlas {
        Some(file) => serde_json::from_value(read(Path::new(&file), 1 << 20)?)?,
        None => xray::builtin(),
    };
    let out = Path::new(&out);
    if out.exists() {
        return Err("output already exists, choose a new --output".into());
    }
    let mut tmp = tempfile::NamedTempFile::new_in(
        out.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    let profile = xray::profile(path, &tok, atlas, t)?;
    let mut writer = std::io::BufWriter::new(&mut tmp);
    serde_json::to_writer(&mut writer, &profile)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    drop(writer);
    tmp.persist_noclobber(out)?;
    Ok(())
}

#[test]
fn json_ids_and_decoded_bytes() {
    let doc = serde_json::json!({"model":{"vocab":{"abc":0,"ä¸Ń":1,"<x>":2}},"decoder":{"type":"ByteLevel"},
        "added_tokens":[{"id":2,"content":"中文","special":true}]});
    assert_eq!(
        json_vocab(&doc).unwrap(),
        [Class::Ascii, Class::Cjk, Class::Special]
    );
}
