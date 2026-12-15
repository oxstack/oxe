use super::{e, Error, Meta, Tokenizer};
use serde_json::Value;
use std::{collections::HashMap, io::Read, path::Path};
fn read(path: &Path, max: u64) -> Result<Value, Error> {
    let f = std::fs::File::open(path).map_err(|x| e(x.to_string()))?;
    if f.metadata().map_err(|x| e(x.to_string()))?.len() > max {
        return Err(e("oversize tokenizer metadata"));
    }
    serde_json::from_reader(std::io::BufReader::new(f.take(max))).map_err(|x| e(x.to_string()))
}
impl Tokenizer {
    pub fn from_hf(dir: &Path) -> Result<Self, Error> {
        let cfg = read(&dir.join("config.json"), 1 << 20)?;
        let cfg = cfg.get("text_config").unwrap_or(&cfg);
        let n = cfg["vocab_size"]
            .as_u64()
            .filter(|v| (1..=1048576).contains(v))
            .ok_or_else(|| e("invalid vocab_size"))? as usize;
        let tok = read(&dir.join("tokenizer.json"), 64 << 20)?;
        let model = &tok["model"];
        let vocab = model["vocab"]
            .as_object()
            .filter(|_| model["type"] == "BPE")
            .ok_or_else(|| e("expected HF BPE"))?;
        let spm = vocab.contains_key("▁") && !vocab.contains_key("Ġ");
        let mut tokens = vec![Meta::Str(String::new()); n];
        let mut types = vec![Meta::Int(5); n];
        let id = |v: &Value| {
            v.as_u64()
                .filter(|&i| i < n as u64)
                .map(|i| i as usize)
                .ok_or_else(|| e("invalid tokenizer id"))
        };
        for (s, v) in vocab {
            let i = id(v)?;
            if types[i] != Meta::Int(5) {
                return Err(e("duplicate token id"));
            }
            tokens[i] = Meta::Str(s.clone());
            types[i] = Meta::Int(if spm && s.starts_with("<0x") && s.len() == 6 {
                6
            } else {
                1
            });
        }
        for t in tok["added_tokens"].as_array().into_iter().flatten() {
            let i = id(&t["id"])?;
            tokens[i] = Meta::Str(
                t["content"]
                    .as_str()
                    .ok_or_else(|| e("invalid added token"))?
                    .into(),
            );
            types[i] = Meta::Int(if t["special"] == true { 3 } else { 4 });
        }
        let mut md = HashMap::new();
        let mut set = |key: &str, val| {
            md.insert(format!("tokenizer.ggml.{key}"), val);
        };
        set(
            "model",
            Meta::Str(if spm { "llama" } else { "gpt2" }.into()),
        );
        set(
            "pre",
            Meta::Str(
                if cfg["model_type"] == "llama" {
                    "qwen35"
                } else {
                    "qwen2"
                }
                .into(),
            ),
        );
        let mut merges = vec![];
        let mut scores = vec![Meta::Float(-1e9); if spm { n } else { 0 }];
        for (rank, m) in model["merges"]
            .as_array()
            .ok_or_else(|| e("missing merges"))?
            .iter()
            .enumerate()
        {
            let (a, b) = if let Some(s) = m.as_str() {
                s.split_once(' ').ok_or_else(|| e("invalid merge"))?
            } else {
                (
                    m[0].as_str().ok_or_else(|| e("invalid merge"))?,
                    m[1].as_str().ok_or_else(|| e("invalid merge"))?,
                )
            };
            if spm {
                if let Some(v) = vocab.get(&format!("{a}{b}")) {
                    scores[id(v)?] = Meta::Float(-(rank as f64));
                }
            } else {
                merges.push(Meta::Str(format!("{a} {b}")));
            }
        }
        set("merges", Meta::Array(merges));
        set("scores", Meta::Array(scores));
        set("tokens", Meta::Array(tokens));
        set("token_type", Meta::Array(types));
        for (k, key) in [
            ("bos_token_id", "bos_token_id"),
            ("eos_token_id", "eos_token_id"),
            ("pad_token_id", "padding_token_id"),
        ] {
            let v = &cfg[k];
            if !v.is_null() {
                set(
                    key,
                    Meta::UInt(id(if v.is_array() { &v[0] } else { v })? as u64),
                );
            }
        }
        let path = dir.join("tokenizer_config.json");
        let options = if path.is_file() {
            read(&path, 16 << 20)?
        } else {
            Value::Null
        };
        for key in ["add_bos_token", "add_eos_token", "add_space_prefix"] {
            if let Some(v) = options[key].as_bool() {
                set(key, Meta::Bool(v));
            }
        }
        let template = dir.join("chat_template.jinja");
        if template.is_file() {
            let mut src = String::new();
            std::fs::File::open(template)
                .and_then(|f| f.take((1 << 20) + 1).read_to_string(&mut src))
                .map_err(|x| e(x.to_string()))?;
            if src.len() > 1 << 20 {
                return Err(e("oversize chat template"));
            }
            md.insert("tokenizer.chat_template".into(), Meta::Str(src));
        } else if let Some(src) = options["chat_template"].as_str() {
            md.insert("tokenizer.chat_template".into(), Meta::Str(src.into()));
        }
        let mut t = Self::from_metadata(&md)?;
        for v in cfg["eos_token_id"].as_array().into_iter().flatten() {
            let token = id(v)? as u32;
            if !t.eog.contains(&token) {
                t.eog.push(token);
            }
        }
        t.eog.sort_unstable();
        Ok(t)
    }
}
