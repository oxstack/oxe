use super::{e, Error, Meta, Tokenizer};
use serde_json::Value;
use std::{collections::HashMap, io::Read, path::Path};
pub(super) fn read(path: &Path, max: u64) -> Result<Value, Error> {
    let f = std::fs::File::open(path).map_err(|x| e(x.to_string()))?;
    if f.metadata().map_err(|x| e(x.to_string()))?.len() > max {
        return Err(e("oversize tokenizer metadata"));
    }
    serde_json::from_reader(std::io::BufReader::new(f.take(max))).map_err(|x| e(x.to_string()))
}
// Match complete expressions. A digit quantifier alone says nothing about
// contractions, combining marks, punctuation or whitespace boundaries.
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn pre_tokenizer(pre: &Value, spm: bool) -> Result<&'static str, Error> {
    let unsupported = || e("unsupported HF pre-tokenizer configuration");
    if pre.is_null() {
        return if spm {
            Ok("default")
        } else {
            Err(e("missing byte-level pre-tokenizer"))
        };
    }
    let stages = if pre["type"] == "Sequence" {
        pre["pretokenizers"]
            .as_array()
            .ok_or_else(unsupported)?
            .as_slice()
    } else {
        std::slice::from_ref(pre)
    };
    if spm {
        return Err(unsupported());
    }
    let (byte, stages) = stages.split_last().ok_or_else(unsupported)?;
    if byte["type"] != "ByteLevel"
        || byte["use_regex"] != false
        || byte["add_prefix_space"] != false
    {
        return Err(unsupported());
    }
    let single = |v: &Value| v["type"] == "Digits" && v["individual_digits"] == true;
    let (split, digits) = match stages {
        [split] => (split, false),
        [a, b] if single(a) => (b, true),
        [a, b] if single(b) => (a, true),
        _ => return Err(unsupported()),
    };
    if split["type"] != "Split" || split["behavior"] != "Isolated" || split["invert"] != false {
        return Err(unsupported());
    }
    match split["pattern"]["Regex"].as_str() {
        Some(LLAMA3) if !digits => Ok("llama3"),
        Some(LLAMA3 | QWEN2) => Ok("qwen2"),
        Some(QWEN35) => Ok("qwen35"),
        _ => Err(unsupported()),
    }
}

impl Tokenizer {
    pub fn from_hf(dir: &Path) -> Result<Self, Error> {
        if dir.join("tekken.json").is_file() {
            return Self::from_tekken(dir.join("tekken.json"));
        }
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
            Meta::Str(pre_tokenizer(&tok["pre_tokenizer"], spm)?.into()),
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

#[test]
fn checkpoint_controls_digit_groups() {
    use serde_json::json;
    use std::fs;
    let dir = std::env::temp_dir().join(format!("oxe-hf-digits-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{"model_type":"llama","vocab_size":5}"#,
    )
    .unwrap();
    let split = |pattern: &str| json!({"type":"Split","pattern":{"Regex":pattern},"behavior":"Isolated","invert":false});
    let byte = json!({"type":"ByteLevel","add_prefix_space":false,"use_regex":false});
    let load = |stages: Value| {
        let tok = json!({
            "pre_tokenizer":{"type":"Sequence","pretokenizers":stages},
            "model":{"type":"BPE","vocab":{"1":0,"2":1,"3":2,"12":3,"123":4},"merges":[["1","2"],["12","3"]]}
        });
        fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
        Tokenizer::from_hf(&dir)
    };
    let llama = load(json!([split(LLAMA3), byte])).unwrap();
    assert_eq!(llama.encode("123123", false, false), [4, 4]);
    for stages in [
        json!([split(QWEN2), byte]),
        json!([split(QWEN35), byte]),
        json!([split(LLAMA3),{"type":"Digits","individual_digits":true},byte]),
    ] {
        assert_eq!(load(stages).unwrap().encode("123", false, false), [0, 1, 2]);
    }
    assert!(load(json!([split(r"foo|\p{N}{1,3}"), byte])).is_err());
    assert!(load(json!([split(LLAMA3),{"type":"Whitespace"},byte])).is_err());
    assert!(load(json!([{"type":"ByteLevel","use_regex":true}])).is_err());
    fs::remove_dir_all(dir).unwrap();
}
