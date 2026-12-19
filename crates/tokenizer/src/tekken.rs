use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::Value;
use std::sync::LazyLock;
const PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// Replace both lookaheads with linear scans. Numbers are grouped from the
// right, and a non-final whitespace run leaves its last character for the
// following match (which may consume it as a prefix).
pub(super) fn split(mut text: &str) -> Vec<usize> {
    static RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
            &PATTERN
                .replace(
                    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}",
                    r"(?P<number>\p{N}+)",
                )
                .replace(r"\s+(?!\S)|\s+", r"(?P<space>\s+)"),
        )
        .unwrap()
    });
    let mut lens = Vec::new();
    while !text.is_empty() {
        let caps = RE.captures(text).unwrap();
        let mut part = &caps[0];
        let mut n = part.chars().count();
        if caps.name("number").is_some() {
            lens.push((n - 1) % 3 + 1);
            lens.extend(std::iter::repeat_n(3, (n - 1) / 3));
        } else {
            if caps.name("space").is_some() && n > 1 && part.len() < text.len() {
                part = &part[..part.char_indices().next_back().unwrap().0];
                n -= 1;
            }
            lens.push(n);
        }
        text = &text[part.len()..];
    }
    lens
}

impl Tokenizer {
    pub(super) fn tekken_rank(&self, word: &str) -> Option<Token> {
        self.token_to_id
            .get(word)
            .copied()
            .filter(|&id| self.token_attr(id) & attr::NORMAL != 0)
    }
    pub fn from_tekken(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::tekken(&hf::read(path.as_ref(), 64 << 20)?)
    }
    fn tekken(doc: &Value) -> Result<Self, Error> {
        let cfg = &doc["config"];
        let invalid = || e("invalid Tekken vocabulary");
        if cfg["pattern"] != PATTERN {
            return Err(e("unsupported Tekken pattern"));
        }
        let count = |k: &str| {
            cfg[k]
                .as_u64()
                .filter(|&v| v <= 1 << 20)
                .map(|v| v as usize)
                .ok_or_else(invalid)
        };
        let total = count("default_vocab_size")?;
        let offset = count("default_num_special_tokens")?;
        let n = total
            .checked_sub(offset)
            .filter(|&n| n >= 256)
            .ok_or_else(invalid)?;
        let vocab = doc["vocab"].as_array().ok_or_else(invalid)?;
        let specials = doc["special_tokens"].as_array().ok_or_else(invalid)?;
        if vocab.len() < n || specials.len() > offset {
            return Err(invalid());
        }
        let mut tokens = Vec::with_capacity(total);
        let mut types = Vec::with_capacity(total);
        let mut md = HashMap::new();
        for i in 0..offset {
            let (s, control) = if let Some(t) = specials.get(i) {
                if t["rank"] != i {
                    return Err(invalid());
                }
                (
                    t["token_str"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .ok_or_else(invalid)?
                        .to_owned(),
                    t["is_control"].as_bool().ok_or_else(invalid)?,
                )
            } else {
                (format!("<SPECIAL_{i}>"), true)
            };
            let kind = match s.as_str() {
                "<s>" => Some("bos"),
                "</s>" => Some("eos"),
                "<unk>" => Some("unknown"),
                "<pad>" => Some("padding"),
                _ => None,
            };
            if let Some(key) = kind {
                md.insert(
                    format!("tokenizer.ggml.{key}_token_id"),
                    Meta::Int(i as i64),
                );
            }
            tokens.push(Meta::Str(s));
            types.push(Meta::Int(if control { 3 } else { 4 }));
        }
        let map = unicode::byte_to_cpt_table();
        for (i, t) in vocab.iter().take(n).enumerate() {
            let b = STANDARD
                .decode(t["token_bytes"].as_str().ok_or_else(invalid)?)
                .map_err(|_| invalid())?;
            if t["rank"] != i || b.is_empty() || (i < 256 && b != [i as u8]) {
                return Err(invalid());
            }
            tokens.push(Meta::Str(b.iter().map(|&x| map[x as usize]).collect()));
            types.push(Meta::Int(1));
        }
        for (key, value) in [
            ("model", Meta::Str("gpt2".into())),
            ("pre", Meta::Str("tekken-num3".into())),
            ("tokens", Meta::Array(tokens)),
            ("token_type", Meta::Array(types)),
        ] {
            md.insert(format!("tokenizer.ggml.{key}"), value);
        }
        let tok = Self::from_metadata(&md)?;
        if tok.token_to_id.len() != total {
            return Err(invalid());
        }
        Ok(tok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn fixture() -> Value {
        let vocab: Vec<_> = (0..=255u8)
            .map(|b| vec![b])
            .chain(
                ["12", "123", "345", "67", "456", "1234", "ab", "abc"]
                    .map(|s| s.as_bytes().to_vec()),
            )
            .enumerate()
            .map(|(rank, b)| json!({"rank":rank,"token_bytes":STANDARD.encode(b)}))
            .collect();
        json!({"config":{"pattern":PATTERN,"default_vocab_size":vocab.len()+4,"default_num_special_tokens":4},"vocab":vocab,"special_tokens":[{"rank":0,"token_str":"<s>","is_control":true},{"rank":1,"token_str":"</s>","is_control":true},{"rank":2,"token_str":"[INST]","is_control":true}]})
    }
    #[test]
    fn tekken_only_directory() {
        let dir = std::env::temp_dir().join(format!("oxe-tekken-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("tekken.json"), fixture().to_string()).unwrap();
        let result = Tokenizer::from_gguf(&dir);
        std::fs::remove_dir_all(dir).unwrap();
        let t = result.unwrap();
        assert_eq!(t.encode("[INST]abc", false, true), [2, 267]);
        assert_eq!(t.decode(&[2, 267], true), "[INST]abc");
    }

    #[test]
    fn num3_and_bytes() {
        let t = Tokenizer::tekken(&fixture()).unwrap();
        assert_eq!(t.encode("12345", false, false), [260, 262]);
        assert_eq!(t.encode("123456", false, false), [261, 264]);
        assert_eq!(t.encode("abcx", false, false), [267, 124]);
        assert_eq!(t.encode("[INST]</s>", true, true), [0, 2, 1]);
        assert_ne!(t.encode("[INST]", false, false), [2]);
        for s in [
            "Hello   World",
            "Åø 中 👨‍💻 e\u{301}",
            "fn foo(x:i32){\n  x+1234567\n}",
            "[INST]hi</s>",
        ] {
            assert_eq!(t.decode(&t.encode(s, false, true), true), s);
        }
        assert_eq!(split("١٢٣٤٥٦٧"), [1, 3, 3]);
        assert_eq!(split("   CamelCase"), [2, 6, 4]);
    }
    #[test]
    fn gguf_ranks_and_specials() {
        let original = Tokenizer::tekken(&fixture()).unwrap();
        let md = HashMap::from([
            ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Meta::Str("tekken-num3".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Meta::Array(original.tokens.iter().cloned().map(Meta::Str).collect()),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                Meta::Array(
                    (0..original.n_vocab())
                        .map(|i| Meta::Int(if i < 4 { 3 } else { 1 }))
                        .collect(),
                ),
            ),
            ("tokenizer.ggml.merges".into(), Meta::Array(vec![])),
        ]);
        let t = Tokenizer::from_metadata(&md).unwrap();
        for s in ["[INST]12345", "abcx", "1234567", "a\nb 👋"] {
            let ids = t.encode(s, false, true);
            assert_eq!(ids, original.encode(s, false, true));
            assert_eq!(t.decode(&ids, true), s);
        }
    }
    #[test]
    fn malformed() {
        for (key, v) in [("rank", json!(7)), ("token_bytes", json!("!"))] {
            let mut d = fixture();
            d["vocab"][0][key] = v;
            assert!(Tokenizer::tekken(&d).is_err());
        }
        let mut d = fixture();
        d["config"]["pattern"] = json!(".*");
        assert!(Tokenizer::tekken(&d).is_err());
    }
}
