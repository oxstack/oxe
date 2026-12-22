//! Native text-only Qwen4 tiktoken ranks. Never import checkpoint Python.
use crate::fitq_model::invalid;
use base64::{engine::general_purpose::STANDARD, Engine};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{Error, Read, Result},
    path::Path,
};
use tokenizer::{gguf_meta::Meta, Tokenizer};

pub const CHAT: &str = r#"{%- if tools -%}{{ raise_exception('FITQ text chat does not support tools') }}{%- endif -%}
{%- if reasoning_effort is defined and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{{ raise_exception('unsupported reasoning effort') }}{%- endif -%}
{%- set effort = reasoning_effort|default('high') if enable_thinking|default(true) else 'off' -%}
{{- '<|im_start|>system\nReasoning effort is set to ' ~ effort ~ '.<|im_end|>\n' -}}
{%- for m in messages -%}
{%- if m.role not in ('system','assistant','user') or m.tool_calls or m.content is not string -%}{{ raise_exception('expected a text message') }}{%- endif -%}
{{- '<|im_start|>' ~ m.role ~ '\n' -}}
{%- if m.role == 'assistant' -%}{{- '<think>' ~ (m.reasoning_content|default('', true)|trim) ~ '</think>' ~ (m.content|trim) -}}{%- else -%}{{- m.content -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}"#;

fn read(path: &Path, max: u64) -> Result<String> {
    let mut data = String::new();
    File::open(path)?.take(max + 1).read_to_string(&mut data)?;
    if data.len() as u64 > max {
        return Err(invalid());
    }
    Ok(data)
}
pub fn load(dir: &Path) -> Result<Tokenizer> {
    const N: usize = 248320;
    let ranks = read(&dir.join("tiktoken.model"), 8 << 20)?;
    let cfg: serde_json::Value =
        serde_json::from_str(&read(&dir.join("tokenizer_config.json"), 1 << 20)?)?;
    let map = tokenizer::unicode::byte_to_cpt_table();
    let mut tokens = Vec::with_capacity(N);
    let mut seen = HashSet::with_capacity(N);
    let mut merges = Vec::new();
    for (i, line) in ranks.lines().enumerate() {
        let (b, id) = line.split_once(' ').ok_or_else(invalid)?;
        if i >= 248044 || id.parse::<usize>().ok() != Some(i) || b.len() > 1024 {
            return Err(invalid());
        }
        let bytes = STANDARD.decode(b).map_err(Error::other)?;
        let word: String = bytes.iter().map(|&b| map[b as usize]).collect();
        // tiktoken scores a pair by the concatenated byte string's rank.
        // Preserve rank order across all valid splits of that string.
        for (j, _) in word.char_indices().skip(1) {
            let (l, r) = word.split_at(j);
            if seen.contains(l) && seen.contains(r) {
                if merges.len() >= 2_000_000 {
                    return Err(invalid());
                }
                merges.push(Meta::Str(format!("{l} {r}")));
            }
        }
        if word.is_empty() || !seen.insert(word.clone()) {
            return Err(invalid());
        }
        tokens.push(Meta::Str(word));
    }
    if tokens.len() != 248044 || map.iter().any(|c| !seen.contains(&c.to_string())) {
        return Err(invalid());
    }
    let mut types = vec![Meta::Int(1); tokens.len()];
    tokens.resize(N, Meta::Str(String::new()));
    types.resize(N, Meta::Int(5));
    for (id, v) in cfg["added_tokens_decoder"]
        .as_object()
        .ok_or_else(invalid)?
    {
        let i = id
            .parse::<usize>()
            .ok()
            .filter(|i| (248044..N).contains(i))
            .ok_or_else(invalid)?;
        let word = v["content"]
            .as_str()
            .filter(|x| !x.is_empty() && x.len() <= 256)
            .ok_or_else(invalid)?;
        if !seen.insert(word.to_owned()) || types[i].as_i64() != Some(5) {
            return Err(invalid());
        }
        tokens[i] = Meta::Str(word.into());
        types[i] = Meta::Int(3);
    }
    for (id, s) in [
        (248044, "<|endoftext|>"),
        (248045, "<|im_start|>"),
        (248046, "<|im_end|>"),
        (248068, "<think>"),
        (248069, "</think>"),
    ] {
        if tokens[id].as_str() != Some(s) {
            return Err(invalid());
        }
    }
    drop(seen);
    let md = HashMap::from([
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::Str("qwen4".into())),
        ("tokenizer.ggml.tokens".into(), Meta::Array(tokens)),
        ("tokenizer.ggml.token_type".into(), Meta::Array(types)),
        ("tokenizer.ggml.merges".into(), Meta::Array(merges)),
        ("tokenizer.ggml.bos_token_id".into(), Meta::Int(248044)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::Int(248044)),
        ("tokenizer.ggml.eot_token_id".into(), Meta::Int(248046)),
        ("tokenizer.ggml.padding_token_id".into(), Meta::Int(248044)),
        ("tokenizer.chat_template".into(), Meta::Str(CHAT.into())),
    ]);
    Tokenizer::from_metadata(&md).map_err(Error::other)
}
