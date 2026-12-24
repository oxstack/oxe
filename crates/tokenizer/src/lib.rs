//! Byte-level BPE tokenizer read from GGUF `tokenizer.ggml.*`, a port of llama.cpp's
//! `llama_vocab` BPE path (`src/llama-vocab.cpp`, `src/unicode.cpp`) for the
//! `gpt2` tokenizer model with the `qwen2` / `qwen35` pre-tokenizers.
//!
//! Encode and decode are meant to be identical to `llama_tokenize` /
//! `llama_detokenize` (and `common_token_to_piece`), including special-token
//! partitioning (`parse_special`), `add_special` (BOS/EOS per GGUF flags), byte
//! fallback and the token attribute rules.

pub mod gguf_meta;
mod hf;
pub mod latin;
pub mod locks;
mod tekken;
pub mod unicode;
#[allow(clippy::all)]
mod unicode_data;

use gguf_meta::Meta;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

pub type Token = u32;

/// llama_token_attr bits.
pub mod attr {
    pub const UNDEFINED: u32 = 0;
    pub const UNKNOWN: u32 = 1 << 0;
    pub const UNUSED: u32 = 1 << 1;
    pub const NORMAL: u32 = 1 << 2;
    pub const CONTROL: u32 = 1 << 3;
    pub const USER_DEFINED: u32 = 1 << 4;
    pub const BYTE: u32 = 1 << 5;
    pub const NORMALIZED: u32 = 1 << 6;
    pub const LSTRIP: u32 = 1 << 7;
    pub const RSTRIP: u32 = 1 << 8;
    pub const SINGLE_WORD: u32 = 1 << 9;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreType {
    TekkenNum3,
    Qwen2,
    Qwen35,
    Qwen4,
    MiniCpm5,
    Llama3,
    /// SentencePiece BPE (`tokenizer.ggml.model = "llama"`, e.g. Nanbeige).
    Spm,
}

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
fn e(s: impl Into<String>) -> Error {
    Error(s.into())
}

struct Piece {
    id: Token,
    bytes: Box<[u8]>,
}

pub struct Tokenizer {
    heal_index: std::sync::OnceLock<Vec<Piece>>,
    pre: PreType,
    tokens: Vec<String>,
    attrs: Vec<u32>,
    token_to_id: HashMap<String, Token>,
    /// merge rank keyed by (left id, right id); merges whose halves are not tokens
    /// fall back to `ranks_str`.
    ranks: HashMap<(Token, Token), u32>,
    ranks_str: HashMap<(String, String), u32>,
    /// SentencePiece token scores (populated for `PreType::Spm`, empty for gpt2/BPE).
    scores: Vec<f32>,
    /// Prepend `▁` (U+2581) on first text fragment (`tokenizer.ggml.add_space_prefix`, SPM only).
    add_space_prefix: bool,
    unk: Option<Token>,
    /// special tokens for partitioning, longest text first.
    special_cache: Vec<Token>,
    /// single-pass special-token index (all specials: parse_special = true)
    special_idx_all: SpecialIndex,
    /// single-pass special-token index (user-defined only: parse_special = false)
    special_idx_user: SpecialIndex,
    /// precomputed token ID for each single byte-encoded char (`u32::MAX` if absent)
    byte_tok_id: [u32; 256],
    pub bos: Option<Token>,
    pub eos: Option<Token>,
    pub eot: Option<Token>,
    pub pad: Option<Token>,
    pub add_bos: bool,
    pub add_eos: bool,
    eog: Vec<Token>,
    /// the raw `tokenizer.chat_template`, if any
    pub chat_template: Option<String>,
    /// sha256-free identity: hash of tokens+merges+template, for cache keys
    pub fingerprint: u64,
}

const EOT_NAMES: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "<｜end▁of▁sentence｜>",
    "<end_of_utterance>",
];
const EOG_NAMES: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
    "<|ifm|im_end|>",
];

fn fnv(h: &mut u64, b: &[u8]) {
    for &x in b {
        *h ^= x as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
    *h ^= 0xff;
    *h = h.wrapping_mul(0x100000001b3);
}

impl Tokenizer {
    /// Load from a GGUF file (reads only the metadata section).
    pub fn from_gguf(path: impl AsRef<Path>) -> Result<Tokenizer, Error> {
        if path.as_ref().is_dir() {
            return Self::from_hf(path.as_ref());
        }
        if path.as_ref().ends_with("tekken.json") {
            return Self::from_tekken(path);
        }
        let md = gguf_meta::read_metadata(path).map_err(|x| e(x.to_string()))?;
        Self::from_metadata(&md)
    }

    pub fn from_metadata(md: &HashMap<String, Meta>) -> Result<Tokenizer, Error> {
        let model = md
            .get("tokenizer.ggml.model")
            .and_then(Meta::as_str)
            .unwrap_or("");
        let pre = if model == "llama" {
            PreType::Spm
        } else if model == "gpt2" {
            match md
                .get("tokenizer.ggml.pre")
                .and_then(Meta::as_str)
                .unwrap_or("")
            {
                "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" => PreType::Qwen2,
                "tekken-num3" => PreType::TekkenNum3,
                "qwen35" => PreType::Qwen35,
                "qwen4" => PreType::Qwen4,
                "llama-bpe" | "llama3" => PreType::Llama3,
                "minicpm5" => PreType::MiniCpm5,
                p => {
                    return Err(e(format!(
                        "unsupported pre-tokenizer '{p}' (expected llama-bpe/llama3/qwen2/qwen35/qwen4/minicpm5/tekken-num3)"
                    )))
                }
            }
        } else {
            return Err(e(format!(
                "unsupported tokenizer model '{model}' (only gpt2/BPE or llama/SPM)"
            )));
        };
        let toks = md
            .get("tokenizer.ggml.tokens")
            .and_then(Meta::as_array)
            .ok_or_else(|| e("missing tokens"))?;
        let mut fp = 0xcbf29ce484222325u64;
        if pre == PreType::TekkenNum3 {
            fnv(&mut fp, b"tekken-num3");
        } else if pre == PreType::Qwen4 {
            fnv(&mut fp, b"qwen4-ignore-merges");
        } else if pre == PreType::Llama3 {
            fnv(&mut fp, b"llama3-ignore-merges");
        } else if pre == PreType::MiniCpm5 {
            fnv(&mut fp, b"minicpm5-ignore-merges");
        } else if pre == PreType::Spm {
            fnv(&mut fp, b"llama-spm");
        }
        let mut tokens = Vec::with_capacity(toks.len());
        for (i, t) in toks.iter().enumerate() {
            let mut s = t
                .as_str()
                .ok_or_else(|| e("token not a string"))?
                .to_string();
            if s.is_empty() {
                s = format!("[EMPTY_{i}]");
            }
            fnv(&mut fp, s.as_bytes());
            tokens.push(s);
        }
        let n = tokens.len();
        let types: Vec<i64> = match md.get("tokenizer.ggml.token_type").and_then(Meta::as_array) {
            Some(a) => a.iter().map(|v| v.as_i64().unwrap_or(0)).collect(),
            None => vec![1; n],
        };
        let mut attrs: Vec<u32> = types
            .iter()
            .map(|t| match t {
                2 => attr::UNKNOWN,
                5 => attr::UNUSED,
                1 => attr::NORMAL,
                3 => attr::CONTROL,
                4 => attr::USER_DEFINED,
                6 => attr::BYTE,
                _ => attr::UNDEFINED,
            })
            .collect();
        attrs.resize(n, attr::NORMAL);

        let mut token_to_id = HashMap::with_capacity(n);
        for (i, s) in tokens.iter().enumerate() {
            // later duplicates win, like `token_to_id[word] = i`
            token_to_id.insert(s.clone(), i as Token);
        }

        let mut ranks = HashMap::new();
        let mut ranks_str = HashMap::new();
        let mut scores = Vec::new();
        let add_space_prefix = if pre == PreType::Spm {
            if let Some(sc) = md.get("tokenizer.ggml.scores").and_then(Meta::as_array) {
                scores.reserve(n);
                for v in sc.iter().take(n) {
                    let f = v.as_f64().unwrap_or(0.0) as f32;
                    fnv(&mut fp, &f.to_le_bytes());
                    scores.push(f);
                }
                scores.resize(n, 0.0);
            } else {
                scores.resize(n, 0.0);
            }
            md.get("tokenizer.ggml.add_space_prefix")
                .and_then(|v| v.as_bool().or_else(|| v.as_i64().map(|x| x != 0)))
                .unwrap_or(true)
        } else {
            if pre == PreType::TekkenNum3 {
                // Tekken ranks the concatenated byte string directly by token ID.
                for a in &attrs {
                    fnv(&mut fp, &a.to_le_bytes());
                }
            } else if let Some(merges) = md.get("tokenizer.ggml.merges").and_then(Meta::as_array) {
                ranks.reserve(merges.len());
                for (i, m) in merges.iter().enumerate() {
                    let w = m.as_str().unwrap_or("");
                    fnv(&mut fp, w.as_bytes());
                    // strchr(word + 1, ' ')
                    let (a, b) = match w.as_bytes().iter().skip(1).position(|&c| c == b' ') {
                        Some(p) => (&w[..p + 1], &w[p + 2..]),
                        None => ("", ""),
                    };
                    match (token_to_id.get(a), token_to_id.get(b)) {
                        (Some(&x), Some(&y)) => {
                            ranks.entry((x, y)).or_insert(i as u32);
                        }
                        _ => {
                            ranks_str
                                .entry((a.to_string(), b.to_string()))
                                .or_insert(i as u32);
                        }
                    }
                }
            } else {
                return Err(e("cannot find tokenizer merges in model file"));
            }
            false
        };

        let id = |k: &str| {
            md.get(k)
                .and_then(Meta::as_i64)
                .filter(|&v| v >= 0 && (v as usize) < n)
                .map(|v| v as Token)
        };
        let bos = id("tokenizer.ggml.bos_token_id");
        let eos = id("tokenizer.ggml.eos_token_id");
        let pad = id("tokenizer.ggml.padding_token_id");
        let unk = id("tokenizer.ggml.unknown_token_id");
        let mut eot = id("tokenizer.ggml.eot_token_id");
        let add_bos = md
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool().or_else(|| v.as_i64().map(|x| x != 0)))
            .unwrap_or(matches!(pre, PreType::Llama3 | PreType::TekkenNum3));
        let add_eos = md
            .get("tokenizer.ggml.add_eos_token")
            .and_then(|v| v.as_bool().or_else(|| v.as_i64().map(|x| x != 0)))
            .unwrap_or(false);

        // auto-detect EOT by text (first match in hash order in llama.cpp; we pick the
        // lowest id among matches, which is what single-match vocabs give anyway)
        if eot.is_none() {
            eot = EOT_NAMES
                .iter()
                .filter_map(|t| token_to_id.get(*t).copied())
                .min();
            if let Some(t) = eot {
                attrs[t as usize] |= attr::CONTROL;
            }
        }
        // "unused" control tokens
        for (s, &t) in token_to_id.iter() {
            let a = &mut attrs[t as usize];
            if *a & attr::CONTROL != 0 && *a & attr::UNUSED == 0 && s.contains("unused") {
                *a |= attr::UNUSED;
            }
        }
        let mut eog: Vec<Token> = Vec::new();
        for name in EOG_NAMES {
            if let Some(&t) = token_to_id.get(*name) {
                eog.push(t);
                attrs[t as usize] |= attr::CONTROL;
            }
        }
        for name in ["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"] {
            if let Some(&t) = token_to_id.get(name) {
                attrs[t as usize] = attr::USER_DEFINED;
            }
        }
        for t in [eos, eot].into_iter().flatten() {
            if !eog.contains(&t) {
                eog.push(t);
            }
        }
        eog.sort_unstable();
        eog.dedup();

        let mut special_cache: Vec<Token> = (0..n as Token)
            .filter(|&t| {
                attrs[t as usize] & (attr::CONTROL | attr::USER_DEFINED | attr::UNKNOWN) != 0
            })
            .collect();
        special_cache.sort_by(|&a, &b| {
            tokens[b as usize]
                .len()
                .cmp(&tokens[a as usize].len())
                .then(a.cmp(&b))
        });

        let special_idx_all = SpecialIndex::build(&tokens, &attrs, &special_cache, true);
        let special_idx_user = SpecialIndex::build(&tokens, &attrs, &special_cache, false);
        let bmap = unicode::byte_to_cpt_table();
        let mut byte_tok_id = [u32::MAX; 256];
        let mut utf8_buf = [0u8; 4];
        for (b, slot) in byte_tok_id.iter_mut().enumerate() {
            let s = bmap[b].encode_utf8(&mut utf8_buf);
            if let Some(&id) = token_to_id.get(s) {
                *slot = id;
            }
        }

        let chat_template = md
            .get("tokenizer.chat_template")
            .and_then(Meta::as_str)
            .map(str::to_string);
        if let Some(t) = &chat_template {
            fnv(&mut fp, t.as_bytes());
        }

        Ok(Tokenizer {
            heal_index: Default::default(),
            pre,
            tokens,
            attrs,
            token_to_id,
            ranks,
            ranks_str,
            scores,
            add_space_prefix,
            unk,
            special_cache,
            special_idx_all,
            special_idx_user,
            byte_tok_id,
            bos,
            eos,
            eot,
            pad,
            add_bos,
            add_eos,
            eog,
            chat_template,
            fingerprint: fp,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }
    pub fn pre_type(&self) -> PreType {
        self.pre
    }
    pub fn token_text(&self, t: Token) -> Option<&str> {
        self.tokens.get(t as usize).map(String::as_str)
    }
    pub fn token_attr(&self, t: Token) -> u32 {
        self.attrs
            .get(t as usize)
            .copied()
            .unwrap_or(attr::UNDEFINED)
    }
    pub fn token_id(&self, text: &str) -> Option<Token> {
        self.token_to_id.get(text).copied()
    }
    pub fn is_eog(&self, t: Token) -> bool {
        self.eog.binary_search(&t).is_ok()
    }
    pub fn eog_tokens(&self) -> &[Token] {
        &self.eog
    }

    /// `llama_tokenize(text, add_special, parse_special)`.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<Token> {
        self.encode_inner(text, add_special, parse_special, true)
    }

    fn encode_inner(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
        memoize: bool,
    ) -> Vec<Token> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        if !text.is_empty() {
            let mut scratch = BpeScratch::default();
            let mut memo = BpeMemo::new(memoize && text.len() >= 2048 && self.pre != PreType::Spm);
            for (fi, frag) in self.partition(text, parse_special).into_iter().enumerate() {
                match frag {
                    Frag::Text(s) => {
                        if self.pre == PreType::Spm {
                            self.spm(s, fi == 0 && self.add_space_prefix, &mut out);
                        } else {
                            self.bpe(s, &mut scratch, &mut out, &mut memo);
                        }
                    }
                    Frag::Tok(t, _) => out.push(t),
                }
            }
        }
        if add_special && self.add_eos {
            if let Some(t) = self.eos {
                out.push(t);
            }
        }
        out
    }

    /// [`Tokenizer::encode`] that also maps byte offsets of `text` to token indexes (CACHE-PERFECT
    /// M1: message spans from the renderer). `cuts[i]` maps to the index of the token that starts
    /// there when a special token (parse_special) begins exactly at that byte, else None (the cut
    /// lies inside ordinary text, where BPE could merge across it). `cuts` must be sorted and unique. The tokens are exactly
    /// `encode(text, add_special, parse_special)`.
    pub fn encode_cuts(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
        cuts: &[usize],
    ) -> (Vec<Token>, Vec<Option<usize>>) {
        let mut out = Vec::new();
        let mut at: Vec<Option<usize>> = vec![None; cuts.len()];
        if add_special && self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        if !text.is_empty() {
            let mut scratch = BpeScratch::default();
            let mut memo = BpeMemo::new(text.len() >= 2048 && self.pre != PreType::Spm);
            for (fi, frag) in self.partition(text, parse_special).into_iter().enumerate() {
                match frag {
                    Frag::Text(s) => {
                        if self.pre == PreType::Spm {
                            self.spm(s, fi == 0 && self.add_space_prefix, &mut out);
                        } else {
                            self.bpe(s, &mut scratch, &mut out, &mut memo);
                        }
                    }
                    Frag::Tok(t, off) => {
                        if let Ok(i) = cuts.binary_search(&off) {
                            at[i] = Some(out.len());
                        }
                        out.push(t)
                    }
                }
            }
        }
        if add_special && self.add_eos {
            if let Some(t) = self.eos {
                out.push(t);
            }
        }
        (out, at)
    }

    /// Single-pass port of `tokenizer_st_partition` matching the exact greedy priority
    /// order `(len DESC, id ASC)` of `special_cache`.
    fn partition<'a>(&self, text: &'a str, parse_special: bool) -> Vec<Frag<'a>> {
        let idx = if parse_special {
            &self.special_idx_all
        } else {
            &self.special_idx_user
        };
        if text.is_empty() {
            return Vec::new();
        }
        if idx.entries.is_empty() {
            return vec![Frag::Text(text)];
        }
        if idx.any_strip {
            return self.partition_multipass(text, parse_special);
        }
        let bytes = text.as_bytes();
        let mut out: Vec<Frag<'a>> = Vec::new();
        let mut text_start = 0usize;
        let mut i = 0usize;
        while let Some(pos) = idx.next_candidate(bytes, i) {
            let Some(m) = idx.longest_match_at(bytes, pos) else {
                i = pos + 1;
                continue;
            };
            let m_end = pos + m.len as usize;
            // Check if any strictly higher-priority special token starts inside (pos, m_end).
            let mut conflict_end = 0usize;
            if m.prio > 0 {
                let mut j = pos + 1;
                while j < m_end {
                    if idx.root[bytes[j] as usize] != u32::MAX {
                        if let Some(m2) = idx.longest_match_at(bytes, j) {
                            if m2.prio < m.prio {
                                conflict_end = m_end.max(j + m2.len as usize);
                                break;
                            }
                        }
                    }
                    j += 1;
                }
            }
            if conflict_end == 0 {
                if pos > text_start {
                    out.push(Frag::Text(&text[text_start..pos]));
                }
                out.push(Frag::Tok(m.token, pos));
                text_start = m_end;
                i = m_end;
            } else {
                // Rare overlapping-priority cluster: extend to maximal overlap boundary
                // [pos, cluster_end) and resolve only that tiny slice in exact priority order.
                let mut cluster_end = conflict_end;
                let mut j = pos + 1;
                while j < cluster_end {
                    if idx.root[bytes[j] as usize] != u32::MAX {
                        if let Some(mj) = idx.longest_match_at(bytes, j) {
                            let je = j + mj.len as usize;
                            if je > cluster_end {
                                cluster_end = je;
                            }
                        }
                    }
                    j += 1;
                }
                let cluster_frags =
                    self.partition_multipass_slice(text, pos, cluster_end, parse_special);
                for cf in cluster_frags {
                    if let Frag::Tok(t, off) = cf {
                        if off > text_start {
                            out.push(Frag::Text(&text[text_start..off]));
                        }
                        out.push(Frag::Tok(t, off));
                        text_start = off + self.tokens[t as usize].len();
                    }
                }
                i = cluster_end;
            }
        }
        if text_start < text.len() {
            out.push(Frag::Text(&text[text_start..]));
        }
        out
    }

    /// Reference multi-pass `tokenizer_st_partition` (used for LSTRIP/RSTRIP vocabs,
    /// tiny overlapping-priority clusters, and differential tests).
    fn partition_multipass<'a>(&self, text: &'a str, parse_special: bool) -> Vec<Frag<'a>> {
        self.partition_multipass_slice(text, 0, text.len(), parse_special)
    }

    fn partition_multipass_slice<'a>(
        &self,
        full_text: &'a str,
        start: usize,
        end: usize,
        parse_special: bool,
    ) -> Vec<Frag<'a>> {
        if start == end {
            return Vec::new();
        }
        let mut buf: Vec<Frag<'a>> = vec![Frag::Text(&full_text[start..end])];
        for &sid in &self.special_cache {
            let a = self.attrs[sid as usize];
            if !parse_special && a & (attr::CONTROL | attr::UNKNOWN) != 0 {
                continue;
            }
            let needle = self.tokens[sid as usize].as_str();
            let mut next: Vec<Frag<'a>> = Vec::with_capacity(buf.len());
            for f in buf {
                let Frag::Text(mut s) = f else {
                    next.push(f);
                    continue;
                };
                while let Some(m) = s.find(needle) {
                    let mut left = &s[..m];
                    if a & attr::LSTRIP != 0 {
                        left =
                            left.trim_end_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b');
                    }
                    if !left.is_empty() {
                        next.push(Frag::Text(left));
                    }
                    // byte offset of the special token's text in `full_text` (s is a subslice of it)
                    next.push(Frag::Tok(
                        sid,
                        s.as_ptr() as usize - full_text.as_ptr() as usize + m,
                    ));
                    s = &s[m + needle.len()..];
                    if a & attr::RSTRIP != 0 {
                        s = s.trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b');
                    }
                }
                if !s.is_empty() {
                    next.push(Frag::Text(s));
                }
            }
            buf = next;
        }
        buf
    }

    #[inline]
    fn rank_syms(&self, word: &str, a: BpeSym, b: BpeSym) -> Option<u32> {
        if self.pre == PreType::TekkenNum3 {
            return self.tekken_rank(&word[a.start..b.start + b.n]);
        }
        if a.id != u32::MAX && b.id != u32::MAX {
            self.ranks.get(&(a.id, b.id)).copied()
        } else if !self.ranks_str.is_empty() {
            let lt = &word[a.start..a.start + a.n];
            let rt = &word[b.start..b.start + b.n];
            self.ranks_str
                .get(&(lt.to_string(), rt.to_string()))
                .copied()
        } else {
            None
        }
    }

    /// Port of `llm_tokenizer_spm_session::tokenize` (SentencePiece BPE with score-ordered
    /// merges, `▁` space escape, and `<0xXX>` byte fallback).
    fn spm(&self, text: &str, prepend_space: bool, out: &mut Vec<Token>) {
        let mut norm = String::with_capacity(text.len() + 4);
        if prepend_space {
            norm.push('\u{2581}');
        }
        for c in text.chars() {
            if c == ' ' {
                norm.push('\u{2581}');
            } else {
                norm.push(c);
            }
        }
        if norm.is_empty() {
            return;
        }
        #[derive(Clone, Copy)]
        struct Sym {
            prev: i32,
            next: i32,
            start: usize,
            n: usize,
        }
        let mut syms: Vec<Sym> = Vec::with_capacity(norm.len());
        for (i, ch) in norm.char_indices() {
            let l = ch.len_utf8();
            syms.push(Sym {
                prev: syms.len() as i32 - 1,
                next: -1,
                start: i,
                n: l,
            });
        }
        let ns = syms.len();
        for (i, s) in syms.iter_mut().enumerate() {
            s.next = if i + 1 == ns { -1 } else { i as i32 + 1 };
        }
        #[derive(Clone, Copy, PartialEq)]
        struct Bigram {
            score: f32,
            left: i32,
            right: i32,
            size: usize,
        }
        impl Eq for Bigram {}
        impl Ord for Bigram {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.score
                    .total_cmp(&other.score)
                    .then_with(|| other.left.cmp(&self.left))
            }
        }
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        let mut heap: BinaryHeap<Bigram> = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Bigram>, syms: &[Sym], l: i32, r: i32| {
            if l < 0 || r < 0 {
                return;
            }
            let (a, b) = (syms[l as usize], syms[r as usize]);
            let merged = &norm[a.start..a.start + a.n + b.n];
            if let Some(&id) = self.token_to_id.get(merged) {
                heap.push(Bigram {
                    score: self.scores[id as usize],
                    left: l,
                    right: r,
                    size: a.n + b.n,
                });
            }
        };
        for i in 1..ns {
            push(&mut heap, &syms, i as i32 - 1, i as i32);
        }
        while let Some(bg) = heap.pop() {
            let (ls, rs) = (syms[bg.left as usize], syms[bg.right as usize]);
            if ls.n == 0 || rs.n == 0 || ls.next != bg.right || ls.n + rs.n != bg.size {
                continue;
            }
            syms[bg.left as usize].n += rs.n;
            syms[bg.right as usize].n = 0;
            syms[bg.left as usize].next = rs.next;
            if rs.next >= 0 {
                syms[rs.next as usize].prev = bg.left;
            }
            let lp = syms[bg.left as usize].prev;
            let ln = syms[bg.left as usize].next;
            push(&mut heap, &syms, lp, bg.left);
            push(&mut heap, &syms, bg.left, ln);
        }
        let mut i: i32 = 0;
        while i >= 0 {
            let s = syms[i as usize];
            i = s.next;
            if s.n == 0 {
                continue;
            }
            let piece = &norm[s.start..s.start + s.n];
            if let Some(&id) = self.token_to_id.get(piece) {
                out.push(id);
            } else {
                for &b in piece.as_bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex) {
                        out.push(id);
                    } else if let Some(u) = self.unk {
                        out.push(u);
                    }
                }
            }
        }
    }

    /// Port of `llm_tokenizer_bpe_session::tokenize` for one raw-text fragment.
    fn bpe<'a>(
        &self,
        text: &'a str,
        scratch: &mut BpeScratch,
        out: &mut Vec<Token>,
        memo: &mut BpeMemo<'a>,
    ) {
        scratch.cpts.clear();
        scratch.cpts.extend(text.chars().map(|c| c as u32));
        let lens = if self.pre == PreType::TekkenNum3 {
            tekken::split(text)
        } else if matches!(self.pre, PreType::MiniCpm5 | PreType::Llama3) {
            unicode::split_minicpm5(&scratch.cpts)
        } else {
            unicode::split_qwen(&scratch.cpts, self.pre != PreType::Qwen2)
        };
        let bmap = unicode::byte_to_cpt_table();
        let mut rest = text;
        let ascii = text.is_ascii();
        let mut start = 0;
        for len in lens {
            let bytes = if ascii {
                len
            } else {
                scratch.cpts[start..start + len]
                    .iter()
                    .map(|&c| char::from_u32(c).unwrap().len_utf8())
                    .sum()
            };
            start += len;
            let (word, next) = rest.split_at(bytes);
            rest = next;
            let key = word.as_bytes();
            let slot = memo.slot(key);
            if let Some(i) = slot {
                let entry = &memo.0[i];
                if entry.key == key {
                    out.extend_from_within(entry.start..entry.end);
                    continue;
                }
            }
            let before = out.len();
            scratch.word.clear();
            scratch.syms.clear();
            for &x in key {
                let ch = bmap[x as usize];
                let w_off = scratch.word.len();
                scratch.word.push(ch);
                let sym_idx = scratch.syms.len() as i32;
                scratch.syms.push(BpeSym {
                    prev: sym_idx - 1,
                    next: -1,
                    start: w_off,
                    n: ch.len_utf8(),
                    id: self.byte_tok_id[x as usize],
                });
            }
            // Qwen4 and MiniCPM5 set ignore_merges = true: prefer a complete pre-token
            // already in the vocabulary over running BPE merges.
            let whole = if self.pre == PreType::TekkenNum3 {
                self.tekken_rank(&scratch.word)
            } else {
                matches!(
                    self.pre,
                    PreType::Qwen4 | PreType::MiniCpm5 | PreType::Llama3
                )
                .then(|| self.token_to_id.get(&scratch.word))
                .flatten()
                .copied()
            };
            if let Some(id) = whole {
                out.push(id);
            } else {
                self.bpe_word(scratch, out);
            }
            if let Some(i) = slot {
                memo.0[i] = MemoEntry {
                    key,
                    start: before,
                    end: out.len(),
                };
            }
        }
    }

    fn bpe_word(&self, scratch: &mut BpeScratch, out: &mut Vec<Token>) {
        let word = scratch.word.as_str();
        let syms = &mut scratch.syms;
        let ns = syms.len();
        if ns == 0 {
            return;
        }
        if ns == 1 {
            let s = syms[0];
            if s.id != u32::MAX {
                out.push(s.id);
            } else {
                let t = &word[s.start..s.start + s.n];
                for &b in t.as_bytes() {
                    let one = [b];
                    if let Ok(s1) = std::str::from_utf8(&one) {
                        if let Some(&id) = self.token_to_id.get(s1) {
                            out.push(id);
                        }
                    }
                }
            }
            return;
        }
        for (i, s) in syms.iter_mut().enumerate() {
            s.next = if i + 1 == ns { -1 } else { i as i32 + 1 };
        }

        // (rank, left, right, text_len) ; min-heap on (rank, left)
        let heap = &mut scratch.heap;
        heap.clear();
        let push = |heap: &mut BinaryHeap<Reverse<(u32, i32, i32, usize)>>,
                    syms: &[BpeSym],
                    l: i32,
                    r: i32| {
            if l < 0 || r < 0 {
                return;
            }
            let (a, b) = (syms[l as usize], syms[r as usize]);
            if let Some(rank) = self.rank_syms(word, a, b) {
                heap.push(Reverse((rank, l, r, a.n + b.n)));
            }
        };
        for i in 1..ns {
            push(heap, syms, i as i32 - 1, i as i32);
        }
        while let Some(Reverse((_, l, r, size))) = heap.pop() {
            let (ls, rs) = (syms[l as usize], syms[r as usize]);
            if ls.n == 0 || rs.n == 0 {
                continue;
            }
            // outdated check: left+right text must equal the bigram text. Symbols are
            // contiguous slices, so equality reduces to adjacency + same total length
            // + left start unchanged (left start never changes) and r adjacent.
            if ls.next != r || ls.n + rs.n != size {
                continue;
            }
            let new_n = ls.n + rs.n;
            syms[l as usize].n = new_n;
            syms[l as usize].id = self
                .token_to_id
                .get(&word[ls.start..ls.start + new_n])
                .copied()
                .unwrap_or(u32::MAX);
            syms[r as usize].n = 0;
            syms[l as usize].next = rs.next;
            if rs.next >= 0 {
                syms[rs.next as usize].prev = l;
            }
            let lp = syms[l as usize].prev;
            let ln = syms[l as usize].next;
            push(heap, syms, lp, l);
            push(heap, syms, l, ln);
        }

        let mut i: i32 = 0;
        while i >= 0 {
            let s = syms[i as usize];
            i = s.next;
            if s.n == 0 {
                continue;
            }
            if s.id != u32::MAX {
                out.push(s.id);
            } else {
                let t = &word[s.start..s.start + s.n];
                // byte fallback: each byte as a single-char token (byte_encode=true)
                for &b in t.as_bytes() {
                    let one = [b];
                    if let Ok(s1) = std::str::from_utf8(&one) {
                        if let Some(&id) = self.token_to_id.get(s1) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// Confirm that the last ordinary piece is an open boundary. The
    /// planner only needs the decoded tail for its ends-with check.
    pub fn healing_plan<'a>(
        &self,
        prompt: &[Token],
        candidates: &'a [oxe_core::token_heal::Piece<'a>],
    ) -> Option<oxe_core::token_heal::Healing<'a>> {
        use oxe_core::token_heal::{Piece as View, TokenHealer};
        if prompt.len() < 2 || candidates.is_empty() {
            return None;
        }
        let id = *prompt.last()?;
        let bytes = self.piece(id, false);
        TokenHealer::new(candidates)?.plan(true, true, &bytes, prompt, View { id, bytes: &bytes })
    }

    /// Borrow only the matching range. Keeping owned bytes in the index avoids
    /// self-references and lets the entire vocabulary drop with its tokenizer.
    pub fn healing_candidates(&self, last: Token) -> Vec<oxe_core::token_heal::Piece<'_>> {
        let ordinary = |id| {
            self.token_attr(id) & (attr::NORMAL | attr::BYTE) != 0
                && self.token_attr(id) & (attr::UNKNOWN | attr::CONTROL | attr::USER_DEFINED) == 0
                && !self.is_eog(id)
                && ![self.bos, self.pad, self.eos, self.eot].contains(&Some(id))
        };
        if !ordinary(last) {
            return vec![];
        }
        let prefix = self.piece(last, false);
        if prefix.is_empty() {
            return vec![];
        }
        let index = self.heal_index.get_or_init(|| {
            let mut entries: Vec<_> = (0..self.n_vocab())
                .filter_map(|i| Token::try_from(i).ok())
                .filter(|&id| ordinary(id))
                .map(|id| Piece {
                    id,
                    bytes: self.piece(id, false).into_boxed_slice(),
                })
                .collect();
            entries.sort_unstable_by(|a, b| a.bytes.cmp(&b.bytes).then(a.id.cmp(&b.id)));
            entries
        });
        let start = index.partition_point(|p| p.bytes.as_ref() < prefix.as_slice());
        index[start..]
            .iter()
            .take_while(|p| p.bytes.starts_with(&prefix))
            .map(|p| oxe_core::token_heal::Piece {
                id: p.id,
                bytes: &p.bytes,
            })
            .collect()
    }

    /// `llama_token_to_piece(token, lstrip=0, special)` as raw bytes.
    pub fn piece(&self, t: Token, special: bool) -> Vec<u8> {
        let a = self.token_attr(t);
        if !special && a & (attr::UNKNOWN | attr::CONTROL) != 0 {
            return Vec::new();
        }
        let Some(text) = self.tokens.get(t as usize) else {
            return Vec::new();
        };
        if a & (attr::UNKNOWN | attr::CONTROL | attr::USER_DEFINED) != 0 {
            return text.as_bytes().to_vec();
        }
        if a & attr::NORMAL != 0 {
            if self.pre == PreType::Spm {
                return text.replace('\u{2581}', " ").into_bytes();
            }
            let mut out = Vec::with_capacity(text.len());
            for c in text.chars() {
                match unicode::cpt_to_byte(c) {
                    Some(b) => out.push(b),
                    None => {
                        let mut tmp = [0u8; 4];
                        out.extend_from_slice(b"[UNK_BYTE_0x");
                        for &x in c.encode_utf8(&mut tmp).as_bytes() {
                            out.extend_from_slice(format!("{x:02x}").as_bytes());
                        }
                        out.extend_from_slice(text.as_bytes());
                        out.push(b']');
                    }
                }
            }
            return out;
        }
        if a & attr::BYTE != 0 {
            // not produced by gpt2 vocabs; mirror llama.cpp's token_to_byte for <0xXX>
            if let Some(h) = text.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                if let Ok(b) = u8::from_str_radix(h, 16) {
                    return vec![b];
                }
            }
        }
        Vec::new()
    }

    /// `llama_detokenize(tokens, remove_special=false, unparse_special=special)` as bytes
    /// (qwen: no space prefix, clean_spaces=false).
    pub fn decode_bytes(&self, toks: &[Token], special: bool) -> Vec<u8> {
        let mut out = Vec::new();
        for &t in toks {
            out.extend(self.piece(t, special));
        }
        out
    }

    /// Lossy UTF-8 decode (what `/detokenize` returns).
    pub fn decode(&self, toks: &[Token], special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(toks, special)).into_owned()
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Frag<'a> {
    Text(&'a str),
    /// special token and the byte offset of its text in the partitioned string
    Tok(Token, usize),
}

#[derive(Clone, Copy)]
struct BpeSym {
    prev: i32,
    next: i32,
    start: usize,
    n: usize,
    id: u32,
}

// Borrow the immutable input and index the append-only output. No owned keys or ID lists.
#[derive(Clone, Default)]
struct MemoEntry<'a> {
    key: &'a [u8],
    start: usize,
    end: usize,
}

struct BpeMemo<'a>(Vec<MemoEntry<'a>>);
impl BpeMemo<'_> {
    const SLOTS: usize = 4096;
    fn new(enabled: bool) -> Self {
        Self(vec![
            MemoEntry::default();
            if enabled { Self::SLOTS } else { 0 }
        ])
    }

    fn slot(&self, key: &[u8]) -> Option<usize> {
        if self.0.is_empty() {
            return None;
        }
        // Hash only selects a slot. Even adversarial collisions just replace an entry.
        let hash = key
            .iter()
            .fold(0u32, |h, &b| h.wrapping_mul(257).wrapping_add(u32::from(b)));
        Some(hash.wrapping_mul(0x9e3779b9) as usize >> 20)
    }
}

#[derive(Default)]
struct BpeScratch {
    cpts: Vec<u32>,
    word: String,
    syms: Vec<BpeSym>,
    heap: BinaryHeap<Reverse<(u32, i32, i32, usize)>>,
}

#[derive(Clone, Copy)]
struct SpecialEntry {
    token: Token,
    prio: u32,
    len: u32,
}

struct TrieNode {
    match_idx: u32,
    edge_start: u32,
    edge_len: u16,
}

struct SpecialIndex {
    entries: Vec<SpecialEntry>,
    root: [u32; 256],
    first_bytes: Vec<u8>,
    nodes: Vec<TrieNode>,
    edge_bytes: Vec<u8>,
    edge_targets: Vec<u32>,
    any_strip: bool,
}

impl SpecialIndex {
    fn build(
        tokens: &[String],
        attrs: &[u32],
        special_cache: &[Token],
        parse_special: bool,
    ) -> Self {
        let mut entries = Vec::new();
        let mut any_strip = false;
        for (prio, &sid) in special_cache.iter().enumerate() {
            let a = attrs[sid as usize];
            if !parse_special && a & (attr::CONTROL | attr::UNKNOWN) != 0 {
                continue;
            }
            let bytes = tokens[sid as usize].as_bytes();
            if bytes.is_empty() {
                continue;
            }
            if a & (attr::LSTRIP | attr::RSTRIP) != 0 {
                any_strip = true;
            }
            entries.push(SpecialEntry {
                token: sid,
                prio: prio as u32,
                len: bytes.len() as u32,
            });
        }
        struct TempNode {
            match_idx: u32,
            edges: Vec<(u8, u32)>,
        }
        let mut temp = vec![TempNode {
            match_idx: u32::MAX,
            edges: Vec::new(),
        }];
        for (ei, e) in entries.iter().enumerate() {
            let mut cur = 0usize;
            for &b in tokens[e.token as usize].as_bytes() {
                if let Some(&(_, next)) = temp[cur].edges.iter().find(|&&(eb, _)| eb == b) {
                    cur = next as usize;
                } else {
                    let next = temp.len() as u32;
                    temp[cur].edges.push((b, next));
                    temp.push(TempNode {
                        match_idx: u32::MAX,
                        edges: Vec::new(),
                    });
                    cur = next as usize;
                }
            }
            if temp[cur].match_idx == u32::MAX {
                temp[cur].match_idx = ei as u32;
            }
        }
        for n in &mut temp {
            n.edges.sort_unstable_by_key(|&(b, _)| b);
        }
        let mut root = [u32::MAX; 256];
        let mut first_bytes = Vec::with_capacity(temp[0].edges.len());
        for &(b, target) in &temp[0].edges {
            root[b as usize] = target;
            first_bytes.push(b);
        }
        let mut nodes = Vec::with_capacity(temp.len());
        let mut edge_bytes = Vec::new();
        let mut edge_targets = Vec::new();
        for n in &temp {
            let edge_start = edge_bytes.len() as u32;
            let edge_len = n.edges.len() as u16;
            for &(b, target) in &n.edges {
                edge_bytes.push(b);
                edge_targets.push(target);
            }
            nodes.push(TrieNode {
                match_idx: n.match_idx,
                edge_start,
                edge_len,
            });
        }
        SpecialIndex {
            entries,
            root,
            first_bytes,
            nodes,
            edge_bytes,
            edge_targets,
            any_strip,
        }
    }

    #[inline]
    fn next_candidate(&self, bytes: &[u8], from: usize) -> Option<usize> {
        let slice = &bytes[from..];
        let rel = match self.first_bytes.as_slice() {
            [] => return None,
            &[b0] => slice.iter().position(|&b| b == b0),
            &[b0, b1] => slice.iter().position(|&b| b == b0 || b == b1),
            &[b0, b1, b2] => slice.iter().position(|&b| b == b0 || b == b1 || b == b2),
            _ => slice
                .iter()
                .position(|&b| self.root[b as usize] != u32::MAX),
        };
        rel.map(|r| from + r)
    }

    #[inline]
    fn longest_match_at(&self, bytes: &[u8], pos: usize) -> Option<SpecialEntry> {
        let mut node_idx = self.root[bytes[pos] as usize];
        if node_idx == u32::MAX {
            return None;
        }
        let mut best = self.nodes[node_idx as usize].match_idx;
        let mut i = pos + 1;
        while i < bytes.len() {
            let node = &self.nodes[node_idx as usize];
            let len = node.edge_len as usize;
            if len == 0 {
                break;
            }
            let start = node.edge_start as usize;
            let b = bytes[i];
            let next = if len == 1 {
                if self.edge_bytes[start] == b {
                    self.edge_targets[start]
                } else {
                    break;
                }
            } else if len <= 8 {
                let eb = &self.edge_bytes[start..start + len];
                match eb.iter().position(|&x| x == b) {
                    Some(k) => self.edge_targets[start + k],
                    None => break,
                }
            } else {
                let eb = &self.edge_bytes[start..start + len];
                match eb.binary_search(&b) {
                    Ok(k) => self.edge_targets[start + k],
                    Err(_) => break,
                }
            };
            node_idx = next;
            let m = self.nodes[node_idx as usize].match_idx;
            if m != u32::MAX {
                best = m;
            }
            i += 1;
        }
        if best != u32::MAX {
            Some(self.entries[best as usize])
        } else {
            None
        }
    }
}

/// Incremental detokenizer for streaming: holds back incomplete UTF-8 sequences
/// (llama-server's `validate_utf8` behaviour) so each emitted chunk is valid UTF-8.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let valid = utf8_valid_prefix(&self.pending);
        let s = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        s
    }
    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }
    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Length of the longest prefix that does not end inside an incomplete (but so far
/// valid-looking) multi-byte sequence. Invalid bytes are let through (lossy).
pub fn utf8_valid_prefix(b: &[u8]) -> usize {
    let n = b.len();
    // look at up to the last 3 bytes for a lead byte whose sequence is incomplete
    for back in 1..=3.min(n) {
        let c = b[n - back];
        if c & 0xC0 == 0x80 {
            continue; // continuation byte, keep looking for the lead
        }
        let need = if c & 0xE0 == 0xC0 {
            2
        } else if c & 0xF0 == 0xE0 {
            3
        } else if c & 0xF8 == 0xF0 {
            4
        } else {
            1
        };
        return if need > back { n - back } else { n };
    }
    n
}

#[cfg(test)]
mod tests;
