use crate::Tokenizer;

pub const TOKEN_LOCK_HARD: u8 = 0;
pub const TOKEN_LOCK_TIGHT: u8 = 1;
pub const TOKEN_LOCK_NORMAL: u8 = 2;

/// Read the 2-bit lock tier (`0` = HARD_LOCK, `1` = TIGHT, `2` = NORMAL) for `id` from a packed
/// table built by `build_token_lock_tiers`.
#[inline]
pub fn token_lock_tier(tiers: &[u8], id: u32) -> u8 {
    let idx = (id as usize) >> 2;
    let shift = ((id as usize) & 3) * 2;
    tiers
        .get(idx)
        .map_or(TOKEN_LOCK_NORMAL, |&b| (b >> shift) & 0x03)
}

/// Collect token IDs that must remain strictly locked (`delta = 0.0`) under `FastMode::NearLossless`:
/// `eos` / `eot` / EOG tokens plus `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>`,
/// `<tool_call>`, and `</tool_call>` when present in the tokenizer vocabulary.
pub fn collect_strict_tokens(tok: &Tokenizer) -> Vec<u32> {
    let mut ids = Vec::new();
    if let Some(eos) = tok.eos {
        ids.push(eos);
    }
    if let Some(eot) = tok.eot {
        ids.push(eot);
    }
    ids.extend_from_slice(tok.eog_tokens());
    for name in [
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ] {
        if let Some(id) = tok.token_id(name) {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Pack four token lock tiers per byte, least significant pair first.
pub fn build_token_lock_tiers(tok: &Tokenizer) -> Vec<u8> {
    let n_vocab = tok.n_vocab();
    let mut table = vec![0u8; n_vocab.div_ceil(4)];
    let strict = collect_strict_tokens(tok);
    let is_spm = tok.pre_type() == crate::PreType::Spm;
    let mut buf: Vec<u8> = Vec::with_capacity(64);

    for id in 0..n_vocab as u32 {
        let tier = if strict.binary_search(&id).is_ok() || tok.is_eog(id) {
            TOKEN_LOCK_HARD
        } else {
            let a = tok.token_attr(id);
            if (a & (crate::attr::CONTROL | crate::attr::USER_DEFINED | crate::attr::UNKNOWN)) != 0
            {
                TOKEN_LOCK_HARD
            } else if let Some(raw) = tok.token_text(id) {
                buf.clear();
                if (a & crate::attr::NORMAL) != 0 {
                    if is_spm {
                        for c in raw.chars() {
                            if c == '\u{2581}' {
                                buf.push(b' ');
                            } else {
                                let mut tmp = [0u8; 4];
                                buf.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
                            }
                        }
                    } else {
                        for c in raw.chars() {
                            if let Some(b) = crate::unicode::cpt_to_byte(c) {
                                buf.push(b);
                            } else {
                                let mut tmp = [0u8; 4];
                                buf.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
                            }
                        }
                    }
                } else {
                    buf.extend_from_slice(raw.as_bytes());
                }
                classify_token_piece_tier(&buf)
            } else {
                TOKEN_LOCK_NORMAL
            }
        };
        let byte_idx = (id as usize) >> 2;
        let shift = ((id as usize) & 3) * 2;
        table[byte_idx] |= (tier & 0x03) << shift;
    }
    table
}

#[inline]
pub fn classify_token_piece_tier(piece: &[u8]) -> u8 {
    let mut has_tight = false;
    for &b in piece {
        match b {
            // Hard-lock digits and logic/comparison operators (numbers, boolean/equality logic,
            // and assignments must never drift even under :turbo).
            b'0'..=b'9' | b'=' | b'<' | b'>' | b'!' | b'&' | b'|' => return TOKEN_LOCK_HARD,
            // Tight-lock high-frequency punctuation/delimiters, identifiers, and capitalized tokens
            // so they get conservative 0.35x margin without fragmenting speculative chains.
            b'+'
            | b'-'
            | b'*'
            | b'/'
            | b'^'
            | b'%'
            | b'~'
            | b'{'
            | b'}'
            | b'['
            | b']'
            | b'('
            | b')'
            | b':'
            | b';'
            | b','
            | b'"'
            | b'\''
            | b'_'
            | b'A'..=b'Z' => has_tight = true,
            _ => {}
        }
    }
    // Hard-lock logical/control keywords (trimmed of leading/trailing ASCII whitespace) so
    // relaxed acceptance can never invert meaning (`not`/`true`/`false`) or control flow.
    let trimmed = piece.trim_ascii();
    if trimmed.windows(2).any(|pair| pair == b"::") {
        return TOKEN_LOCK_HARD;
    }
    if trimmed.len() <= 6
        && (trimmed.eq_ignore_ascii_case(b"not")
            || trimmed.eq_ignore_ascii_case(b"no")
            || trimmed.eq_ignore_ascii_case(b"never")
            || trimmed.eq_ignore_ascii_case(b"true")
            || trimmed.eq_ignore_ascii_case(b"false")
            || trimmed.eq_ignore_ascii_case(b"null")
            || trimmed.eq_ignore_ascii_case(b"none")
            || trimmed.eq_ignore_ascii_case(b"return")
            || trimmed.eq_ignore_ascii_case(b"use")
            || trimmed.eq_ignore_ascii_case(b"import")
            || trimmed.eq_ignore_ascii_case(b"from")
            || trimmed.eq_ignore_ascii_case(b"std")
            || trimmed.eq_ignore_ascii_case(b"crate")
            || trimmed.eq_ignore_ascii_case(b"break"))
    {
        return TOKEN_LOCK_HARD;
    }
    if has_tight {
        TOKEN_LOCK_TIGHT
    } else {
        TOKEN_LOCK_NORMAL
    }
}
