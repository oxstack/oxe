use super::*;
use std::path::PathBuf;

/// Model GGUF for the vocab: $OXE_TOKENIZER_GGUF, else the production Ornith model.
pub(crate) fn model_path() -> Option<PathBuf> {
    let p = std::env::var_os("OXE_TOKENIZER_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".local/share/ai-stack/models/llm/Ornith-1.5-35B-A3B-APEX-MTP-Compact.gguf")
        });
    p.exists().then_some(p)
}

fn llama_src() -> PathBuf {
    std::env::var_os("LLAMA_SRC")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".local/share/ai-stack/src/llama.cpp")
        })
}

fn load() -> Option<Tokenizer> {
    let Some(p) = model_path() else {
        eprintln!("skip: no model gguf");
        return None;
    };
    Some(Tokenizer::from_gguf(p).expect("load tokenizer"))
}

#[test]
fn split_qwen35_basic() {
    let c = |s: &str| s.chars().map(|c| c as u32).collect::<Vec<_>>();
    let words = |s: &str, m: bool| {
        let cp = c(s);
        let mut st = 0;
        unicode::split_qwen(&cp, m)
            .into_iter()
            .map(|l| {
                let w: String = cp[st..st + l]
                    .iter()
                    .map(|&x| char::from_u32(x).unwrap())
                    .collect();
                st += l;
                w
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(words("Hello world", true), ["Hello", " world"]);
    assert_eq!(
        words("I'm 123  x\n\n", true),
        ["I", "'m", " ", "1", "2", "3", " ", " x", "\n\n"]
    );
    // combining mark joins the letter run only with marks=true
    assert_eq!(words("e\u{301}x", true), ["e\u{301}x"]);
    assert_eq!(words("e\u{301}x", false), ["e", "\u{301}x"]);
}

#[test]
fn byte_map_roundtrip() {
    for b in 0..=255u8 {
        let c = unicode::byte_to_cpt_table()[b as usize];
        assert_eq!(unicode::cpt_to_byte(c), Some(b));
    }
    assert_eq!(unicode::byte_to_cpt_table()[b' ' as usize], 'Ġ');
    assert_eq!(unicode::byte_to_cpt_table()[b'\n' as usize], 'Ċ');
}

#[test]
fn utf8_prefix() {
    assert_eq!(utf8_valid_prefix(b"abc"), 3);
    assert_eq!(utf8_valid_prefix(&[b'a', 0xF0, 0x9F]), 1);
    assert_eq!(utf8_valid_prefix(&[0xF0, 0x9F, 0xA6, 0x99]), 4);
    let mut d = StreamDecoder::default();
    let llama = "🦙".as_bytes();
    assert_eq!(d.push(&llama[..2]), "");
    assert_eq!(d.push(&llama[2..]), "🦙");
}

/// llama.cpp's own vocab test vectors (models/ggml-vocab-qwen35.gguf{,.inp,.out}).
#[test]
fn llama_vocab_test_vectors_qwen35() {
    let dir = llama_src().join("models");
    let g = dir.join("ggml-vocab-qwen35.gguf");
    if !g.exists() {
        eprintln!("skip: {g:?} missing");
        return;
    }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let inp = std::fs::read_to_string(dir.join("ggml-vocab-qwen35.gguf.inp")).unwrap();
    let out = std::fs::read_to_string(dir.join("ggml-vocab-qwen35.gguf.out")).unwrap();
    let mut texts: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
    if texts.last() == Some(&"") {
        texts.pop(); // like read_tests(): a trailing separator adds no case
    }
    let ids: Vec<&str> = out.lines().collect();
    assert_eq!(texts.len(), ids.len());
    let mut bad = 0;
    for (t, o) in texts.iter().zip(ids) {
        let want: Vec<u32> = o.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let got = tok.encode(t, false, false);
        if got != want {
            bad += 1;
            eprintln!("MISMATCH {t:?}\n  want {want:?}\n  got  {got:?}");
        }
        // detokenize round trip
        assert_eq!(tok.decode(&got, false), *t);
    }
    assert_eq!(bad, 0);
}

/// Differential fixture produced by llama.cpp (crates/server/oracle, `common_tokenize`) on the
/// Ornith GGUF: add_special+parse_special and plain.
#[test]
fn llama_oracle_fixture_ornith() {
    let Some(tok) = load() else { return };
    let fx = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/qwen35_llama_tokenize.jsonl"
    ))
    .unwrap();
    let mut n = 0;
    let mut bad = 0;
    for line in fx.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let text = v["text"].as_str().unwrap();
        let ids = |k: &str| {
            v[k].as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect::<Vec<_>>()
        };
        for (k, sp) in [("special", true), ("plain", false)] {
            let want = ids(k);
            let got = tok.encode(text, sp, sp);
            n += 1;
            if got != want {
                bad += 1;
                eprintln!(
                    "MISMATCH ({k}) {:?}\n  want {want:?}\n  got  {got:?}",
                    &text[..text.len().min(80)]
                );
            } else {
                assert_eq!(tok.decode(&got, sp), text, "decode roundtrip");
            }
        }
    }
    eprintln!("{n} cases, {bad} mismatches");
    assert_eq!(bad, 0);
}

#[test]
fn special_tokens_ornith() {
    let Some(tok) = load() else { return };
    let im_end = tok.token_id("<|im_end|>").unwrap();
    assert!(tok.is_eog(im_end));
    assert_eq!(tok.eos, Some(248046));
    assert!(!tok.add_bos);
    assert_eq!(tok.encode("<|im_end|>", false, true), vec![im_end]);
    assert_ne!(tok.encode("<|im_end|>", false, false), vec![im_end]);
    // control tokens render only with special=true
    assert_eq!(tok.decode(&[im_end], false), "");
    assert_eq!(tok.decode(&[im_end], true), "<|im_end|>");
    // user-defined (<tool_call>, <think>) always render
    let tc = tok.token_id("<tool_call>").unwrap();
    assert_eq!(tok.decode(&[tc], false), "<tool_call>");
    assert!(tok.chat_template.is_some());
}

#[test]
fn qwen4_prefers_a_whole_word_before_applying_merges() {
    use crate::gguf_meta::Meta;
    let strings =
        |words: &[&str]| Meta::Array(words.iter().map(|s| Meta::Str(s.to_string())).collect());
    let mut md = HashMap::from([
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::Str("qwen4".into())),
        (
            "tokenizer.ggml.tokens".into(),
            strings(&["a", "b", "c", "ab", "abc"]),
        ),
        ("tokenizer.ggml.merges".into(), strings(&["a b"])),
    ]);
    let qwen4 = Tokenizer::from_metadata(&md).unwrap();
    assert_eq!(qwen4.encode("abc", false, false), vec![4]);
    assert_eq!(qwen4.encode("aba", false, false), vec![3, 0]);
    md.insert("tokenizer.ggml.pre".into(), Meta::Str("qwen35".into()));
    assert_eq!(
        Tokenizer::from_metadata(&md)
            .unwrap()
            .encode("abc", false, false),
        vec![3, 2]
    );
}

#[test]
fn minicpm5_pre_tokenizer_splits_digits_and_ignores_merges() {
    use crate::gguf_meta::Meta;
    let cpts: Vec<u32> = "foo12345 bar's 99".chars().map(|c| c as u32).collect();
    let lens = crate::unicode::split_minicpm5(&cpts);
    let mut off = 0;
    let pieces: Vec<String> = lens
        .into_iter()
        .map(|l| {
            let s: String = cpts[off..off + l]
                .iter()
                .map(|&c| char::from_u32(c).unwrap())
                .collect();
            off += l;
            s
        })
        .collect();
    assert_eq!(pieces, vec!["foo", "123", "45", " bar", "'s", " ", "99"]);

    let strings =
        |words: &[&str]| Meta::Array(words.iter().map(|s| Meta::Str(s.to_string())).collect());
    let md = HashMap::from([
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::Str("minicpm5".into())),
        (
            "tokenizer.ggml.tokens".into(),
            strings(&["1", "2", "3", "4", "123", "a", "b", "c", "ab", "abc"]),
        ),
        ("tokenizer.ggml.merges".into(), strings(&["a b", "1 2"])),
    ]);
    let tok = Tokenizer::from_metadata(&md).unwrap();
    assert_eq!(tok.pre_type(), PreType::MiniCpm5);
    // ignore_merges = true: whole pre-tokens "abc" and "123" match directly in vocab
    assert_eq!(tok.encode("abc", false, false), vec![9]);
    assert_eq!(tok.encode("1234", false, false), vec![4, 3]);
    let mut llama = md;
    llama.insert("tokenizer.ggml.pre".into(), Meta::Str("llama-bpe".into()));
    let bpe = Tokenizer::from_metadata(&llama).unwrap();
    assert_eq!(bpe.pre_type(), PreType::Llama3);
    assert!(bpe.add_bos);
    assert_eq!(bpe.encode("abc1234", false, false), vec![9, 4, 3]);
}

#[test]
fn spm_llama_nanbeige_encode_decode() {
    use crate::gguf_meta::Meta;
    let tokens = [
        "<unk>",
        "<s>",
        "</s>",
        "<0x0A>",
        "\u{2581}",
        "h",
        "e",
        "l",
        "o",
        "he",
        "\u{2581}he",
        "ll",
        "llo",
        "\u{2581}hello",
        "<|im_start|>",
        "<|im_end|>",
    ];
    let scores = [
        -1000.0, -1000.0, -1000.0, 0.0, -50.0, -40.0, -40.0, -40.0, -40.0, -10.0, -9.0, -8.0, -5.0,
        -1.0, -1000.0, -1000.0,
    ];
    let ttypes = [3, 3, 3, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3];
    let md = HashMap::from([
        ("tokenizer.ggml.model".into(), Meta::Str("llama".into())),
        ("tokenizer.ggml.add_space_prefix".into(), Meta::Bool(true)),
        ("tokenizer.ggml.bos_token_id".into(), Meta::UInt(14)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::UInt(15)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(true)),
        (
            "tokenizer.ggml.tokens".into(),
            Meta::Array(tokens.iter().map(|s| Meta::Str((*s).into())).collect()),
        ),
        (
            "tokenizer.ggml.scores".into(),
            Meta::Array(scores.iter().map(|&f| Meta::Float(f)).collect()),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            Meta::Array(ttypes.iter().map(|&t| Meta::Int(t)).collect()),
        ),
    ]);
    let tok = Tokenizer::from_metadata(&md).unwrap();
    assert_eq!(tok.pre_type(), PreType::Spm);
    assert!(tok.is_eog(15));
    let ids = tok.encode("hello", false, false);
    assert_eq!(ids, vec![13]);
    assert_eq!(tok.decode(&ids, false), " hello");
    let with_sp = tok.encode("<|im_start|>hello<|im_end|>", false, true);
    assert_eq!(with_sp[0], 14);
    assert_eq!(*with_sp.last().unwrap(), 15);

    // If Nanbeige4.3-3B-Q6_K.gguf is present, verify live SPM load & round-trip!
    let p = Path::new("/mnt/data/models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q6_K.gguf");
    if p.exists() {
        let nb = Tokenizer::from_gguf(p).unwrap();
        assert_eq!(nb.pre_type(), PreType::Spm);
        assert_eq!(nb.n_vocab(), 166144);
        assert_eq!(nb.bos, Some(166100));
        assert_eq!(nb.eos, Some(166101));
        let text = "Write a short Python function to compute Fibonacci numbers.";
        let enc = nb.encode(text, false, false);
        assert!(!enc.is_empty());
        let dec = nb.decode(&enc, false);
        assert_eq!(dec.trim_start(), text);
    }
}

/// Build a full byte-level BPE tokenizer with realistic + adversarial overlapping special tokens.
fn build_synthetic_bpe_tokenizer(pre: &str, extra_specials: &[(&str, i64)]) -> Tokenizer {
    use crate::gguf_meta::Meta;
    let bmap = unicode::byte_to_cpt_table();
    let mut tokens: Vec<String> = Vec::new();
    let mut ttypes: Vec<i64> = Vec::new();
    for &c in bmap.iter() {
        tokens.push(c.to_string());
        ttypes.push(1); // NORMAL
    }
    let bpe_words = [
        "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or", "te", "of",
        "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le",
        "the", "and", "ing", "ent", "ion", "for", "that", "with", "this", "from", "fn", "let",
        "mut", "pub", "impl", "struct", "return", "Vec", "Option", "Result", "Ġthe", "Ġand",
        "Ġfor", "Ġfn", "Ġlet", "Ġmut", "Ġreturn", "Ġworld", "Ġhello", "ĊĊ", "ĠĠ", "ĠĠĠĠ",
    ];
    let mut merges: Vec<String> = Vec::new();
    // Add simple pairwise merges so bpe_word exercises multi-step heap merging.
    let pairs = [
        ("t", "h"),
        ("h", "e"),
        ("i", "n"),
        ("e", "r"),
        ("a", "n"),
        ("r", "e"),
        ("o", "n"),
        ("a", "t"),
        ("e", "n"),
        ("n", "d"),
        ("t", "i"),
        ("e", "s"),
        ("o", "r"),
        ("t", "e"),
        ("o", "f"),
        ("e", "d"),
        ("i", "s"),
        ("i", "t"),
        ("a", "l"),
        ("a", "r"),
        ("s", "t"),
        ("t", "o"),
        ("n", "t"),
        ("n", "g"),
        ("s", "e"),
        ("h", "a"),
        ("a", "s"),
        ("o", "u"),
        ("i", "o"),
        ("l", "e"),
        ("th", "e"),
        ("an", "d"),
        ("in", "g"),
        ("en", "t"),
        ("io", "n"),
        ("f", "n"),
        ("l", "e"),
        ("le", "t"),
        ("Ġ", "the"),
        ("Ġ", "and"),
        ("Ġ", "fn"),
        ("Ġ", "let"),
        ("Ċ", "Ċ"),
        ("Ġ", "Ġ"),
        ("ĠĠ", "ĠĠ"),
    ];
    for w in bpe_words {
        tokens.push(w.to_string());
        ttypes.push(1);
    }
    for (a, b) in pairs {
        merges.push(format!("{a} {b}"));
    }
    let specials_base: &[(&str, i64)] = &[
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<|endoftext|>", 3),
        ("<think>", 4),
        ("</think>", 4),
        ("<tool_call>", 4),
        ("</tool_call>", 4),
        ("<tool_response>", 4),
        ("</tool_response>", 4),
        ("<｜end▁of▁sentence｜>", 3),
    ];
    for &(s, ty) in specials_base.iter().chain(extra_specials.iter()) {
        tokens.push(s.to_string());
        ttypes.push(ty);
    }
    for k in 0..80 {
        tokens.push(format!("<|extra_{k}|>"));
        ttypes.push(3);
    }
    let md = HashMap::from([
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::Str(pre.into())),
        (
            "tokenizer.ggml.tokens".into(),
            Meta::Array(tokens.into_iter().map(Meta::Str).collect()),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            Meta::Array(ttypes.into_iter().map(Meta::Int).collect()),
        ),
        (
            "tokenizer.ggml.merges".into(),
            Meta::Array(merges.into_iter().map(Meta::Str).collect()),
        ),
    ]);
    Tokenizer::from_metadata(&md).unwrap()
}

/// Reference encode using `partition_multipass` + uncached per-word BPE allocations
/// (mirrors the pre-v0.5.11 implementation for bit-exact parity and micro-benchmarking).
fn encode_reference(tok: &Tokenizer, text: &str, parse_special: bool) -> Vec<Token> {
    let mut out = Vec::new();
    if !text.is_empty() {
        for (fi, frag) in tok
            .partition_multipass(text, parse_special)
            .into_iter()
            .enumerate()
        {
            match frag {
                Frag::Text(s) => {
                    if tok.pre == PreType::Spm {
                        tok.spm(s, fi == 0 && tok.add_space_prefix, &mut out);
                    } else {
                        bpe_reference(tok, s, &mut out);
                    }
                }
                Frag::Tok(t, _) => out.push(t),
            }
        }
    }
    out
}

fn bpe_reference(tok: &Tokenizer, text: &str, out: &mut Vec<Token>) {
    let cpts: Vec<u32> = text.chars().map(|c| c as u32).collect();
    let lens = if tok.pre == PreType::MiniCpm5 {
        unicode::split_minicpm5(&cpts)
    } else {
        unicode::split_qwen(&cpts, tok.pre != PreType::Qwen2)
    };
    let bmap = unicode::byte_to_cpt_table();
    let mut start = 0usize;
    let mut word = String::new();
    for len in lens {
        word.clear();
        for &c in &cpts[start..start + len] {
            let mut b = [0u8; 4];
            for &x in char::from_u32(c).unwrap().encode_utf8(&mut b).as_bytes() {
                word.push(bmap[x as usize]);
            }
        }
        start += len;
        if matches!(tok.pre, PreType::Qwen4 | PreType::MiniCpm5) {
            if let Some(&id) = tok.token_to_id.get(&word) {
                out.push(id);
                continue;
            }
        }
        #[derive(Clone, Copy)]
        struct Sym {
            prev: i32,
            next: i32,
            start: usize,
            n: usize,
        }
        let mut syms: Vec<Sym> = Vec::with_capacity(word.len());
        for (i, ch) in word.char_indices() {
            syms.push(Sym {
                prev: syms.len() as i32 - 1,
                next: -1,
                start: i,
                n: ch.len_utf8(),
            });
        }
        let ns = syms.len();
        for (i, s) in syms.iter_mut().enumerate() {
            s.next = if i + 1 == ns { -1 } else { i as i32 + 1 };
        }
        let mut heap: BinaryHeap<Reverse<(u32, i32, i32, usize)>> = BinaryHeap::new();
        let rank = |a: &str, b: &str| match (tok.token_to_id.get(a), tok.token_to_id.get(b)) {
            (Some(&x), Some(&y)) => tok.ranks.get(&(x, y)).copied(),
            _ if !tok.ranks_str.is_empty() => {
                tok.ranks_str.get(&(a.to_string(), b.to_string())).copied()
            }
            _ => None,
        };
        let push = |heap: &mut BinaryHeap<Reverse<(u32, i32, i32, usize)>>,
                    syms: &[Sym],
                    l: i32,
                    r: i32| {
            if l < 0 || r < 0 {
                return;
            }
            let (a, b) = (syms[l as usize], syms[r as usize]);
            if let Some(rk) = rank(&word[a.start..a.start + a.n], &word[b.start..b.start + b.n]) {
                heap.push(Reverse((rk, l, r, a.n + b.n)));
            }
        };
        for i in 1..ns {
            push(&mut heap, &syms, i as i32 - 1, i as i32);
        }
        while let Some(Reverse((_, l, r, size))) = heap.pop() {
            let (ls, rs) = (syms[l as usize], syms[r as usize]);
            if ls.n == 0 || rs.n == 0 || ls.next != r || ls.n + rs.n != size {
                continue;
            }
            syms[l as usize].n += rs.n;
            syms[r as usize].n = 0;
            syms[l as usize].next = rs.next;
            if rs.next >= 0 {
                syms[rs.next as usize].prev = l;
            }
            let lp = syms[l as usize].prev;
            let ln = syms[l as usize].next;
            push(&mut heap, &syms, lp, l);
            push(&mut heap, &syms, l, ln);
        }
        let mut i: i32 = if ns > 0 { 0 } else { -1 };
        while i >= 0 {
            let s = syms[i as usize];
            i = s.next;
            if s.n == 0 {
                continue;
            }
            let t = &word[s.start..s.start + s.n];
            if let Some(&id) = tok.token_to_id.get(t) {
                out.push(id);
            }
        }
    }
}

#[test]
fn single_pass_partition_bit_exact_parity_with_overlaps_and_unicode() {
    // Adversarial overlapping special tokens where shorter tokens start BEFORE longer ones,
    // plus cascading chains (m3 beats m2 which would have beaten m1), duplicates, and prefixes.
    let adversarial: &[(&str, i64)] = &[
        ("<|", 4),
        ("|>", 4),
        ("im_start", 4),
        ("start|><|", 4),
        ("ab", 4),
        ("bcdef", 4),
        ("bcd", 4),
        ("cde", 4),
        ("bcde", 4),
        ("defgh", 4),
        ("<think>", 3), // duplicate text with different attr/id
        ("[EOS]", 3),
        ("[E", 4),
    ];
    let prompts = [
        "<|im_start|>system\nYou are a coding assistant.<|im_end|>\n<|im_start|>user\nWrite Rust: `fn f<T: Ord>(v: &mut Vec<Option<T>>) -> bool { a < b && c <= d }` 🚀🦙🔥👨‍👩‍👧‍👦 日本語 한국어 العربية e\u{0301}<|im_end|>\n<|im_start|>assistant\n<think>\nConsidering `<|im_start|>` and `<tool_call>` inside thinking...\n</think>\n<tool_call>\n<function=read>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
        // Direct overlap tests:
        "abcdef xyzabcdefqrs abcdefgh xyzabcdefghqrs",
        "<|im_start|><|im_end|><|im_start|><|<|im_star<|im_start|>start|><|im_end|>",
        "ab bcdef abcdef abcdefgh abcdexyz [EOS] [E [EO [EOS][E",
        "<think></think><think><tool_call></tool_call><｜end▁of▁sentence｜><<||>>",
        "no special tokens at all! just code: <div>a < b && x > y</div> 1234567890",
        "",
        "<|im_start|>",
    ];

    for pre in ["qwen2", "qwen35", "qwen4", "minicpm5"] {
        let tok = build_synthetic_bpe_tokenizer(pre, adversarial);
        for prompt in prompts {
            for parse_special in [true, false] {
                let fast_frags = tok.partition(prompt, parse_special);
                let ref_frags = tok.partition_multipass(prompt, parse_special);
                assert_eq!(
                    fast_frags, ref_frags,
                    "partition mismatch for pre={pre} parse_special={parse_special} prompt={prompt:?}"
                );
                let fast_ids = tok.encode(prompt, false, parse_special);
                let ref_ids = encode_reference(&tok, prompt, parse_special);
                assert_eq!(
                    fast_ids, ref_ids,
                    "encode mismatch for pre={pre} parse_special={parse_special}"
                );
                // Verify encode_cuts matches encode and records exact offsets
                let mut cuts: Vec<usize> = prompt
                    .match_indices("<|im_start|>")
                    .map(|(i, _)| i)
                    .chain(prompt.match_indices("<|im_end|>").map(|(i, _)| i))
                    .collect();
                cuts.sort_unstable();
                cuts.dedup();
                let (cut_ids, cut_at) = tok.encode_cuts(prompt, false, parse_special, &cuts);
                assert_eq!(cut_ids, fast_ids);
                if parse_special {
                    let im_start = tok.token_id("<|im_start|>").unwrap();
                    let im_end = tok.token_id("<|im_end|>").unwrap();
                    for (&off, &idx) in cuts.iter().zip(cut_at.iter()) {
                        if let Some(ti) = idx {
                            let expected = if prompt[off..].starts_with("<|im_start|>") {
                                im_start
                            } else {
                                im_end
                            };
                            assert_eq!(cut_ids[ti], expected);
                        }
                    }
                }
            }
        }
    }

    // Also test against the real Ornith GGUF if present on this machine.
    if let Some(tok) = load() {
        for prompt in prompts {
            for parse_special in [true, false] {
                assert_eq!(
                    tok.partition(prompt, parse_special),
                    tok.partition_multipass(prompt, parse_special)
                );
                assert_eq!(
                    tok.encode(prompt, false, parse_special),
                    encode_reference(&tok, prompt, parse_special)
                );
            }
        }
    }
}

#[test]
fn single_pass_partition_and_bpe_scratch_microbench() {
    use std::time::Instant;
    // Build a realistic 128 KB multi-turn Qwen prompt with code, Unicode, emojis, and special tokens.
    let turn = "<|im_start|>user\nPlease analyze `fn process<T: Clone>(items: &[Option<T>]) -> Vec<T>` with a < b && c <= d, Unicode 日本語 🚀🦙, and tool output.<|im_end|>\n<|im_start|>assistant\n<think>\nChecking the algorithm complexity, edge cases, and boundary conditions for the loop.\n</think>\nHere is the implementation:\n```rust\npub fn process<T: Clone>(items: &[Option<T>]) -> Vec<T> {\n    items.iter().filter_map(|x| x.clone()).collect()\n}\n```\n<tool_call>\n<function=read>\n<parameter=path>\ncrates/tokenizer/src/lib.rs\n</parameter>\n</function>\n</tool_call><|im_end|>\n";
    let mut prompt = String::with_capacity(131_072);
    while prompt.len() < 128 * 1024 {
        prompt.push_str(turn);
    }

    let tok = build_synthetic_bpe_tokenizer("qwen35", &[]);
    // Bit-exact check on the full 128 KB prompt
    let fast_frags = tok.partition(&prompt, true);
    let ref_frags = tok.partition_multipass(&prompt, true);
    assert_eq!(fast_frags, ref_frags);

    let iters = 10;
    let t0 = Instant::now();
    for _ in 0..iters {
        let f = tok.partition_multipass(&prompt, true);
        std::hint::black_box(f.len());
    }
    let old_part = t0.elapsed();

    let t1 = Instant::now();
    for _ in 0..iters {
        let f = tok.partition(&prompt, true);
        std::hint::black_box(f.len());
    }
    let new_part = t1.elapsed();

    let speedup = old_part.as_secs_f64() / new_part.as_secs_f64().max(1e-9);
    eprintln!(
        "tokenizer partition 128KB x{iters}: multipass={old_part:?}, single_pass={new_part:?}, speedup={speedup:.2}x"
    );
    assert!(
        speedup >= 2.0,
        "expected >=2x partition speedup, got {speedup:.2}x (old={old_part:?}, new={new_part:?})"
    );

    // Full encode benchmark (partition + BPE scratch vs multipass + per-word allocs)
    let ref_ids = encode_reference(&tok, &prompt, true);
    let fast_ids = tok.encode(&prompt, false, true);
    assert_eq!(fast_ids, ref_ids);

    let enc_iters = 5;
    let t2 = Instant::now();
    for _ in 0..enc_iters {
        let ids = encode_reference(&tok, &prompt, true);
        std::hint::black_box(ids.len());
    }
    let old_enc = t2.elapsed();

    let t3 = Instant::now();
    for _ in 0..enc_iters {
        let ids = tok.encode(&prompt, false, true);
        std::hint::black_box(ids.len());
    }
    let new_enc = t3.elapsed();

    let enc_speedup = old_enc.as_secs_f64() / new_enc.as_secs_f64().max(1e-9);
    eprintln!(
        "tokenizer full encode 128KB x{enc_iters}: old={old_enc:?}, new={new_enc:?}, speedup={enc_speedup:.2}x"
    );
    assert!(
        enc_speedup >= 1.5,
        "expected >=1.5x full encode speedup, got {enc_speedup:.2}x (old={old_enc:?}, new={new_enc:?})"
    );
}

#[test]
fn memo_exact_across_fragments_and_fixtures() {
    assert_eq!(
        std::mem::size_of::<MemoEntry>() * BpeMemo::SLOTS,
        128 * 1024
    );
    assert_eq!(BpeMemo::new(false).0.capacity(), 0);
    let mut vocab: Vec<_> = unicode::byte_to_cpt_table()
        .iter()
        .map(|c| Meta::Str(c.to_string()))
        .collect();
    vocab.extend(["ab", "abc", "<|im_start|>"].map(|s| Meta::Str(s.into())));
    let mut tok = load().unwrap_or_else(|| {
        Tokenizer::from_metadata(&HashMap::from([
            ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Meta::Str("qwen35".into())),
            ("tokenizer.ggml.tokens".into(), Meta::Array(vocab)),
            (
                "tokenizer.ggml.merges".into(),
                Meta::Array(vec![Meta::Str("a b".into())]),
            ),
        ]))
        .unwrap()
    });
    let mut text =
        "abc aba 🧑🏽‍💻 e\u{301} 波\n<|im_start|>user\n## Test\n```rs\nfn f() {}\n```\n".repeat(64);
    for line in include_str!("../tests/fixtures/qwen35_llama_tokenize.jsonl").lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        text.push_str(v["text"].as_str().unwrap());
        text.push('\n');
    }
    for pre in [
        PreType::Qwen2,
        PreType::Qwen35,
        PreType::Qwen4,
        PreType::MiniCpm5,
        PreType::Llama3,
    ] {
        tok.pre = pre;
        for sp in [true, false] {
            let plain = tok.encode_inner(&text, sp, sp, false);
            assert_eq!(tok.encode(&text, sp, sp), plain);
            assert_eq!(tok.encode_cuts(&text, sp, sp, &[0, 2048]).0, plain);
        }
    }
}

#[test]
#[ignore = "release microbenchmark requires OXE_TOKENIZER_GGUF"]
fn memo_bench() {
    let tok = load().expect("supply a BPE vocabulary");
    for size in [32768usize, 131072] {
        let src = include_str!("lib.rs");
        let unit = tok.encode(src, false, false);
        let ids = unit.repeat(size.div_ceil(unit.len()));
        let input = tok.decode(&ids[..size], true);
        let input = input.as_str();
        let expected = tok.encode_inner(input, false, false, false);
        assert_eq!(expected.len(), size);
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..21 {
            for i in [round % 2, 1 - round % 2] {
                let now = std::time::Instant::now();
                let ids = tok.encode_inner(input, false, false, i == 1);
                times[i].push(now.elapsed().as_micros());
                assert_eq!(ids, expected);
            }
        }
        for t in &mut times {
            t.sort_unstable();
        }
        eprintln!(
            "{:?} {} bytes {} tokens: {} -> {} us ({:.2}x)",
            tok.pre,
            input.len(),
            expected.len(),
            times[0][10],
            times[1][10],
            times[0][10] as f64 / times[1][10] as f64
        );
    }
}

#[test]
fn lazy_healing_index_excludes_specials() {
    let tok = build_synthetic_bpe_tokenizer("minicpm5", &[("the_special", 4)]);
    let tokens = tok.encode("th", false, false);
    assert!(tok.heal_index.get().is_none());
    let last = *tokens.last().unwrap();
    let candidates = tok.healing_candidates(last);
    assert!(candidates.iter().any(|p| p.bytes == b"the"));
    assert!(candidates.iter().all(|p| p.bytes != b"the_special"));
    assert!(tok.heal_index.get().is_some());
    assert_eq!(tok.encode("th", false, false), tokens);
}
