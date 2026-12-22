//! Exercise the same public tokenizer used by Nano. The deliberately small
//! rank table makes a quadratic reference feasible for every binary word.
use tokenizer::{gguf_meta::Meta, Tokenizer};
const MERGES: [&str; 10] = [
    "ab", "ba", "aa", "bb", "aba", "bab", "abba", "aab", "12", "123",
];

fn fixture() -> Tokenizer {
    let tokens = (0..=255u8)
        .map(|b| Meta::Str(char::from(b).to_string()))
        .chain(MERGES.map(|v| Meta::Str(v.into())))
        .collect::<Vec<_>>();
    Tokenizer::from_metadata(
        &[
            ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Meta::Str("tekken-num3".into())),
            (
                "tokenizer.ggml.token_type".into(),
                Meta::Array(vec![Meta::Int(1); tokens.len()]),
            ),
            ("tokenizer.ggml.tokens".into(), Meta::Array(tokens)),
        ]
        .into(),
    )
    .unwrap()
}
fn reference(word: &str) -> Vec<u32> {
    let mut pieces: Vec<_> = word
        .as_bytes()
        .iter()
        .enumerate()
        .map(|(i, &b)| (i, i + 1, u32::from(b)))
        .collect();
    while let Some((rank, i)) = pieces
        .windows(2)
        .enumerate()
        .filter_map(|(i, p)| {
            MERGES
                .iter()
                .position(|&s| s == &word[p[0].0..p[1].1])
                .map(|rank| (rank, i))
        })
        .min()
    {
        let end = pieces.remove(i + 1).1;
        pieces[i] = (pieces[i].0, end, 256 + rank as u32);
    }
    pieces.iter().map(|p| p.2).collect()
}
#[test]
fn tekken_heap_matches_leftmost_minimum() {
    let tok = fixture();
    for len in 1..=12 {
        for bits in 0..1 << len {
            let word: String = (0..len)
                .map(|i| if bits & (1 << i) == 0 { 'a' } else { 'b' })
                .collect();
            assert_eq!(tok.encode(&word, false, false), reference(&word), "{word}");
        }
    }
}
#[test]
fn tekken_right_aligned_100k() {
    let tok = fixture();
    for prefix in ["", "1", "12"] {
        let input = format!("{prefix}{}", "123".repeat(100_000));
        let start = std::time::Instant::now();
        let ids = tok.encode(&input, false, false);
        let elapsed = start.elapsed();
        let mut expected = reference(prefix);
        expected.extend(std::iter::repeat_n(265, 100_000));
        assert!(ids == expected);
        println!(
            "{} bytes, {} tokens, {:.3} ms",
            input.len(),
            ids.len(),
            elapsed.as_secs_f64() * 1e3
        );
    }
}
