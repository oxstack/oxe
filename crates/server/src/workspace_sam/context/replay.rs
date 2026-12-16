//! Teacher-forced causal replay. No model weights or future output in the drafter.
use super::*;
use model::dflash::{
    horizon::*, merge_sam_into_candidate_tree, CandidateTree, SpecCostModel, SuffixAutomaton,
};
use sha2::{Digest, Sha256};

const CASES: [(&str,&str,&str,&str);6] = [
("fresh LRU","","Implement Rust LruCache using HashMap and VecDeque. Provide get and insert.",
r#"use std::collections::{HashMap, VecDeque};
struct LruCache { items: HashMap<String, String>, order: VecDeque<String>, capacity: usize }
impl LruCache {
    fn get(&mut self, key: &str) -> Option<&String> {
        self.order.retain(|k| k != key);
        let value = self.items.get(key)?;
        self.order.push_back(key.to_string());
        Some(value)
    }
    fn insert(&mut self, key: String, value: String) {
        self.order.retain(|k| k != &key);
        self.order.push_back(key.clone());
        self.items.insert(key, value);
        if self.order.len() > self.capacity {
            if let Some(old) = self.order.pop_front() { self.items.remove(&old); }
        }
    }
}"#),
("cold edit","","Return Result instead of unwrapping.\n```rust\nfn read_config(path: &Path) -> String { std::fs::read_to_string(path).unwrap() }\n```",
"fn read_config(path: &Path) -> std::io::Result<String> {\n    std::fs::read_to_string(path)\n}"),
("warm edit","fn load_user(id: UserId) -> Result<User, StoreError> {\n    let record = store.lookup(id)?;\n    Ok(User::from(record))\n}","Rename lookup to lookup_cached. Return only the function.",
"fn load_user(id: UserId) -> Result<User, StoreError> {\n    let record = store.lookup_cached(id)?;\n    Ok(User::from(record))\n}"),
("refactor","","Rename send to dispatch in both files.\nsrc/api.rs: pub fn send(event: Event) -> Result<(), Error> { queue.send(event) }\nsrc/main.rs: api::send(event)?;",
"--- src/api.rs\n-pub fn send(event: Event) -> Result<(), Error> { queue.send(event) }\n+pub fn dispatch(event: Event) -> Result<(), Error> { queue.send(event) }\n--- src/main.rs\n-api::send(event)?;\n+api::dispatch(event)?;"),
("tool","","Tool schema: read_file(path: string, start_line: number, end_line: number). Read src/workspace_sam.rs lines 10 to 40.",
r#"{"name":"read_file","arguments":{"path":"src/workspace_sam.rs","start_line":10,"end_line":40}}"#),
("prose","","Describe why a cache needs an eviction policy in plain English.",
"A cache keeps frequently used data close at hand. When the cache fills up, an eviction policy decides what to remove so there is room for new data."),
];

// Split ASCII words, underscores and punctuation, preserving a leading space.
fn encode(mut s: &str, pieces: &mut Vec<String>) -> Vec<u32> {
    let mut out = Vec::new();
    while !s.is_empty() {
        let skip = usize::from(s.starts_with(' ') && s.len() > 1);
        let len = skip
            + s[skip..]
                .bytes()
                .take_while(u8::is_ascii_alphanumeric)
                .count()
                .max(1);
        let (piece, rest) = s.split_at(len);
        let id = pieces.iter().position(|p| p == piece).unwrap_or_else(|| {
            pieces.push(piece.into());
            pieces.len() - 1
        });
        out.push(id as u32);
        s = rest;
    }
    out
}

#[test]
fn magic3_replay() {
    replay(None);
}

#[test]
#[ignore = "requires OXE_TEST_MODEL for its tokenizer"]
fn magic3_bpe_replay() {
    let tok = tokenizer::Tokenizer::from_gguf(std::env::var("OXE_TEST_MODEL").unwrap()).unwrap();
    replay(Some(&tok));
}

fn replay(tokenizer: Option<&tokenizer::Tokenizer>) {
    let vocab = tokenizer.map(Lexicon::build);
    for (case, history, prompt, answer) in CASES {
        let mut pieces = Vec::new();
        let mut tokens = |s: &str| match tokenizer {
            Some(tok) => tok.encode(s, false, false),
            None => encode(s, &mut pieces),
        };
        let prior = tokens(history);
        let prompt = tokens(prompt);
        let target = tokens(answer);
        let fallback = Lexicon(
            pieces.iter().map(|s| fingerprint(s.as_bytes())).collect(),
            Vec::new(),
        );
        let lex = vocab.as_ref().unwrap_or(&fallback);
        for v2 in [false, true] {
            let mut workspace = CompactSam::default();
            workspace.observe_stream(&prior, true);
            workspace.observe_stream(&prompt, true);
            let mut live = SuffixAutomaton::new();
            live.extend_slice(&prompt[..prompt.len() - 1]);
            let mut budget = AdaptiveTreeBudget::default();
            let cost = SpecCostModel::new();
            let mut result = Vec::new();
            let (mut steps, mut accepted, mut context) = (0, 0, 0);
            while result.len() < target.len() {
                let anchor = result.last().copied().unwrap_or(*prompt.last().unwrap());
                // Live SAM is pre-anchor. Reconstruct from committed history only.
                let mut tail = live.tokens().to_vec();
                tail.push(anchor);
                let hints = if v2 {
                    workspace.fusion(lex, &tail, 15)
                } else {
                    workspace.query_tree_branches(&tail, 4, 2, 15)
                };
                let mut c = CandidateTree::root_only(anchor);
                // Fixed causal stand-in for one neural branch: latest bigram successor.
                let mut par = 0;
                for step in 1..=7 {
                    let Some(pair) = tail.windows(2).rev().find(|w| w[0] == c.tokens[par]) else {
                        break;
                    };
                    par = c.push(par, pair[1], 0.55f32.powi(step)).unwrap();
                }
                let primary = c.tokens[1..c.len].to_vec();
                let mut src = FusionSources::neural(&c);
                let refs: Vec<_> = hints.iter().map(|(n, v)| (*n, v.as_slice())).collect();
                src.workspace(&mut c, &refs);
                merge_sam_into_candidate_tree(&live, anchor, 2, FUSION_HINT_CAP, &mut c);
                let t = budget.select(&c, 16, &src, |n, s| cost.horizon_verify_ms(n, s));
                let tree = model::spec_tree::Tree::from_graph(
                    &t.tokens.map(|v| v as i32)[..t.len],
                    &t.parents[..t.len],
                )
                .unwrap();
                let mut next = target[result.len()..].iter();
                let path = tree.walk(|_, _| next.next().copied().unwrap_or(u32::MAX));
                budget.observe(&t, path.lanes());
                let hit = path.lanes().len() - 1;
                accepted += hit;
                context += hit
                    - primary
                        .iter()
                        .zip(path.output())
                        .take(hit)
                        .take_while(|(a, b)| a == b)
                        .count();
                steps += 1;
                if !result.is_empty() {
                    workspace.observe_stream(&[anchor], false);
                }
                workspace.observe_stream(&path.output()[..hit], false);
                live.extend(anchor);
                live.extend_slice(&path.output()[..hit]);
                result.extend_from_slice(
                    &path.output()[..path.output().len().min(target.len() - result.len())],
                );
            }
            let bytes = match tokenizer {
                Some(tok) => tok.decode_bytes(&result, false),
                None => result
                    .iter()
                    .flat_map(|&id| pieces[id as usize].bytes())
                    .collect(),
            };
            assert_eq!(bytes, answer.as_bytes());
            eprintln!(
                "{case} v2={v2} steps={steps} accepted={accepted} context={context} sha={:x}",
                Sha256::digest(bytes)
            );
        }
    }
}
