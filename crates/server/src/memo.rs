//! Per-server strict generation cache. Only HTTP supplies a request digest.
//! Keep response IDs, chat parsing and request timing outside the cached value.
use crate::engine::FastMode;
use crate::generate::{GenParams, GenResult, Timings};
use crate::prefix_store::Sha256;
use hyper::HeaderMap;
use std::collections::VecDeque;

const ENTRIES: usize = 64;
const ENTRY_BYTES: usize = 64 << 10;

#[derive(Default)]
pub(crate) struct Memo {
    epoch: u64,
    entries: VecDeque<(String, GenResult)>,
}

fn field(hash: &mut Sha256, bytes: &[u8]) {
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

// Length framing includes repeated and non-UTF8 headers. Never retain raw
// credentials, prompts or request bodies in cache keys.
pub(crate) fn request(headers: &HeaderMap, path: &str, query: &str, local: bool) -> Sha256 {
    let mut h = Sha256::default();
    h.update(&[local as u8]);
    field(&mut h, path.as_bytes());
    field(&mut h, query.as_bytes());
    h.update(&(headers.len() as u64).to_le_bytes());
    for (name, value) in headers {
        field(&mut h, name.as_str().as_bytes());
        field(&mut h, value.as_bytes());
    }
    h
}

pub(crate) fn key(mut digest: Sha256, gp: &GenParams, prompt: &[u32]) -> Option<String> {
    if gp.fast_mode != FastMode::Strict
        || gp.sampling.temperature != 0.0
        || gp.ephemeral
        || gp.verify
        || gp.exactness
        || !gp.cache_prompt
        || gp.snap_keep
        || gp.snap_at.is_some()
        || gp.n_predict == 0
        || gp.n_probs != 0
        || gp.json_schema.is_some()
        || gp.cancelled()
    {
        return None;
    }
    digest.update(&gp.sampling.seed.to_le_bytes());
    digest.update(&gp.n_predict.to_le_bytes());
    for t in prompt {
        digest.update(&t.to_le_bytes());
    }
    Some(digest.hex())
}

impl Memo {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.epoch = self.epoch.wrapping_add(1);
    }

    pub(crate) fn lookup(&mut self, key: &str, gp: &GenParams) -> (u64, Option<GenResult>) {
        let hit = self.entries.iter().position(|(k, _)| k == key).map(|i| {
            let entry = self.entries.remove(i).unwrap();
            let mut result = entry.1.clone();
            self.entries.push_back(entry);
            result.timings = Timings {
                mode: "strict",
                resume_src: "memo",
                cache_n: result.n_prompt,
                tokenize_ms: gp.tokenize_ms,
                render_ms: gp.render_ms,
                ..Default::default()
            };
            result
        });
        (self.epoch, hit)
    }

    pub(crate) fn insert(&mut self, epoch: u64, key: String, result: &GenResult) {
        let bytes = result
            .text
            .len()
            .saturating_add(result.stopping_word.len())
            .saturating_add(result.tokens.len().saturating_mul(4));
        if epoch != self.epoch || bytes > ENTRY_BYTES || !result.probs.is_empty() {
            return;
        }
        self.entries.retain(|(k, _)| *k != key);
        if self.entries.len() == ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back((key, result.clone()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::StopType;

    #[test]
    fn isolation_and_lru() {
        let mut gp = GenParams::default();
        gp.sampling.temperature = 0.;
        let make = |gp: &GenParams, prompt: &[u32], header: &str| {
            let mut headers = HeaderMap::new();
            headers.append("authorization", "Bearer same".parse().unwrap());
            headers.append("x-tenant", header.parse().unwrap());
            key(request(&headers, "/completion", "", false), gp, prompt)
        };
        let first = make(&gp, &[1], "one").unwrap();
        assert_ne!(make(&gp, &[1], "two").unwrap(), first);
        assert_ne!(make(&gp, &[2], "one").unwrap(), first);
        gp.sampling.seed = 11;
        assert_ne!(make(&gp, &[1], "one").unwrap(), first);
        gp.ephemeral = true;
        assert!(make(&gp, &[1], "one").is_none());
        gp.ephemeral = false;
        gp.exactness = true;
        assert!(make(&gp, &[1], "one").is_none());
        gp.exactness = false;
        gp.verify = true;
        assert!(make(&gp, &[1], "one").is_none());
        gp.verify = false;
        gp.sampling.temperature = 0.1;
        assert!(make(&gp, &[1], "one").is_none());
        gp.sampling.temperature = 0.;
        let mut memo = Memo::default();
        let mut result = GenResult {
            text: "ok".into(),
            tokens: vec![1],
            stop: StopType::None,
            stopping_word: String::new(),
            truncated: false,
            n_prompt: 1,
            n_decoded: 1,
            timings: Timings::default(),
            probs: vec![],
            reasoning_tokens: 0,
        };
        for i in 0..ENTRIES {
            memo.insert(0, i.to_string(), &result);
        }
        assert_eq!(memo.lookup("0", &gp).1.unwrap().timings.resume_src, "memo");
        memo.insert(0, first, &result);
        assert!(memo.lookup("1", &gp).1.is_none());
        assert!(memo.lookup("0", &gp).1.is_some());
        memo.clear();
        memo.insert(0, "stale".into(), &result);
        result.text = "x".repeat(ENTRY_BYTES);
        memo.insert(1, "large".into(), &result);
        assert!(memo.entries.is_empty());
    }
}
