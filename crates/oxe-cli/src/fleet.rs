//! Advisory fingerprints of completed requests. Never used for KV admission.
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

const BLOCK: usize = 4096;
const LIMIT: usize = 128;
const TTL: Duration = Duration::from_secs(60);

#[derive(Deserialize)]
struct Prompt<'a> {
    #[serde(borrow)]
    messages: Option<&'a RawValue>,
    #[serde(borrow)]
    prompt: Option<&'a RawValue>,
    #[serde(borrow)]
    input: Option<&'a RawValue>,
    #[serde(borrow)]
    system: Option<&'a RawValue>,
    #[serde(borrow)]
    instructions: Option<&'a RawValue>,
    #[serde(borrow)]
    tools: Option<&'a RawValue>,
    cache_prompt: Option<bool>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Prefix {
    pub model: String,
    pub epoch: u64,
    pub blocks: Vec<String>,
    pub ttl_ms: u64,
    #[serde(skip, default = "Instant::now")]
    pub observed: Instant,
}

impl Prefix {
    pub fn build(body: &[u8], path: &str, model: &str, mode: &str) -> Option<Self> {
        if body.len() < BLOCK
            || !matches!(
                path,
                "/v1/messages" | "/v1/chat/completions" | "/v1/completions" | "/v1/responses"
            )
        {
            return None;
        }
        let p: Prompt = serde_json::from_slice(body).ok()?;
        if p.cache_prompt == Some(false) {
            return None;
        }
        let raw = p.messages.or(p.prompt).or(p.input)?.get();
        let mut hash = Sha256::new();
        for field in [
            "oxe-prefix-v1",
            path,
            model,
            mode,
            p.system.map_or("", RawValue::get),
            p.instructions.map_or("", RawValue::get),
            p.tools.map_or("", RawValue::get),
        ] {
            hash.update((field.len() as u64).to_le_bytes());
            hash.update(field);
        }
        let mut blocks = Vec::new();
        for bytes in raw.as_bytes().as_chunks::<BLOCK>().0.iter().take(LIMIT) {
            hash.update(bytes);
            blocks.push(format!("{:x}", hash.clone().finalize())[..32].to_owned());
        }
        (!blocks.is_empty()).then(|| Self {
            model: model.into(),
            epoch: 0,
            blocks,
            ttl_ms: TTL.as_millis() as u64,
            observed: Instant::now(),
        })
    }

    fn scoped(epoch: u64, block: &str) -> String {
        let mut h = Sha256::new();
        h.update(epoch.to_le_bytes());
        h.update(block);
        format!("{:x}", h.finalize())[..32].to_owned()
    }

    pub fn bind(&mut self, epoch: u64) {
        self.epoch = epoch;
        for block in &mut self.blocks {
            *block = Self::scoped(epoch, block);
        }
    }

    pub fn live(&self, epoch: Option<u64>) -> bool {
        self.epoch != 0
            && Some(self.epoch) == epoch
            && self.observed.elapsed() < TTL.min(Duration::from_millis(self.ttl_ms))
            && (1..=LIMIT).contains(&self.blocks.len())
            && self
                .blocks
                .iter()
                .all(|b| b.len() == 32 && b.bytes().all(|c| c.is_ascii_hexdigit()))
    }

    pub fn estimated_hit(&self, other: &Self) -> usize {
        if self.model != other.model || other.epoch != 0 {
            return 0;
        }
        self.blocks
            .iter()
            .zip(&other.blocks)
            .take_while(|(a, b)| **a == Self::scoped(self.epoch, b))
            .count()
            * (BLOCK / 4)
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Capability {
    pub model: String,
    pub driver: String,
    pub identity: String,
    pub layers: usize,
    pub kv_bytes_per_token: u64,
    pub activation_bytes_per_token: u64,
    pub prefill_tps: f64,
    pub p95_factor: f64,
    pub context: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Greedy {
    pub model: String,
    pub prompt: Vec<u32>,
    pub temperature: f64,
    pub max_tokens: usize,
    #[serde(default)]
    pub stream: bool,
}
impl Greedy {
    pub fn valid(&self, c: &Capability) -> bool {
        self.model == c.model
            && self.temperature == 0.
            && !self.stream
            && (1..=256).contains(&self.max_tokens)
            && (1..=8192).contains(&self.prompt.len())
            && self.prompt.len() + self.max_tokens <= c.context
    }
}
#[derive(Serialize, Deserialize)]
pub struct Split {
    pub identity: String,
    pub driver: String,
    pub mid: usize,
    pub chunk: usize,
    pub tokens: usize,
}
#[derive(Serialize, Deserialize)]
pub struct Peer {
    pub addr: std::net::SocketAddr,
    pub id: String,
    pub mid: usize,
    pub chunk: usize,
    pub budget_ms: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_private_scoped_and_expiring() {
        let raw = serde_json::to_vec(
            &serde_json::json!({"messages":[{"content":"secret phrase".repeat(60000)}]}),
        )
        .unwrap();
        let build = |m, mode| Prefix::build(&raw, "/v1/messages", m, mode).unwrap();
        let mut a = build("model-q4", "strict");
        a.bind(73);
        assert!(a.live(Some(73)));
        assert!(!a.live(Some(74)));
        assert_eq!(a.blocks.len(), LIMIT);
        assert!(!serde_json::to_string(&a).unwrap().contains("secret phrase"));
        assert_eq!(a.estimated_hit(&build("model-q8", "strict")), 0);
        assert_eq!(a.estimated_hit(&build("model-q4", "turbo")), 0);
        assert_eq!(a.estimated_hit(&build("model-q4", "strict")), LIMIT * 1024);
        a.observed -= TTL;
        assert!(!a.live(Some(73)));
    }
}
