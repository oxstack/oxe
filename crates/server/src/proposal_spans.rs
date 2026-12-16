//! Request-local target-token trie. All scores are scheduling features only.
use model::dflash::CandidateTree;

pub const MAX_EDGES: usize = 64;
pub const MAX_ROWS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Sam,
    Workspace,
    Edit,
    Episodic,
    DFlash2,
    DSpark,
    History,
}

impl Source {
    pub fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// Identity supplied by the loader. Epoch must change on any target, vocabulary
/// or draft checkpoint change, even for two checkpoints of equal shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub epoch: u64,
    pub tokenizer: u64,
    pub neural: Source,
    pub checkpoint: u64,
    pub vocab: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub parent: usize,
    pub token: u32,
    pub depth: usize,
    pub source: Source,
    /// Conditional on this exact parent prefix.
    pub confidence: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Node {
    pub parent: usize,
    pub token: u32,
    pub depth: usize,
    pub sources: u8,
    pub confidence: f32,
    pub suffix: [u32; 3],
}

pub struct Trie {
    pub(super) binding: Binding,
    pub(super) nodes: Vec<Node>,
}

impl Trie {
    pub fn new(binding: Binding, history: &[u32], root: u32) -> Option<Self> {
        if !matches!(binding.neural, Source::DSpark | Source::DFlash2)
            || binding.vocab > i32::MAX as usize
            || root as usize >= binding.vocab
        {
            return None;
        }
        let mut nodes = Vec::with_capacity(MAX_EDGES + 1);
        let mut suffix = [u32::MAX; 3];
        let tail = &history[history.len().saturating_sub(2)..];
        suffix[2 - tail.len()..2].copy_from_slice(tail);
        suffix[2] = root;
        nodes.push(Node {
            parent: 0,
            token: root,
            depth: 0,
            sources: 0,
            confidence: 1.,
            suffix,
        });
        Some(Self { binding, nodes })
    }

    /// Opaque build-local matching key. Never use to authorize prefix reuse.
    pub fn trace_key(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (
            self.binding.epoch,
            self.binding.tokenizer,
            self.binding.neural.bit(),
            self.binding.checkpoint,
            self.binding.vocab,
        )
            .hash(&mut h);
        for n in &self.nodes {
            (n.parent, n.sources, n.depth, n.suffix).hash(&mut h);
        }
        h.finish()
    }

    pub fn insert(&mut self, binding: Binding, e: Edge) -> Option<usize> {
        let p = *self.nodes.get(e.parent)?;
        if binding != self.binding
            || e.depth != p.depth + 1
            || e.depth >= MAX_ROWS
            || e.token as usize >= binding.vocab
            || !(0.0..=1.0).contains(&e.confidence)
            || (matches!(e.source, Source::DFlash2 | Source::DSpark) && e.source != binding.neural)
        {
            return None;
        }
        if let Some(i) = self.child(e.parent, e.token) {
            let node = &mut self.nodes[i];
            node.sources |= e.source.bit();
            node.confidence = node.confidence.max(e.confidence);
            return Some(i);
        }
        let i = self.nodes.len();
        if i > MAX_EDGES {
            return None;
        }
        self.nodes.push(Node {
            parent: e.parent,
            token: e.token,
            depth: e.depth,
            sources: e.source.bit(),
            confidence: e.confidence,
            suffix: [p.suffix[1], p.suffix[2], e.token],
        });
        Some(i)
    }

    pub(super) fn child(&self, parent: usize, token: u32) -> Option<usize> {
        (1..self.nodes.len())
            .find(|&i| self.nodes[i].parent == parent && self.nodes[i].token == token)
    }

    pub(super) fn import(&mut self, tree: &CandidateTree, source: Source) {
        self.import_nodes(tree, source, 0)
    }
    pub(super) fn import_hints(&mut self, tree: &CandidateTree, episodic_mask: u32) {
        self.import_nodes(tree, Source::History, episodic_mask)
    }
    fn import_nodes(&mut self, tree: &CandidateTree, source: Source, episodic_mask: u32) {
        let mut map = [None; model::dflash::TREE_DP_MAX_CAND];
        if tree.tokens[0] != self.nodes[0].token {
            return;
        }
        map[0] = Some(0);
        for i in 1..tree.len {
            let p = tree.parents[i] as usize;
            if p >= i {
                continue;
            }
            let Some(parent) = map[p] else { continue };
            let confidence =
                (tree.raw_survivals[i] / tree.raw_survivals[p].max(f32::EPSILON)).min(1.);
            let source = if episodic_mask & (1 << i) != 0 {
                Source::Episodic
            } else if i >= tree.block2_start {
                Source::DFlash2
            } else {
                source
            };
            if source == Source::History {
                if let Some(existing) = self.child(parent, tree.tokens[i]) {
                    map[i] = Some(existing);
                    continue;
                }
            }
            map[i] = self.insert(
                self.binding,
                Edge {
                    parent,
                    token: tree.tokens[i],
                    depth: tree.depth[i] as usize,
                    source,
                    confidence,
                },
            );
        }
    }

    pub fn chain(
        &mut self,
        binding: Binding,
        source: Source,
        tokens: &[u32],
        confidence: f32,
    ) -> usize {
        let mut parent = 0;
        for (n, &token) in tokens.iter().take(MAX_ROWS - 1).enumerate() {
            let Some(i) = self.insert(
                binding,
                Edge {
                    parent,
                    token,
                    depth: n + 1,
                    source,
                    confidence,
                },
            ) else {
                return n;
            };
            parent = i;
        }
        tokens.len().min(MAX_ROWS - 1)
    }
}

/// Bounded target-token continuation index for editable files. Discard text
/// after projection and require the recorded suffix at lookup (including root).
#[expect(clippy::type_complexity)]
pub struct EditIndex {
    binding: Binding,
    spans: std::collections::VecDeque<(Box<[u32]>, Box<[u32]>)>,
}

impl EditIndex {
    pub fn new(binding: Binding) -> Self {
        Self {
            binding,
            spans: std::collections::VecDeque::new(),
        }
    }
    pub fn record(
        &mut self,
        binding: Binding,
        tok: &tokenizer::Tokenizer,
        text: &str,
        range: std::ops::Range<usize>,
        suffix: &[u32],
    ) -> bool {
        if self.binding != binding || suffix.len() > 32 {
            return false;
        }
        let Some(ids) = project(tok, text, range, suffix) else {
            return false;
        };
        if self.spans.len() == 256 {
            self.spans.pop_front();
        }
        self.spans
            .push_back((suffix.into(), ids.into_boxed_slice()));
        true
    }
    pub(super) fn graft(&self, trie: &mut Trie, tail: &[u32]) {
        if self.binding != trie.binding || tail.last() != Some(&trie.nodes[0].token) {
            return;
        }
        for (_, ids) in self
            .spans
            .iter()
            .rev()
            .filter(|(s, _)| tail.ends_with(s))
            .take(2)
        {
            trie.chain(self.binding, Source::Edit, ids, 0.85);
        }
    }
}

/// Bounded edit projection. Re-encode both boundaries with the *target*
/// tokenizer. Reject merges across either seam, invalid UTF-8 boundaries,
/// special-token reinterpretations and suffixes unrelated to the live root.
pub fn project(
    tok: &tokenizer::Tokenizer,
    text: &str,
    span: std::ops::Range<usize>,
    tail: &[u32],
) -> Option<Vec<u32>> {
    if text.len() > 16384 || tail.is_empty() {
        return None;
    }
    let piece = text.get(span.clone())?;
    let before = tok.encode(&text[..span.start], false, false);
    let tokens = tok.encode(piece, false, false);
    if tokens.is_empty()
        || !before.ends_with(tail)
        || tok.decode_bytes(&tokens, false) != piece.as_bytes()
    {
        return None;
    }
    let after = tok.encode(&text[span.end..], false, false);
    let full = tok.encode(text, false, false);
    if !full.iter().eq(before.iter().chain(&tokens).chain(&after)) {
        return None;
    }
    Some(tokens.into_iter().take(MAX_ROWS - 1).collect())
}

impl Trie {
    /// DSpark adapter for its own target. Qwen4 never calls this adapter.
    pub fn dspark(&mut self, binding: Binding, draft: &model::dflash::DsparkTreeDraft) -> bool {
        if self.binding != binding
            || binding.neural != Source::DSpark
            || draft.len == 0
            || draft.len > draft.tokens.len()
            || draft.tokens[0] != self.nodes[0].token
            || (1..draft.len).any(|i| draft.parents[i] as usize >= i)
        {
            return false;
        }
        self.import(&CandidateTree::from_dspark_tree(draft), Source::DSpark);
        true
    }
}

/// Shared prefix nodes already exist in the native backbone. Offer only
/// the first novel edge, with its probability of being reached from root.
pub(super) fn first_disagreement(
    backbone: &[i32],
    reach: &[f32],
    parent: usize,
    chain: &[u32],
    conditional: f32,
) -> Option<(i32, usize, f32)> {
    for (parent, &id) in (parent..).zip(chain) {
        if backbone.get(parent + 1).copied() != Some(id as i32) {
            return Some((id as i32, parent, reach[parent] * conditional));
        }
    }
    None
}

#[test]
fn diverging_prefix_uses_parent_reach() {
    assert_eq!(
        first_disagreement(&[9, 2, 3, 4], &[1., 0.8, 0.5, 0.3], 1, &[3, 5], 0.5),
        Some((5, 2, 0.25))
    );
    assert_eq!(first_disagreement(&[9, 2], &[1., 0.8], 0, &[2], 0.5), None);
}
#[cfg(test)]
mod tests {
    use super::*;
    fn binding() -> Binding {
        Binding {
            epoch: 1,
            tokenizer: 5,
            neural: Source::DFlash2,
            checkpoint: 3,
            vocab: 1024,
        }
    }

    #[test]
    #[expect(clippy::field_reassign_with_default)]
    fn bounded_history_provenance_and_checkpoint_isolation() {
        let b = binding();
        let mut t = Trie::new(b, &[], 0).unwrap();
        t.chain(b, Source::Sam, &[1, 2], 0.5);
        t.chain(b, Source::Workspace, &[1, 2], 0.75);
        t.chain(b, Source::Episodic, &[3, 2], 0.8);
        t.chain(b, Source::DFlash2, &[1, 2], 0.6);
        assert_eq!(t.nodes.len(), 5);
        assert_ne!(t.child(1, 2), t.child(3, 2));
        assert_eq!(t.nodes[1].confidence, 0.75);
        assert_eq!(
            t.nodes[2].sources,
            Source::Workspace.bit() | Source::Sam.bit() | Source::DFlash2.bit()
        );
        for bad in [
            Binding { epoch: 2, ..b },
            Binding { tokenizer: 4, ..b },
            Binding { checkpoint: 7, ..b },
        ] {
            assert_eq!(t.chain(bad, Source::DFlash2, &[4], 1.), 0)
        }
        assert_eq!(t.chain(b, Source::DSpark, &[4], 1.), 0);
        assert_eq!(t.chain(b, Source::Edit, &[1024], 1.), 0);
        assert_eq!(t.chain(b, Source::Sam, &[1], f32::NAN), 0);
        for i in 4..100 {
            t.chain(b, Source::History, &[i], 0.55);
        }
        assert_eq!(t.nodes.len(), 65);
        assert_eq!(t.chain(b, Source::Edit, &[1, 2], 0.8), 2);

        let ds = Binding {
            neural: Source::DSpark,
            ..b
        };
        let mut spark = Trie::new(ds, &[], 0).unwrap();
        let mut draft = model::dflash::DsparkTreeDraft::default();
        draft.len = 2;
        draft.tokens[1] = 7;
        draft.parents[1] = 0;
        draft.depth[1] = 1;
        draft.survivals[1] = 0.75;
        assert!(!t.dspark(ds, &draft));
        assert!(spark.dspark(ds, &draft));
        assert_eq!(spark.nodes[1].token, 7);
    }

    #[test]
    fn qwen_target_token_seams() {
        use tokenizer::gguf_meta::Meta;
        fn convert(v: &serde_json::Value) -> Meta {
            match v {
                serde_json::Value::Array(a) => Meta::Array(a.iter().map(convert).collect()),
                serde_json::Value::String(s) => Meta::Str(s.clone()),
                serde_json::Value::Bool(b) => Meta::Bool(*b),
                _ => Meta::Int(v.as_i64().unwrap()),
            }
        }
        let data = std::process::Command::new("gzip")
            .args(["-dc", "../../tests/fixtures/qwen36-tokenizer.json.gz"])
            .output()
            .unwrap();
        assert!(data.status.success());
        let fixture: serde_json::Value = serde_json::from_slice(&data.stdout).unwrap();
        let metadata = fixture["tokenizer"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (format!("tokenizer.ggml.{k}"), convert(v)))
            .collect();
        let tok = tokenizer::Tokenizer::from_metadata(&metadata).unwrap();
        let text = "hello world!\n";
        let tail = tok.encode("hello", false, false);
        assert_eq!(
            project(&tok, text, 5..11, &tail).unwrap(),
            tok.encode(" world", false, false)
        );
        let b = Binding {
            vocab: 248320,
            ..binding()
        };
        let mut idx = EditIndex::new(b);
        assert!(idx.record(b, &tok, text, 5..11, &tail));
        let mut t = Trie::new(b, &[], *tail.last().unwrap()).unwrap();
        idx.graft(&mut t, &[7]);
        assert_eq!(t.nodes.len(), 1);
        idx.graft(&mut t, &tail);
        assert_eq!(t.nodes[1].token, tok.encode(" world", false, false)[0]);
        assert!(project(&tok, text, 5..10, &tail).is_none());
        assert!(project(&tok, text, 5..11, &[999]).is_none());
        assert!(project(&tok, "hello🌐", 5..7, &tail).is_none());
    }
}
