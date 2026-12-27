//! Request-local draft sources. Nothing here constrains the sampler or writes KV.
use crate::generate::GenParams;
use model::dflash::SuffixAutomaton;
use serde_json::Value;
use std::sync::OnceLock;
use tokenizer::Tokenizer;

pub fn escape_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("OXE_TOOL_ESCAPE_SAM").map_or(true, |s| switch(&s) != Some(false))
    })
}
pub fn schema_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("OXE_TOOL_SCHEMA_SPEC").map_or(true, |s| switch(&s) != Some(false))
    })
}

pub(crate) fn switch(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" => Some(false),
        "" | "1" | "on" | "true" => Some(true),
        _ => None,
    }
}

// Keep only structural text, never clone the schema or its descriptions.
pub fn templates(tools: &Value) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut budget = 16384usize;
    for tool in tools.as_array()?.iter().take(32) {
        let f = tool.get("function").unwrap_or(tool);
        let Some(raw_name) = f["name"].as_str().filter(|s| s.len() <= 128) else {
            continue;
        };
        let name = Value::from(raw_name).to_string();
        let params = &f["parameters"];
        let keys = || {
            params["required"]
                .as_array()
                .into_iter()
                .flatten()
                .take(32)
                .filter_map(|key| key.as_str().filter(|s| s.len() <= 128))
        };
        let mut push = |s: String| {
            if s.len() <= budget {
                budget -= s.len();
                out.push(s);
            }
        };
        for space in ["", " "] {
            let mut prefix = format!("{{\"name\":{space}{name},{space}\"arguments\":{space}{{");
            for (i, k) in keys().enumerate() {
                let quote = if params["properties"][k]["type"] == "string" {
                    "\""
                } else {
                    ""
                };
                let key = Value::from(k);
                let field = format!("{key}:{space}{quote}");
                if i == 0 {
                    prefix.push_str(&field);
                } else {
                    push(format!(",{space}{field}"));
                    push(format!("\",{space}{field}"));
                }
            }
            push(format!("<tool_call>\n{prefix}"));
            push(format!("[TOOL_CALLS][{prefix}"));
            push(prefix);
        }
        if !raw_name.contains(['<', '>', '\r', '\n']) {
            let opener = format!("<function={raw_name}>\n");
            let mut prefix = format!("<tool_call>\n{opener}");
            for (i, key) in keys()
                .filter(|k| !k.contains(['<', '>', '\r', '\n']))
                .enumerate()
            {
                let field = format!("<parameter={key}>\n");
                if i == 0 {
                    prefix.push_str(&field);
                }
                push(field);
            }
            push(opener);
            push(prefix);
        }
        if budget == 0 {
            break;
        }
    }
    (!out.is_empty()).then_some(out)
}

#[derive(Default)]
struct ToolCallSchemaTrie {
    // Insertion order breaks ties at ambiguous branches.
    nodes: Vec<Vec<(u32, usize)>>,
    active: Vec<usize>,
    braces: usize,
    quoted: bool,
    escaped: bool,
}
impl ToolCallSchemaTrie {
    fn insert(&mut self, ids: &[u32]) {
        if self.nodes.is_empty() {
            self.nodes.push(vec![]);
        }
        let mut node = 0;
        for &id in ids {
            if let Some(&(_, next)) = self.nodes[node].iter().find(|x| x.0 == id) {
                node = next;
            } else {
                let next = self.nodes.len();
                self.nodes.push(vec![]);
                self.nodes[node].push((id, next));
                node = next;
            }
        }
    }
    // Track viable prefixes longest first, including overlapping JSON keys.
    fn commit(&mut self, id: u32, piece: &[u8]) {
        for &b in piece {
            if self.escaped {
                self.escaped = false;
            } else if self.quoted && b == b'\\' {
                self.escaped = true;
            } else if b == b'"' && self.braces > 0 {
                self.quoted = !self.quoted;
            } else if !self.quoted {
                match b {
                    b'{' => self.braces += 1,
                    b'}' => self.braces = self.braces.saturating_sub(1),
                    _ => {}
                }
            }
        }
        if self.braces > 0 || piece.starts_with(b"<") || piece.starts_with(b"[") {
            self.active.push(0);
        }
        self.active.retain_mut(|node| {
            if let Some(&(_, next)) = self.nodes[*node].iter().find(|x| x.0 == id) {
                *node = next;
                true
            } else {
                false
            }
        });
    }
    fn draft(&self, cap: usize, out: &mut Vec<u32>) {
        let Some(mut node) = self.active.first().copied() else {
            return;
        };

        for _ in 0..cap {
            let Some(&(id, next)) = self.nodes[node].first() else {
                break;
            };
            out.push(id);
            node = next;
        }
    }
}

struct ToolEscapeSam(SuffixAutomaton);
impl ToolEscapeSam {
    fn new(tok: &Tokenizer, prompt: &[u32]) -> Self {
        // Bound both token visits and expanded bytes, even for long vocabulary pieces.
        let mut bytes = Vec::new();
        for &id in prompt.iter().rev().take(3072) {
            let piece = tok.piece(id, true);
            if bytes.len() + piece.len() > 8192 {
                break;
            }
            bytes.extend(piece.into_iter().rev());
        }
        bytes.reverse();
        let escaped = Value::from(String::from_utf8_lossy(&bytes).as_ref()).to_string();
        let ids = tok.encode(&escaped[1..escaped.len() - 1], false, false);
        let mut sam = SuffixAutomaton::new();
        sam.extend_slice(&ids[ids.len().saturating_sub(65536)..]);
        Self(sam)
    }
}

#[derive(Default, Clone, Copy, PartialEq)]
enum Field {
    Old,
    New,
    #[default]
    Other,
}
struct PatchSam {
    old: SuffixAutomaton,
    field: Field,
    inside: bool,
    escaped: bool,
    key: Vec<u8>,
    pending: Option<Field>,
    count: usize,
}
impl PatchSam {
    fn new() -> Self {
        Self {
            old: SuffixAutomaton::new(),
            field: Field::Other,
            inside: false,
            escaped: false,
            key: vec![],
            pending: None,
            count: 0,
        }
    }
    // Parse across token boundaries. A token containing either delimiter
    // cannot be copied as a standalone part of the string's contents.
    fn commit(&mut self, id: u32, piece: &[u8]) {
        let mut whole = self.inside;
        for &b in piece {
            if self.inside {
                if self.escaped {
                    self.escaped = false;
                } else if b == b'\\' {
                    self.escaped = true;
                } else if b == b'"' {
                    whole = false;
                    self.inside = false;
                    continue;
                }
                if self.key.len() < 11 {
                    self.key.push(b);
                }
            } else if b == b'"' {
                self.field = self.pending.take().unwrap_or_default();
                if self.field == Field::Old {
                    self.old.reset();
                }
                self.key.clear();
                self.inside = true;
                self.count = 0;
            } else if b == b':' {
                self.pending = Some(match self.key.as_slice() {
                    b"old_string" | b"old_text" | b"search" => Field::Old,
                    b"new_string" | b"new_text" | b"replace" => Field::New,
                    _ => Field::Other,
                });
            } else if !b.is_ascii_whitespace() {
                self.pending = None;
            }
        }
        if whole {
            if self.field == Field::Old && self.old.len() < 65536 {
                self.old.extend(id);
            }
            self.count += 1;
        }
    }
}

pub struct ToolSam {
    copies: Option<(ToolEscapeSam, PatchSam)>,
    schema: ToolCallSchemaTrie,
    draft: Vec<u32>,
    think_markers: [Option<(u32, u32)>; 3],
    thinking_until: Option<u32>,
}
impl ToolSam {
    pub fn new(tok: &Tokenizer, prompt: &[u32], p: &GenParams) -> Self {
        let mut schema = ToolCallSchemaTrie::default();
        if let Some(templates) = &p.tool_templates {
            for s in templates.iter() {
                schema.insert(&tok.encode(s, false, true));
            }
        }
        let pair = |open, close| tok.token_id(open).zip(tok.token_id(close));
        let think_markers = [
            p.thinking_markers.as_ref().map(|m| (m.start, m.end)),
            pair("<think>", "</think>"),
            pair("[THINK]", "[/THINK]"),
        ];
        let thinking_until = if let Some(markers) = &p.thinking_markers {
            markers.opened.then_some(markers.end)
        } else {
            // Some templates prefill the opener, usually followed by whitespace.
            prompt
                .iter()
                .rev()
                .take(8)
                .find(|&&id| !tok.piece(id, true).iter().all(u8::is_ascii_whitespace))
                .and_then(|&id| {
                    think_markers
                        .iter()
                        .flatten()
                        .find_map(|&(start, end)| (id == start).then_some(end))
                })
        };
        Self {
            copies: p
                .tool_escape_sam
                .then(|| (ToolEscapeSam::new(tok, prompt), PatchSam::new())),
            schema,
            draft: Vec::with_capacity(25),
            think_markers,
            thinking_until,
        }
    }
    pub fn commit(&mut self, tok: &Tokenizer, id: u32) {
        if let Some(end) = self.thinking_until {
            if id == end {
                self.thinking_until = None;
            }
            return;
        }
        if let Some(&(_, end)) = self
            .think_markers
            .iter()
            .flatten()
            .find(|&&(start, _)| id == start)
        {
            self.thinking_until = Some(end);
            return;
        }
        let piece = tok.piece(id, true);
        if !self.schema.nodes.is_empty() {
            self.schema.commit(id, &piece);
        }
        if let Some((_, patch)) = &mut self.copies {
            patch.commit(id, &piece);
        }
    }
    /// Serve serial requests and solo batch ticks with the same strict
    /// verification, live-copy priority and per-stage accounting.
    pub fn verify(
        &mut self,
        engine: &mut impl crate::engine::Engine,
        history: &[u32],
        depth: usize,
        remaining: usize,
        controls: crate::engine::FastMode,
        copy: bool,
    ) -> crate::engine::Result<Option<crate::engine::VerifiedBlock>> {
        let cap = depth
            .min(engine.linear_draft_limit())
            .min(engine.n_ctx().saturating_sub(engine.n_past() + 1))
            .min(remaining)
            .min(24);
        let Some(block) = self.propose(history, cap) else {
            return Ok(None);
        };
        if engine.prefer_live_sam(block[0], cap) {
            return Ok(None);
        }
        let before = engine.spec_counters().0;
        if controls.is_fast() {
            engine.set_decode_mode(crate::engine::FastMode::Strict);
        }
        let result = engine.decode_linear(block, false);
        if controls.is_fast() {
            engine.select_decode_mode(controls, copy)?;
        }
        let verified = result?;
        if let Some(v) = &verified {
            let measured = engine.spec_counters().0.saturating_sub(before);
            let proposed = if measured == 0 {
                (block.len() - 1) as u64
            } else {
                measured
            };
            crate::telemetry::tool_sam(proposed, v.extra.len() as u64);
        }
        Ok(verified)
    }

    pub fn propose(&mut self, history: &[u32], cap: usize) -> Option<&[u32]> {
        let anchor = *history.last()?;
        if cap < 2 || self.thinking_until.is_some() {
            return None;
        }
        let out = &mut self.draft;
        out.clear();
        if let Some((shadow, patch)) = &self.copies {
            if patch.inside {
                if patch.field == Field::New {
                    if patch.count == 0 {
                        out.extend(patch.old.tokens().iter().take(cap));
                    } else {
                        patch
                            .old
                            .try_draft_slice_with_match_len(history, 3, 2, cap, out);
                    }
                }
                if out.is_empty() {
                    shadow
                        .0
                        .try_draft_slice_with_match_len(history, 4, 2, cap, out);
                }
            }
        }
        if out.is_empty() {
            self.schema.draft(cap, out);
        }
        if let Some(i) = out.iter().position(|id| {
            self.think_markers
                .iter()
                .flatten()
                .any(|(start, _)| id == start)
        }) {
            out.truncate(i);
        }
        if out.len() < 2 {
            return None;
        }
        out.insert(0, anchor);
        Some(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::engine::{Engine, FastConfig, FastMode, StubEngine, StubSnapshot, VerifiedBlock};
    use crate::generate::Worker;
    use crate::tests_hotfix::synthetic_tokenizer;
    use serde_json::json;

    const SOURCE:&str="fn greet(name: &str) {\n\tlet greeting = format!(\"hello, {name}!\");\n\tprintln!(\"{greeting}\\nwelcome to the workspace\");\n}\n";

    fn copies() -> GenParams {
        GenParams {
            tool_escape_sam: true,
            ..Default::default()
        }
    }

    #[test]
    fn escaped_rust_boundary() {
        let tok = synthetic_tokenizer();
        let raw = tok.encode(SOURCE, false, false);
        let mut live = SuffixAutomaton::new();
        live.extend_slice(&raw);
        let mut tool = ToolSam::new(&tok, &raw, &copies());
        let text = format!("{{\"old_string\":{}}}", json!(SOURCE));
        let ids = tok.encode(&text, false, false);
        let n = text.find("let greeting").unwrap();
        for &id in &ids[..n] {
            tool.commit(&tok, id);
        }
        assert_eq!(
            live.try_draft_slice_with_match_len(&ids[..n], 4, 1, 15, &mut vec![]),
            None
        );
        let draft = &tool.propose(&ids[..n], 15).unwrap()[1..];
        assert_eq!(draft, &ids[n..n + 15]);
    }

    #[test]
    fn patch_reanchors_after_edit() {
        let tok = synthetic_tokenizer();
        for (old, new) in [
            ("old_string", "new_string"),
            ("old_text", "new_text"),
            ("search", "replace"),
        ] {
            let mut tool = ToolSam::new(&tok, &[], &copies());
            let prefix = format!("{{\"{old}\":{}, \"{new}\":\"", json!(SOURCE));
            let history = tok.encode(&prefix, false, false);
            for &id in &history {
                tool.commit(&tok, id);
            }
            let changed = json!(SOURCE.replace("hello", "goodbye")).to_string();
            let ids = tok.encode(&changed[1..changed.len() - 1], false, false);
            let (hits, rounds) = measure(&tok, tool, history, &ids);
            eprintln!(
                "{old} -> {new}: {hits}/{} tokens in {rounds} proposals",
                ids.len()
            );
            assert!(hits * 5 > ids.len() * 4);
        }
    }

    // Simulate a greedy verifier. Consume the accepted prefix plus one
    // target winner, even when the entire draft agreed.
    fn measure(
        tok: &Tokenizer,
        mut tool: ToolSam,
        mut history: Vec<u32>,
        ids: &[u32],
    ) -> (usize, usize) {
        let mut pos = 0;
        let mut hits = 0;
        let mut rounds = 0;
        while pos < ids.len() {
            let mut accepted = 0;
            if let Some(block) = tool.propose(&history, 15) {
                rounds += 1;
                accepted = block[1..]
                    .iter()
                    .zip(&ids[pos..])
                    .take_while(|(a, b)| a == b)
                    .count();
            }
            hits += accepted;
            let end = (pos + accepted + 1).min(ids.len());
            for &id in &ids[pos..end] {
                tool.commit(tok, id);
                history.push(id);
            }
            pos = end;
        }
        (hits, rounds)
    }

    #[test]
    fn qwen36_rust_edit() {
        let tok = crate::tests_hotfix::qwen36_tokenizer();
        let raw = tok.encode(SOURCE, false, false);
        let mut live = SuffixAutomaton::new();
        live.extend_slice(&raw);
        let start = std::time::Instant::now();
        let mut tool = ToolSam::new(&tok, &raw, &copies());
        eprintln!(
            "Qwen3.6 shadow build for {} raw tokens: {:?}",
            raw.len(),
            start.elapsed()
        );
        let prefix = format!("{{\"old_string\":{},\"new_string\":\"", json!(SOURCE));
        let history = tok.encode(&prefix, false, false);
        let mut longest = 0;
        for (i, &id) in history.iter().enumerate() {
            tool.commit(&tok, id);
            let tail = &history[..=i];
            if live
                .try_draft_slice_with_match_len(tail, 4, 1, 15, &mut vec![])
                .is_none()
            {
                if let Some(block) = tool.propose(tail, 15) {
                    let n = block[1..]
                        .iter()
                        .zip(&history[i + 1..])
                        .take_while(|(a, b)| a == b)
                        .count();
                    longest = longest.max(n);
                }
            }
        }
        eprintln!("Qwen3.6 best exact escaped burst on raw miss: {longest}");
        assert!(longest >= 10);
        // Isolate PatchSam from the escaped prompt index.
        let mut patch = ToolSam::new(&tok, &[], &copies());
        for &id in &history {
            patch.commit(&tok, id);
        }
        let changed = json!(SOURCE.replace("hello", "goodbye")).to_string();
        let full = tok.encode(&format!("{prefix}{}}}", &changed[1..]), false, false);
        let ids = full.strip_prefix(history.as_slice()).unwrap();
        let (hits, rounds) = measure(&tok, patch, history, ids);
        eprintln!(
            "Qwen3.6 patch: {hits}/{} tokens in {rounds} proposals",
            ids.len()
        );
        assert!(hits * 5 > ids.len() * 4);
    }

    pub(crate) fn schema() -> GenParams {
        let tools = json!([{"type":"function","function":{"name":"Edit","parameters":{
            "type":"object","properties":{"file_path":{"type":"string"},"old_string":{"type":"string"}},
            "required":["file_path","old_string"]}}}]);
        let mut p = crate::tests::greedy();
        p.tool_escape_sam = false;
        p.tool_templates = Some(templates(&tools).unwrap().into());
        p.n_predict = 200;
        p
    }

    #[test]
    fn schema_delimiters() {
        let tok = synthetic_tokenizer();

        for (prefix, expected) in [
            ("<tool_call>\n", "{\"name\":\"Edit\","),
            ("[TOOL_CALLS][", "{\"name\":\"Edit\","),
            ("{\"name\": \"Edit\", \"arguments\": {", "\"file_path\": \""),
            ("{\"file_path\": \"abc\", ", "\"old_string\": \""),
        ] {
            let mut tool = ToolSam::new(&tok, &[], &schema());
            let history = tok.encode(prefix, false, false);
            for &id in &history {
                tool.commit(&tok, id);
            }
            assert_eq!(
                tok.decode(&tool.propose(&history, 15).unwrap()[1..], true),
                expected
            );
        }
    }

    pub(crate) struct Target {
        pub(crate) inner: StubEngine,
        pub(crate) accepted: usize,
        pub(crate) rejected: usize,
        first_verify: Option<usize>,
    }
    impl Engine for Target {
        type Snapshot = StubSnapshot;
        fn n_ctx(&self) -> usize {
            self.inner.n_ctx()
        }
        fn n_vocab(&self) -> usize {
            self.inner.n_vocab()
        }
        fn n_past(&self) -> usize {
            self.inner.n_past()
        }
        fn reset(&mut self) {
            self.inner.reset()
        }
        fn prefill(&mut self, t: &[u32]) -> crate::engine::Result<&[f32]> {
            self.inner.prefill(t)
        }
        fn decode(&mut self, t: u32) -> crate::engine::Result<&[f32]> {
            self.inner.decode(t)
        }
        fn snapshot(&mut self) -> crate::engine::Result<StubSnapshot> {
            self.inner.snapshot()
        }
        fn restore(&mut self, s: &StubSnapshot) -> crate::engine::Result<()> {
            self.inner.restore(s)
        }
        fn set_fast_mode(&mut self, mode: FastMode) {
            self.inner.set_fast_mode(mode);
        }
        fn set_greedy_request(&mut self, greedy: bool, mode: FastMode) {
            self.inner.set_greedy_request(greedy, mode);
        }
        fn linear_capable(&self) -> bool {
            true
        }
        fn decode_linear(
            &mut self,
            block: &[u32],
            _: bool,
        ) -> crate::engine::Result<Option<VerifiedBlock>> {
            assert_eq!(self.inner.fast_mode, FastMode::Strict);
            assert!(self.inner.greedy);
            let past = self.n_past();
            self.first_verify.get_or_insert(past);
            let mut winners = vec![];
            let mut extra = vec![];
            for (i, &t) in block.iter().enumerate() {
                if i > 0 {
                    if t != winners[i - 1] {
                        self.rejected += 1;
                        break;
                    }
                    self.accepted += 1;
                    extra.push(t);
                }
                winners.push(crate::sampling::argmax(self.decode(t)?));
            }
            Ok(Some(VerifiedBlock {
                winners,
                extra,
                rows: vec![],
            }))
        }
    }

    pub(crate) fn target(inner: StubEngine) -> Target {
        Target {
            inner,
            accepted: 0,
            rejected: 0,
            first_verify: None,
        }
    }

    #[test]
    fn schema_worker_parity_on_wrong_name() {
        let tok = synthetic_tokenizer();
        let script=tok.encode("<tool_call>\n{\"name\":\"Editor\",\"arguments\":{\"file_path\":\"foo.rs\",\"old_string\":\"hi\"}}",false,false);
        let prompt = tok.encode("edit", false, false);
        let stub = || StubEngine::new(512, tok.n_vocab(), tok.eos.unwrap(), script.clone());
        for mode in [
            FastMode::Strict,
            FastMode::NearLossless(FastConfig::default_near_lossless()),
            FastMode::Turbo(FastConfig::default_turbo()),
        ] {
            let mut p = schema();
            p.fast_mode = mode;
            let plain = Worker::new(stub(), 4)
                .generate(&tok, &prompt, &p, &mut |_| true)
                .unwrap();
            let mut worker = Worker::new(target(stub()), 4);
            let spec = worker.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
            assert_eq!(spec.tokens, plain.tokens);
            assert_eq!(
                spec.tokens.strip_suffix(&[tok.eos.unwrap()]),
                Some(script.as_slice())
            );
            assert!(worker.engine.accepted > 10 && worker.engine.rejected > 0);
            let runtime = crate::telemetry::snapshot().runtime.unwrap();
            let stage = runtime.cascade.unwrap().tool_sam.unwrap();
            assert!(stage.accepted >= worker.engine.accepted as u64);
            assert!(stage.proposed > stage.accepted);
            assert!(worker
                .engine
                .inner
                .prefill_fast_modes
                .iter()
                .all(|&m| m == FastMode::Strict));
            assert_eq!(
                worker.cache.fast_taint_pos,
                mode.is_fast().then_some(prompt.len())
            );
            assert_eq!(worker.engine.inner.decode_fast_modes.last(), Some(&mode));
        }
    }

    #[tokio::test]
    async fn schema_verified_after_thinking_on_agent_routes() {
        use crate::service::{handle, Config, Reply, State};
        use std::sync::Arc;

        let schema = json!({"type":"object", "required":["file_path"], "properties":{"file_path":{"type":"string"}}});
        let messages = json!([{"role":"user","content":"edit a file"}]);
        let reasoning = r#"{"name":"Edit","arguments":{"file_path":"draft"}}"#;
        for mode in ["strict", "fast", "turbo"] {
            for (path, name) in [
                ("/v1/chat/completions", "Edit"),
                ("/v1/responses", "editor.Edit"),
                ("/v1/messages", "Edit"),
            ] {
                let tok = crate::tests_echo::synth_tokenizer();
                let think_tokens = tok.encode(reasoning, false, true).len();
                let script = tok.encode(&format!(
                    "{reasoning}</think>\n<tool_call>\n<function={name}>\n<parameter=file_path>\nfile.rs\n</parameter>\n</function>\n</tool_call>"
                ), false, true);
                let engine = target(StubEngine::new(
                    4096,
                    tok.n_vocab(),
                    tok.eos.unwrap(),
                    script,
                ));
                let mut st = State::new(
                    Config {
                        model_name: "fixture:strict".into(),
                        fast_alias: Some("fixture:fast".into()),
                        model_path: "fixture.gguf".into(),
                        chat_opts: Default::default(),
                        fingerprint: "tool-sam-test".into(),
                        slots: false,
                        idle_reprefill: false,
                        engine_status: None,
                    },
                    tok,
                    Worker::new(engine, 4),
                )
                .unwrap();
                st.set_turbo_alias(Some("fixture:turbo".into()));
                let st = Arc::new(st);
                let model = format!("fixture:{mode}");
                let req = match path {
                    "/v1/messages" => {
                        json!({"model":model,"max_tokens":200,"temperature":0,"messages":messages,
                        "thinking":{"type":"enabled","budget_tokens":think_tokens},
                        "tools":[{"name":name,"input_schema":schema}]})
                    }
                    "/v1/responses" => {
                        json!({"model":model,"max_output_tokens":200,"temperature":0,"input":"edit a file",
                        "reasoning":{"effort":"high"},
                        "tools":[{"type":"namespace","name":"editor","tools":[{"type":"function","name":"Edit","parameters":schema}]}]})
                    }
                    _ => json!({"model":model,"max_tokens":200,"temperature":0,"messages":messages,
                        "thinking_budget":think_tokens,"chat_template_kwargs":{"enable_thinking":true},
                        "tools":[{"type":"function","function":{"name":name,"parameters":schema}}]}),
                };
                let reply = handle(
                    st.clone(),
                    "POST",
                    path,
                    "",
                    &serde_json::to_vec(&req).unwrap(),
                )
                .await;
                let Reply::Json(code, body) = reply else {
                    panic!("expected JSON from {path}");
                };
                assert_eq!(code, 200, "{path} {mode}: {body}");
                let (output, args) = match path {
                    "/v1/messages" => {
                        let output = body["content"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|v| v["type"] == "tool_use")
                            .unwrap();
                        (output, output["input"].clone())
                    }
                    "/v1/responses" => {
                        let output = body["output"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|v| v["type"] == "function_call")
                            .unwrap();
                        assert_eq!(output["namespace"], "editor");
                        (
                            output,
                            serde_json::from_str(output["arguments"].as_str().unwrap()).unwrap(),
                        )
                    }
                    _ => {
                        let output = &body["choices"][0]["message"]["tool_calls"][0]["function"];
                        (
                            output,
                            serde_json::from_str(output["arguments"].as_str().unwrap()).unwrap(),
                        )
                    }
                };
                assert_eq!(output["name"], "Edit");
                assert_eq!(args, json!({"file_path":"file.rs"}));
                let worker = st.worker.lock().unwrap();
                assert!(worker.engine.accepted > 10, "{path} {mode}");
                assert!(
                    worker.engine.first_verify.unwrap() > worker.cache.prompt_len + think_tokens,
                    "{path} {mode}"
                );
            }
        }
    }
}
