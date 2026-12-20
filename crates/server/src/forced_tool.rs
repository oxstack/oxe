//! Generation-time forcing for Mistral/Nano forced `tool_choice` (`required` or named).
//! Waits cleanly through reasoning (`[THINK]...[/THINK]` or `<think>...</think>`) before
//! forcing `[TOOL_CALLS]` (and for named Nano tools, `<name>[ARGS]`) immediately with no
//! blank line and without swallowing the tool call into reasoning text.
use tokenizer::{Token, Tokenizer};

#[derive(Clone, Debug)]
pub struct Spec {
    open: Vec<Token>,
    close: Vec<Token>,
    already_open: Vec<Token>,
    prefix: Vec<Token>,
    start_in_think: bool,
    start_forced: bool,
}

impl Spec {
    pub fn new(
        tok: &Tokenizer,
        tool_calls: Token,
        named_args: Option<(&str, Token)>,
        enable_thinking: bool,
        opened: bool,
    ) -> Option<Self> {
        let mut prefix = vec![tool_calls];
        if let Some((name, args_id)) = named_args {
            if !name.is_empty() {
                let name_toks = tok.encode(name, false, false);
                if !name_toks.is_empty() && tok.decode(&name_toks, true) == name {
                    prefix.extend(name_toks);
                    prefix.push(args_id);
                }
            }
        }
        let open: Vec<Token> = ["[THINK]", "<think>"]
            .into_iter()
            .filter_map(|s| tok.token_id(s))
            .collect();
        let close: Vec<Token> = ["[/THINK]", "</think>"]
            .into_iter()
            .filter_map(|s| tok.token_id(s))
            .collect();
        let already_open: Vec<Token> = ["[TOOL_CALLS]", "<tool_call>"]
            .into_iter()
            .filter_map(|s| tok.token_id(s))
            .collect();
        Some(Self {
            open,
            close,
            already_open,
            prefix,
            start_in_think: opened,
            start_forced: !opened && !enable_thinking,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    WaitStart,
    InThink,
    Queue(usize),
    Done,
}

pub(crate) struct ForcedTool {
    spec: Spec,
    state: State,
}

impl ForcedTool {
    pub(crate) fn new(spec: Spec) -> Self {
        let state = if spec.start_in_think {
            State::InThink
        } else if spec.start_forced {
            State::Queue(0)
        } else {
            State::WaitStart
        };
        Self { spec, state }
    }

    pub(crate) fn forced(&self) -> Option<Token> {
        match self.state {
            State::Queue(i) => self.spec.prefix.get(i).copied(),
            _ => None,
        }
    }

    pub(crate) fn accepted(&mut self, tok: &Tokenizer, token: Token) {
        match self.state {
            State::Done => {}
            State::Queue(i) => {
                if self.spec.prefix.get(i) == Some(&token) {
                    self.state = if i + 1 < self.spec.prefix.len() {
                        State::Queue(i + 1)
                    } else {
                        State::Done
                    };
                }
            }
            State::InThink => {
                if self.spec.close.contains(&token) {
                    self.state = State::Queue(0);
                } else if self.spec.already_open.contains(&token) {
                    self.state = State::Done;
                }
            }
            State::WaitStart => {
                if self.spec.open.contains(&token) {
                    self.state = State::InThink;
                } else if self.spec.close.contains(&token) {
                    self.state = State::Queue(0);
                } else if self.spec.already_open.contains(&token)
                    || !is_whitespace_piece(&tok.piece(token, false))
                {
                    self.state = State::Done;
                }
            }
        }
    }
}

fn is_whitespace_piece(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && bytes
            .iter()
            .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
}

#[cfg(test)]
mod tests {
    use crate::engine::{Engine, Result};
    use crate::generate::Worker;
    use crate::service::{handle, Config, Reply, State};
    use crate::tests_echo::{tokenizer_with_specials, SPECIALS, TOOLS};
    use serde_json::{json, Value};
    use std::sync::Arc;
    use tokenizer::{Token, Tokenizer};

    /// Emits `[THINK]plan[/THINK]`, then tries to emit `\n\n` (blank line + prose) unless
    /// `[TOOL_CALLS]` is actually forced and evaluated! For named tools, only produces the JSON
    /// payload once `[ARGS]` has been evaluated.
    struct ReluctantToolEngine {
        tokens: Vec<Token>,
        logits: Vec<f32>,
        tok_think: Token,
        tok_end_think: Token,
        tok_tool_calls: Token,
        tok_args: Token,
        tok_nl: Token,
        tok_a: Token,
        tok_read: Vec<Token>,
        tok_payload: Vec<Token>,
        eos: Token,
        spec: bool,
        skip_think: bool,
        direct_call: bool,
        spec_start: usize,
        saw_forced_after_close: bool,
    }

    impl ReluctantToolEngine {
        fn next_token(&self) -> Token {
            let n = self.tokens.len();
            if let Some(&last) = self.tokens.last() {
                if last == self.tok_end_think {
                    // Would emit a blank line / refuse tool call if not forced!
                    return self.tok_nl;
                }
                if last == self.tok_args {
                    return self.tok_payload[0];
                }
                if last == self.tok_tool_calls {
                    return self.tok_read[0];
                }
            }
            // Progress inside payload after [ARGS].
            if let Some(pos) = self.tokens.iter().rposition(|&t| t == self.tok_args) {
                let offset = n - pos - 1;
                if offset < self.tok_payload.len() {
                    return self.tok_payload[offset];
                }
                return self.eos;
            }
            // Progress inside read_file name after [TOOL_CALLS].
            if let Some(pos) = self.tokens.iter().rposition(|&t| t == self.tok_tool_calls) {
                let offset = n - pos - 1;
                if offset < self.tok_read.len() {
                    return self.tok_read[offset];
                }
                return self.tok_args;
            }
            // Progress inside reasoning.
            if self.tokens.contains(&self.tok_think) && !self.tokens.contains(&self.tok_end_think) {
                if self.tokens.last() == Some(&self.tok_think) {
                    return self.tok_a;
                }
                return self.tok_end_think;
            }
            if self.direct_call {
                return self.tok_tool_calls;
            }
            if self.skip_think {
                return self.tok_nl;
            }
            self.tok_think
        }

        fn update_logits(&mut self) {
            let next = self.next_token();
            self.logits.fill(-100.0);
            self.logits[next as usize] = 10.0;
        }
    }

    impl Engine for ReluctantToolEngine {
        type Snapshot = Vec<Token>;
        fn n_ctx(&self) -> usize {
            8192
        }
        fn n_vocab(&self) -> usize {
            self.logits.len()
        }
        fn n_past(&self) -> usize {
            self.tokens.len()
        }
        fn reset(&mut self) {
            self.tokens.clear();
        }
        fn prefill(&mut self, tokens: &[Token]) -> Result<&[f32]> {
            for &t in tokens {
                if self.tokens.last() == Some(&self.tok_end_think) && t == self.tok_tool_calls {
                    self.saw_forced_after_close = true;
                }
                self.tokens.push(t);
            }
            self.update_logits();
            Ok(&self.logits)
        }
        fn snapshot(&mut self) -> Result<Self::Snapshot> {
            Ok(self.tokens.clone())
        }
        fn restore(&mut self, snap: &Self::Snapshot) -> Result<()> {
            self.tokens.clear();
            if !snap.is_empty() {
                self.prefill(snap)?;
            }
            Ok(())
        }
        fn spec_max_depth(&self) -> usize {
            usize::from(self.spec)
        }
        fn decode_spec(&mut self, t: Token) -> Result<Option<(Vec<Token>, Vec<Vec<f32>>)>> {
            if !self.spec {
                return Ok(None);
            }
            self.spec_start = self.tokens.len();
            self.prefill(&[t])?;
            let mut rows = vec![self.logits.clone()];
            let next = crate::sampling::argmax(&self.logits);
            let mut extra = Vec::new();
            if next != self.eos {
                self.prefill(&[next])?;
                extra.push(next);
                rows.push(self.logits.clone());
            }
            Ok(Some((extra, rows)))
        }
        fn spec_rewind(&mut self, keep: usize) -> Result<()> {
            let saved = self.tokens[..self.spec_start + keep].to_vec();
            self.restore(&saved)
        }
    }

    fn nano_tok() -> Tokenizer {
        let mut specials = SPECIALS.to_vec();
        specials.extend([
            ("[THINK]", 3),
            ("[/THINK]", 3),
            ("[TOOL_CALLS]", 3),
            ("[ARGS]", 3),
        ]);
        tokenizer_with_specials(0, chat::template::NEMOCHONK, &specials)
    }

    fn make_state(
        tok: Tokenizer,
        spec: bool,
        skip_think: bool,
        direct_call: bool,
    ) -> Arc<State<ReluctantToolEngine>> {
        let eng = ReluctantToolEngine {
            tokens: vec![],
            logits: vec![0.; tok.n_vocab()],
            tok_think: tok.token_id("[THINK]").unwrap(),
            tok_end_think: tok.token_id("[/THINK]").unwrap(),
            tok_tool_calls: tok.token_id("[TOOL_CALLS]").unwrap(),
            tok_args: tok.token_id("[ARGS]").unwrap(),
            tok_nl: tok.encode("\n", false, false)[0],
            tok_a: tok.encode("a", false, false)[0],
            tok_read: tok.encode("read_file", false, false),
            tok_payload: tok.encode(r#"{"path":"a"}"#, false, false),
            eos: tok.eos.unwrap(),
            spec,
            skip_think,
            direct_call,
            spec_start: 0,
            saw_forced_after_close: false,
        };
        let cfg = Config {
            model_name: "nano-synth".into(),
            fast_alias: None,
            model_path: "/nano.gguf".into(),
            chat_opts: chat::ServerChatOptions {
                enable_thinking: true,
                ..Default::default()
            },
            fingerprint: "forced-tool-test".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        Arc::new(State::new(cfg, tok, Worker::new(eng, 8)).unwrap())
    }

    async fn collect_reply(reply: Reply) -> (u16, String, Value) {
        match reply {
            Reply::Json(status, v) => (status, String::new(), v),
            Reply::Stream(mut rx) => {
                let mut raw = String::new();
                while let Some(frame) =
                    tokio::time::timeout(std::time::Duration::from_secs(10), rx.recv())
                        .await
                        .unwrap()
                {
                    raw.push_str(&frame);
                }
                (200, raw, Value::Null)
            }
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn nemochonk_forces_tool_call_immediately_after_think_close() {
        for choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "read_file"}}),
        ] {
            for stream in [false, true] {
                for spec in [false, true] {
                    let st = make_state(nano_tok(), spec, false, false);
                    let body = json!({
                        "messages": [{"role": "user", "content": "read a"}],
                        "tools": serde_json::from_str::<Value>(TOOLS).unwrap(),
                        "tool_choice": choice,
                        "temperature": 0,
                        "stream": stream,
                    });
                    let (status, raw, v) = collect_reply(
                        handle(
                            st.clone(),
                            "POST",
                            "/v1/chat/completions",
                            "",
                            &serde_json::to_vec(&body).unwrap(),
                        )
                        .await,
                    )
                    .await;
                    assert!(
                        st.worker.lock().unwrap().engine.saw_forced_after_close,
                        "expected [TOOL_CALLS] forced right after [/THINK]"
                    );
                    if !stream {
                        assert_eq!(status, 200, "{v}");
                        let c = &v["choices"][0];
                        assert_eq!(c["finish_reason"], "tool_calls", "{v}");
                        assert_eq!(c["message"]["reasoning_content"], "a");
                        assert_eq!(c["message"]["content"], "");
                        assert_eq!(
                            c["message"]["tool_calls"][0]["function"],
                            json!({"name": "read_file", "arguments": r#"{"path":"a"}"#})
                        );
                    } else {
                        assert!(raw.contains(r#""reasoning_content":"a""#), "{raw}");
                        assert!(!raw.contains(r#""content":"\n""#), "{raw}");
                        assert!(raw.contains(r#""name":"read_file""#), "{raw}");
                        assert!(raw.contains(r#""arguments":"{\"path\":\"a\"}""#), "{raw}");
                        assert!(raw.contains(r#""finish_reason":"tool_calls""#), "{raw}");
                    }
                }
            }
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn nemochonk_direct_tool_call_does_not_double_open() {
        for choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "read_file"}}),
        ] {
            let st = make_state(nano_tok(), false, false, true);
            let body = json!({
                "messages": [{"role": "user", "content": "read a"}],
                "tools": serde_json::from_str::<Value>(TOOLS).unwrap(),
                "tool_choice": choice,
                "temperature": 0,
            });
            let (status, _, v) = collect_reply(
                handle(
                    st,
                    "POST",
                    "/v1/chat/completions",
                    "",
                    &serde_json::to_vec(&body).unwrap(),
                )
                .await,
            )
            .await;
            assert_eq!(status, 200, "{v}");
            assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
            assert_eq!(v["choices"][0]["message"]["content"], "");
            assert_eq!(
                v["choices"][0]["message"]["tool_calls"]
                    .as_array()
                    .unwrap()
                    .len(),
                1
            );
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn nemochonk_no_thinking_forces_tool_call_at_token_zero() {
        let st = make_state(nano_tok(), false, true, false);
        let body = json!({
            "messages": [{"role": "user", "content": "read a"}],
            "tools": serde_json::from_str::<Value>(TOOLS).unwrap(),
            "tool_choice": {"type": "function", "function": {"name": "read_file"}},
            "chat_template_kwargs": {"enable_thinking": false},
            "temperature": 0,
        });
        let (status, _, v) = collect_reply(
            handle(
                st,
                "POST",
                "/v1/chat/completions",
                "",
                &serde_json::to_vec(&body).unwrap(),
            )
            .await,
        )
        .await;
        assert_eq!(status, 200, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(v["choices"][0]["message"]["content"], "");
        assert_eq!(
            v["choices"][0]["message"]["tool_calls"][0]["function"],
            json!({"name": "read_file", "arguments": r#"{"path":"a"}"#})
        );
    }
}
