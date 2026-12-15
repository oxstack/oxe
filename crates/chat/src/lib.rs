//! Chat layer of the oxe server: template rendering ([`template`]), OpenAI request
//! normalization ([`request`]) and model-output parsing / streaming diffs ([`parser`]),
//! each a port of the llama.cpp code that llama-server uses for the same job.

pub mod parser;
pub mod request;
pub mod template;

pub use parser::{compute_diffs, ChatMsg, MsgDiff, ParserConfig, ToolCall};
pub use request::{
    apply, chat_inputs, Applied, ChatInputs, ReasoningFormat, ServerChatOptions, Tool, ToolChoice,
};
pub use template::{ChatTemplate, Format};

/// Incremental parse state for one response (`common_chat_session` + `task_result_state`).
pub struct Session {
    pub cfg: ParserConfig,
    pub generation_prompt: String,
    /// generation_prompt + the text fed so far (what the parser runs on)
    full: String,
    msg: ChatMsg,
    /// active incremental tail state (no cloned ChatMsg; synced with `self.msg`)
    tail: Option<parser::Tail>,
    /// precomputed content-end delimiters for `cfg` (avoids per-token Vec<String> allocs)
    content_ends: Vec<String>,
    /// false: re-parse the whole text every step (reference behaviour, for tests)
    pub incremental: bool,
    /// steps served by the incremental path / by a full parse
    pub n_incremental: usize,
    pub n_full: usize,
    ids: Vec<String>,
    gen_id: Box<dyn FnMut() -> String + Send>,
}

impl Session {
    pub fn new(
        cfg: ParserConfig,
        generation_prompt: String,
        gen_id: Box<dyn FnMut() -> String + Send>,
    ) -> Session {
        let full = parser::parser_prefix(&cfg, &generation_prompt).to_owned();
        let content_ends = parser::content_ends(&cfg);
        Session {
            cfg,
            generation_prompt,
            full,
            msg: ChatMsg::default(),
            tail: None,
            content_ends,
            incremental: true,
            n_incremental: 0,
            n_full: 0,
            ids: Vec::new(),
            gen_id,
        }
    }

    pub fn msg(&self) -> &ChatMsg {
        &self.msg
    }

    /// Add generated text; returns the diffs since the previous state.
    pub fn feed(&mut self, chunk: &str, is_final: bool) -> Result<Vec<MsgDiff>, String> {
        self.full.push_str(chunk);
        let partial = !is_final;
        // O(delta_len) incremental fast path: extend the open reasoning/content string in place
        // with zero full-buffer clones and zero O(N) byte comparisons.
        if partial && self.incremental {
            if let Some(ref mut tail) = self.tail {
                if let Some(delta) =
                    parser::parse_step_in_place(&self.cfg, &self.full, tail, &self.content_ends)
                {
                    self.n_incremental += 1;
                    return Ok(match delta {
                        parser::StepDelta::Reasoning(d) => {
                            self.msg.reasoning_content.push_str(d);
                            vec![MsgDiff {
                                reasoning_content_delta: d.to_string(),
                                ..Default::default()
                            }]
                        }
                        parser::StepDelta::Content(d) => {
                            self.msg.content.push_str(d);
                            vec![MsgDiff {
                                content_delta: d.to_string(),
                                ..Default::default()
                            }]
                        }
                        parser::StepDelta::None => Vec::new(),
                    });
                }
            }
        }

        // Full parse fallback: tag boundaries, tool-call state transitions, final parse, or
        // `incremental == false`.
        self.n_full += 1;
        self.tail = None;
        let (mut new, t, complete) = parser::parse_full_with_delims(
            &self.cfg,
            &self.full,
            partial,
            Some(&self.content_ends),
        )
        .map_err(|e| e.0)?;
        // Stream a tool call only once it is complete. A partial parse's last call can vanish or
        // change when more text arrives (the model writes a parameter the grammar rejects, a
        // truncated stream): llama-server then fails the stream with "Invalid diff: now finding
        // less tool calls!" after the client already received part of the call. Complete calls
        // never change, so the streamed message only grows; the final parse adds the rest.
        new.tool_calls.truncate(complete);
        if new.is_empty() {
            if self.msg.is_empty() {
                self.tail = t;
            }
            return Ok(Vec::new());
        }
        let g = &mut self.gen_id;
        new.set_tool_call_ids(&mut self.ids, g);
        match compute_diffs(&self.msg, &new) {
            Ok(d) => {
                self.msg = new;
                self.tail = t;
                Ok(d)
            }
            // not expected any more (the visible message only grows); never fail the stream:
            // hold this step back, the next step or the final message carries the change
            Err(e) => {
                eprintln!("chat: diff held back: {}", e.0);
                if !partial {
                    self.msg = new;
                }
                Ok(Vec::new())
            }
        }
    }
}

/// llama-server `random_string()`: 32 chars of [0-9A-Za-z].
pub fn random_string() -> String {
    const A: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let mut seed = [0u8; 32];
    if std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut seed))
        .is_err()
    {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        for (i, b) in seed.iter_mut().enumerate() {
            *b = (t >> (i % 16 * 8)) as u8 ^ i as u8;
        }
    }
    seed.iter()
        .map(|b| A[(*b as usize) % A.len()] as char)
        .collect()
}

#[cfg(test)]
mod tests;

#[test]
fn content_only_template_boundaries() {
    let cfg = ParserConfig {
        format: Format::ContentOnly,
        tools: vec![],
        tool_choice: ToolChoice::None,
        parallel_tool_calls: false,
        reasoning_format: ReasoningFormat::None,
        supports_thinking: false,
        lenient: true,
    };
    for prefix in [
        "",
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
        "<start_of_turn>model\n",
        "<|assistant|>\n",
    ] {
        let msg = parser::parse(&cfg, prefix, "hello", false).unwrap();
        assert_eq!(msg.content, "hello");
        let mut session = Session::new(cfg.clone(), prefix.to_owned(), Box::new(String::new));
        session.feed("hel", false).unwrap();
        session.feed("lo", true).unwrap();
        assert_eq!(session.msg().content, "hello");
    }
}
