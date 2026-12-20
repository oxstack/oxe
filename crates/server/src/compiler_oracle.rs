//! Request-local source hints. No candidate is fed back until the sampler commits it.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use tokenizer::Tokenizer;

static PROPOSALS: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static ACCEPTED: AtomicU64 = AtomicU64::new(0);

pub fn counters() -> serde_json::Value {
    serde_json::json!({
        "compiler_oracle_proposals":PROPOSALS.load(Relaxed),
        "compiler_oracle_hits":HITS.load(Relaxed),
        "compiler_oracle_tokens_accepted":ACCEPTED.load(Relaxed)
    })
}

const SOURCE: usize = 32768;
const WINDOW: usize = 4096;
const MEMBERS: usize = 48;
#[derive(Default)]
pub struct CompilerOracle {
    symbols: HashMap<String, Symbol>,
    functions: HashMap<String, String>,
    lines: Vec<String>,
    tail: String,
    pending: Vec<u32>,
    accepted: usize,
}
struct Symbol {
    kind: String,
    members: Vec<(String, String)>,
}

fn ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '$'
}
fn words(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c| !ident(c)).filter(|s| !s.is_empty())
}

// Split at outer separators only (generics, parameters and struct variants nest).
fn fields(s: &str, methods: bool) -> impl Iterator<Item = &str> {
    let mut depth = 0usize;
    s.split(move |c| match c {
        '(' | '[' | '{' | '<' => {
            depth += 1;
            false
        }
        ')' | ']' | '}' | '>' => {
            depth = depth.saturating_sub(1);
            false
        }
        ';' => depth == 0,
        ',' | '\n' => depth == 0 && !methods,
        _ => false,
    })
    .map(str::trim)
    .filter(|s| !s.is_empty())
}

fn member(kind: &str, raw: &str) -> Option<(String, String)> {
    let raw = raw.strip_prefix("pub ").unwrap_or(raw).trim();
    let mut it = words(raw);
    let first = it.next()?;
    let (name, text) = match kind {
        "trait" if first == "type" => {
            let name = it.next()?;
            (name, format!("type {name} = ();"))
        }
        "trait" => {
            let name = words(raw).skip_while(|&x| x != "fn").nth(1)?;
            (
                name,
                format!(
                    "{} {{\n        todo!()\n    }}",
                    raw.split('{').next()?.trim()
                ),
            )
        }
        "enum" => {
            let pattern = match raw.strip_prefix(first)?.trim_start().chars().next() {
                Some('(') => "(..)",
                Some('{') => " { .. }",
                _ => "",
            };
            (first, format!("{first}{pattern} => "))
        }
        "interface" | "type" if raw.contains('(') && !raw.contains("?:") => (
            first,
            format!("{raw} {{\n        throw new Error();\n    }}"),
        ),
        _ => {
            let name = if first == "readonly" {
                it.next()?
            } else {
                first
            };
            if !raw.contains(':') || raw.contains("?:") {
                return None;
            }
            (name, format!("{name}: "))
        }
    };
    Some((name.into(), text))
}

impl CompilerOracle {
    pub fn from_prompt(tok: &Tokenizer, ids: &[u32]) -> Self {
        let mut bytes = Vec::new();
        for &id in ids.iter().rev().take(8192) {
            if tok.token_text(id).is_some_and(|s| s.len() > 2048) {
                break;
            }
            let piece = tok.piece(id, false);
            if bytes.len() + piece.len() > SOURCE {
                break;
            }
            bytes.extend(piece.into_iter().rev());
        }
        bytes.reverse();
        Self::parse(&String::from_utf8_lossy(&bytes))
    }
    fn parse(source: &str) -> Self {
        let mut o = Self {
            lines: source
                .lines()
                .take(384)
                .map(|l| l.chars().take(256).collect())
                .collect(),
            ..Default::default()
        };
        // Keep line breaks, drop line comments and avoid treating prose before
        // a declaration as its header. Free functions also seed partial signatures.
        let code = source
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        for line in code.lines().filter(|l| l.len() <= 512).take(512) {
            if let Some((_, sig)) = line.split_once("fn ") {
                if let Some((name, _)) = sig.split_once('(') {
                    if name.chars().all(ident) && o.functions.len() < 64 {
                        let sig = sig.split(['{', ';']).next().unwrap_or("").trim();
                        if sig.contains(')') {
                            o.functions.insert(name.into(), format!("fn {sig} {{"));
                        }
                    }
                }
            }
        }
        let mut rest = code.as_str();
        for _ in 0..128 {
            let Some((head, body)) = rest.split_once('{') else {
                break;
            };
            rest = body;
            let mut names = words(
                head.rsplit([';', '\n'])
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or(head),
            );
            let Some(kind) =
                names.find(|x| matches!(*x, "trait" | "enum" | "struct" | "interface" | "type"))
            else {
                continue;
            };
            let Some(name) = names.next() else { continue };
            let mut depth = 1;
            let Some(end) = body.find(|c| {
                match c {
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    _ => {}
                }
                depth == 0
            }) else {
                break;
            };
            let members = fields(&body[..end], kind == "trait")
                .take(MEMBERS)
                .filter(|s| s.len() <= 512)
                .filter_map(|s| member(kind, s))
                .collect();
            o.symbols.insert(
                name.into(),
                Symbol {
                    kind: kind.into(),
                    members,
                },
            );
            rest = &body[end + 1..];
        }
        o
    }
    pub fn commit(&mut self, text: &str, t: u32) {
        if self.pending.get(self.accepted) == Some(&t) {
            if self.accepted == 0 {
                HITS.fetch_add(1, Relaxed);
            }
            ACCEPTED.fetch_add(1, Relaxed);
            self.accepted += 1;
        } else {
            self.pending.clear();
        }
        self.tail.push_str(text);
        if self.tail.len() > WINDOW {
            self.tail
                .drain(..self.tail.ceil_char_boundary(self.tail.len() - WINDOW));
        }
    }
    pub fn block(&self, tok: &Tokenizer, t: u32, depth: usize) -> Option<Vec<u32>> {
        let text = self.suggest()?;
        let mut block = vec![t];
        block.extend(
            tok.encode(&text[..text.floor_char_boundary(384)], false, false)
                .into_iter()
                .take(depth.min(15)),
        );
        (block.len() > 1).then_some(block)
    }
    pub fn attempted(&mut self, block: &[u32]) {
        PROPOSALS.fetch_add(1, Relaxed);
        self.pending = block[1..].to_vec();
        self.accepted = 0;
    }
    fn suggest(&self) -> Option<String> {
        if self.tail.ends_with('\n') {
            if let Some(x) = self.rename() {
                return Some(x);
            }
        }
        if let Some(line) =
            self.tail.lines().last().map(str::trim_start).filter(|s| {
                s.starts_with("fn ") && s.ends_with('(') && !self.tail.contains("impl ")
            })
        {
            if let Some(sig) = words(line).nth(1).and_then(|n| self.functions.get(n)) {
                return sig.strip_prefix(line).map(str::to_owned);
            }
        }
        let mut depth = 0;
        let (head, body) = self.tail.rsplit_once(|c| match c {
            '}' => {
                depth += 1;
                false
            }
            '{' => {
                if depth == 0 {
                    true
                } else {
                    depth -= 1;
                    false
                }
            }
            _ => false,
        })?;
        let header = head.rsplit(['\n', ';', '}']).next()?.trim();
        let mut h = words(header);
        let first = h.next()?;
        let name = if first == "impl" {
            h.next()?
        } else if first == "match" {
            words(body.split_once("::")?.0).last()?
        } else if let Some((_, n)) = header.split_once("implements ") {
            words(n).next()?
        } else if let Some((_, n)) = header
            .split_once(':')
            .filter(|(_, n)| n.trim_end().ends_with('='))
        {
            words(n).next()?
        } else {
            h.last().unwrap_or(first)
        };
        let sym = self.symbols.get(name)?;
        let methods = sym.kind == "trait" || header.contains("implements ");
        let (done, partial) = body
            .rsplit_once(if methods { &['}', ';'][..] } else { &[','][..] })
            .unwrap_or(("", body));
        let prefix = partial.trim_start();
        let seen: std::collections::HashSet<_> = words(done).collect();
        let mut out = String::new();
        for (key, code) in &sym.members {
            if seen.contains(key.as_str()) {
                continue;
            }
            let text = if sym.kind == "enum" {
                format!("{name}::{code}")
            } else {
                code.clone()
            };
            if out.is_empty() {
                let Some(rem) = text.strip_prefix(prefix) else {
                    continue;
                };
                if partial.is_empty() {
                    out.push_str("\n    ")
                }
                out.push_str(rem);
            } else {
                out.push_str("\n    ");
                out.push_str(&text)
            }
            if !methods || out.len() >= 384 {
                break;
            }
        }
        (!out.is_empty()).then_some(out)
    }
    fn rename(&self) -> Option<String> {
        let mut tail = self.tail.lines().rev();
        let b = tail.next()?;
        let a = tail.next()?;
        if a == b || a.len() > 256 || b.len() > 256 {
            return None;
        }
        for triple in self.lines.windows(3) {
            let Some((old, new)) = words(&triple[0]).zip(words(a)).find(|(x, y)| x != y) else {
                continue;
            };
            if new.len() > 64 || old.len() > 64 || !words(&triple[1]).any(|x| x == old) {
                continue;
            }
            let replace = |s: &str| {
                let mut res = String::new();
                let mut rest = s;
                while let Some(i) = rest.find(ident) {
                    res.push_str(&rest[..i]);
                    rest = &rest[i..];
                    let j = rest.find(|c| !ident(c)).unwrap_or(rest.len());
                    res.push_str(if &rest[..j] == old { new } else { &rest[..j] });
                    rest = &rest[j..];
                }
                res + rest
            };
            if replace(&triple[0]) == a && replace(&triple[1]) == b {
                return Some(replace(&triple[2]));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn complete(src: &str, tail: &str) -> String {
        let mut o = CompilerOracle::parse(src);
        for ch in tail.chars() {
            o.commit(&ch.to_string(), ch as u32)
        }
        o.suggest().unwrap()
    }
    #[test]
    fn methods_are_generated_in_order() {
        let src="trait Store { type Value; fn get(&self, key: &str) -> Option<&Value>; fn len(&self) -> usize; }";
        let code = complete(src, "impl Store for Table {");
        assert!(code.starts_with(
            "\n    type Value = ();\n    fn get(&self, key: &str) -> Option<&Value> {"
        ));
        assert!(code.ends_with("fn len(&self) -> usize {\n        todo!()\n    }"));
        assert!(!src.contains(&code));
        assert!(complete(src, "impl Store for Table { fn get(")
            .starts_with("&self, key: &str) -> Option<&Value> {"));
    }
    #[test]
    fn match_and_literal_skip_committed_members() {
        let src="enum Msg { A, B(u8, u8), C { x: i32, y: i32 } } struct Pair { pub x: Map<K, V>, y: usize }";
        assert_eq!(complete(src, "match msg { Msg::"), "A => ");
        assert_eq!(
            complete(src, "match msg { Msg::A => 1,"),
            "\n    Msg::B(..) => "
        );
        assert_eq!(
            complete(src, "match msg { Msg::A => 1, Msg::B(..) => 2, Msg::"),
            "C { .. } => "
        );
        assert_eq!(complete(src, "let pair = Pair {"), "\n    x: ");
        assert_eq!(complete(src, "Pair { x: map, "), "y: ");
    }
    #[test]
    fn typescript_object_alias_and_implements() {
        let src="interface Repo { find(id: string): Item; } type Props = { optional?: string; readonly name: string; id: number }";
        assert!(complete(src, "class Db implements Repo {").contains("find(id: string): Item {"));
        assert_eq!(complete(src, "const p: Props = { "), "name: ");
        assert_eq!(complete(src, "const p: Props = { name: 'test', "), "id: ");
    }
    #[test]
    fn rename_requires_two_lines_and_whole_identifiers() {
        let src = "old.start();\nold.work();\nold.stop(old_count);";
        let mut o = CompilerOracle::parse(src);
        o.commit("new.start();\n", 1);
        assert!(o.suggest().is_none());
        o.commit("new.work();\n", 2);
        assert_eq!(o.suggest().unwrap(), "new.stop(old_count);");
    }
    #[test]
    fn partial_function() {
        assert_eq!(
            complete("pub fn lookup(id: usize) -> bool { false }", "fn lookup("),
            "id: usize) -> bool {"
        );
    }

    #[test]
    fn lookup_timing() {
        use std::{hint::black_box, time::Instant};
        let tok = crate::tests_echo::synth_tokenizer();
        let src =
            "trait Store { fn get(&self, key: &str) -> Option<&Value>; fn len(&self) -> usize; }\n"
                .repeat(96);
        let ids = tok.encode(&src, false, false);
        let start = Instant::now();
        for _ in 0..64 {
            black_box(CompilerOracle::from_prompt(&tok, &ids));
        }
        let parse = start.elapsed() / 64;
        let mut o = CompilerOracle::from_prompt(&tok, &ids);
        o.commit("impl Store for Db {", 0);
        let start = Instant::now();
        for _ in 0..512 {
            black_box(o.block(&tok, 0, 15).unwrap());
        }
        eprintln!(
            "{} tokens, mean extraction {parse:?}, mean lookup with encoding {:?}",
            ids.len(),
            start.elapsed() / 512
        );
    }

    #[test]
    fn unicode_and_caps() {
        let mut o = CompilerOracle::parse("enum E { #é, 🦀A }");
        o.commit(&"🦀".repeat(WINDOW), 1);
        assert!(o.tail.len() <= WINDOW);
        assert!(o.suggest().is_none());
    }
}
