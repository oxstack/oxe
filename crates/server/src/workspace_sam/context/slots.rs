//! Only bind complete ASCII identifier pieces. Resolve the spaced and bare
//! variants once per vocabulary, never by hashing or splicing token bytes.
use super::{CompactSam, ContextIndex, Lexicon, WIDTH};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Syntax,
    Value,
    Type,
    Member,
    Unknown,
}

#[derive(Clone, Copy)]
pub(super) struct Piece {
    bare: u32,
    spaced: u32,
    role: Role,
}

fn classify(text: &str, id: u32, lookup: impl Fn(&str) -> Option<u32>) -> Piece {
    let word = text.strip_prefix(' ').unwrap_or(text);
    let mut p = Piece {
        bare: id,
        spaced: id,
        role: Role::Unknown,
    };
    if word.is_empty() || !word.is_ascii() {
        return p;
    }
    if matches!(
        word,
        "if" | "else" | "return" | "let" | "fn" | "mut" | "pub" | "Err" | "Ok" | "true" | "false"
    ) || word
        .bytes()
        .all(|b| b.is_ascii_punctuation() && b != b'_' || b.is_ascii_whitespace())
    {
        p.role = Role::Syntax;
        return p;
    }
    let name = word.strip_prefix('.').unwrap_or(word);
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return p;
    }
    p.role = if word.starts_with('.') {
        Role::Member
    } else if name.as_bytes()[0].is_ascii_uppercase() {
        Role::Type
    } else {
        Role::Value
    };
    p.bare = lookup(word).unwrap_or(u32::MAX);
    p.spaced = lookup(&format!(" {word}")).unwrap_or(u32::MAX);
    p
}

pub(super) fn build(tok: &tokenizer::Tokenizer) -> Vec<Piece> {
    (0..tok.n_vocab() as u32)
        .map(|id| {
            let bytes = tok.piece(id, false);
            let text = std::str::from_utf8(&bytes).unwrap_or("");
            classify(text, id, |s| {
                let token = tok.token_id(&s.replace(' ', "Ġ"))?;
                (tok.piece(token, false) == s.as_bytes()).then_some(token)
            })
        })
        .collect()
}

impl Lexicon {
    /// Bounded fallback for cold prompts, including requests without a workspace.
    /// Search only the active sequence. A shape hit must pass full role rebinding.
    #[cfg(any(feature = "flash", test))]
    pub(crate) fn prompt_hint(
        &self,
        history: &[u32],
        tail: &[u32],
        depth: usize,
    ) -> Option<Vec<u32>> {
        let shape = self.shape(tail)?;
        for end in (WIDTH.max(history.len().saturating_sub(512))..history.len()).rev() {
            if self.shape(&history[..end]) != Some(shape) {
                continue;
            }
            let next = &history[end..history.len().min(end + depth)];
            for n in (WIDTH..=end.min(tail.len()).min(32)).rev() {
                if let Some(v) = self.rebind(&history[end - n..end], &tail[tail.len() - n..], next)
                {
                    return Some(v);
                }
            }
        }
        None
    }

    fn rebind(&self, old: &[u32], live: &[u32], next: &[u32]) -> Option<Vec<u32>> {
        let piece = |id: u32| self.1.get(id as usize).copied();
        let mut bindings = [(0, 0); 32];
        let mut count = 0;
        let mut changed = false;
        for (i, (&a, &b)) in old.iter().zip(live).enumerate() {
            let (x, y) = (piece(a)?, piece(b)?);
            if x.role != y.role || x.role == Role::Unknown {
                return None;
            }
            if x.role == Role::Syntax {
                if a != b {
                    return None;
                }
                continue;
            }
            if x.bare == u32::MAX || y.bare == u32::MAX || (a == x.spaced) != (b == y.spaced) {
                return None;
            }
            // Reject a rename inside a multi-piece identifier.
            if a != b {
                if i > 0
                    && a == x.bare
                    && piece(old[i - 1])?.role != Role::Syntax
                    && x.role != Role::Member
                {
                    return None;
                }
                let after = *old.get(i + 1).or_else(|| next.first())?;
                let z = piece(after)?;
                if z.role != Role::Syntax && z.role != Role::Member && after != z.spaced {
                    return None;
                }
                changed = true;
            }
            if bindings[..count]
                .iter()
                .any(|&(src, dst)| (src == x.bare) != (dst == y.bare))
            {
                return None;
            }
            *bindings.get_mut(count)? = (x.bare, y.bare);
            count += 1;
        }
        if !changed {
            return None;
        }
        let mut out = Vec::new();
        for &id in next {
            let p = piece(id)?;
            if p.role == Role::Syntax {
                out.push(id);
                continue;
            }
            let Some(&(_, dst)) = bindings[..count].iter().find(|&&(src, _)| src == p.bare) else {
                break;
            };
            let target = if id == p.spaced {
                piece(dst)?.spaced
            } else {
                dst
            };
            if target == u32::MAX {
                break;
            }
            out.push(target);
        }
        (!out.is_empty()).then_some(out)
    }
}

impl CompactSam {
    pub(super) fn slot(
        &mut self,
        lex: &Lexicon,
        tail: &[u32],
        cap: usize,
    ) -> Option<(usize, Vec<u32>)> {
        if tail.len() < WIDTH || lex.1.is_empty() || cap == 0 {
            return None;
        }
        let slot = ContextIndex::slots_for(lex, tail)[1]?;
        self.context.update(lex, &self.tokens);
        for end in self.context.slots[slot] {
            if end == u32::MAX {
                continue;
            }
            let ep = end as usize;
            let n = self.avail_after(tail, ep, cap.min(24));
            if n == 0 {
                continue;
            }
            let next = &self.tokens[ep + 1..][..n];
            for len in (WIDTH..=tail.len().min(ep + 1).min(32)).rev() {
                if let Some(v) = lex.rebind(
                    &self.tokens[ep + 1 - len..=ep],
                    &tail[tail.len() - len..],
                    next,
                ) {
                    return Some((len, v));
                }
            }
        }
        None
    }
}

#[cfg(any(feature = "flash", test))]
impl super::WorkspaceSamScope {
    pub(crate) fn slot_hint(
        &self,
        lex: &Lexicon,
        tail: &[u32],
        cap: usize,
    ) -> Option<(usize, Vec<u32>)> {
        if !self.store.enabled || tail.len() < WIDTH || lex.1.is_empty() {
            return None;
        }
        let mut inner = self.store.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.tick = inner.tick.wrapping_add(1);
        let tick = inner.tick;
        let entry = inner.entries.iter_mut().find(|e| e.key == self.key)?;
        entry.last_used = tick;
        entry.sam.slot(lex, tail, cap)
    }
}

#[test]
fn rename_and_stop_on_unbound_or_ambiguous_pieces() {
    use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
    let text = [
        "user",
        " user",
        "account",
        " account",
        "(",
        ")",
        ";",
        "if",
        ".is_empty",
        "() {",
        " return",
        " Err",
        ".clone",
        "()); }",
        "other",
        "name",
        " User",
        " Account",
        "User",
        "Account",
        ".account",
    ];
    let id = |s: &str| text.iter().position(|&x| x == s).map(|i| i as u32);
    let lex = Lexicon(
        text.iter()
            .map(|s| super::fingerprint(s.as_bytes()))
            .collect(),
        text.iter()
            .enumerate()
            .map(|(i, s)| classify(s, i as u32, id))
            .collect(),
    );
    let old = [0, 8, 4, 5, 6, 0, 12, 4, 5, 6, 4, 0, 5, 6];
    let live = old.map(|t| if t == 0 { 2 } else { t });
    let next = [7, 1, 8, 9, 10, 11, 4, 0, 12, 13, 14, 0];
    let expected = [7, 3, 8, 9, 10, 11, 4, 2, 12, 13];
    assert_eq!(lex.rebind(&old, &live, &next).unwrap(), expected);
    assert_eq!(
        lex.prompt_hint(&[&old[..], &next[..]].concat(), &live, 5)
            .unwrap(),
        expected[..5]
    );
    assert!(lex.prompt_hint(&[], &live, 5).is_none());
    assert!(lex.rebind(&old, &live, &[14]).is_none());
    assert!(lex.rebind(&[0, 15, 5, 6], &[2, 15, 5, 6], &next).is_none());
    assert!(lex.rebind(&[0, 5], &[18, 5], &next).is_none());
    assert!(lex.rebind(&[0, 5], &[20, 5], &next).is_none());
    assert_eq!(lex.rebind(&[16, 5], &[17, 5], &[18]).unwrap(), [19]);
    let store = std::sync::Arc::new(WorkspaceSamStore::new());
    let scope =
        |key, name: &str| WorkspaceSamScope::new(WorkspaceSamKey::new(key, name), store.clone());
    scope(1, "a").observe_tokens(&[&old[..], &next[..]].concat());
    assert_eq!(
        scope(1, "a").slot_hint(&lex, &live, 24).unwrap().1,
        expected
    );
    assert!(scope(2, "a").slot_hint(&lex, &live, 24).is_none());
    assert!(scope(1, "b").slot_hint(&lex, &live, 24).is_none());
}
