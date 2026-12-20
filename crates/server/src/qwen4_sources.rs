//! Read-only repository suffixes and session-local transition counts.
//! All outputs are hints for strict greedy verification, never KV or logits.
use std::{fs, io::Read, path::Path};

const LIMIT: usize = 2_000_000;
const FILE: usize = 512 * 1024;
const WINDOW: usize = 64;
const WIDTH: usize = 24;
const END: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Source {
    Local,
    Repo,
    Online,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Hint {
    pub source: Source,
    pub matched: usize,
    ids: [u32; WIDTH + 1],
    len: usize,
}

impl Hint {
    fn new(source: Source, matched: usize, tokens: &[u32]) -> Self {
        let mut ids = [0; WIDTH + 1];
        let len = tokens.len().min(ids.len());
        ids[..len].copy_from_slice(&tokens[..len]);
        Self {
            source,
            matched,
            ids,
            len,
        }
    }

    pub fn tokens(&self, cap: usize) -> &[u32] {
        &self.ids[..self.len.min(cap)]
    }

    fn advance(mut self, anchor: u32) -> Option<Self> {
        if self.len < 5 || self.ids[0] != anchor {
            return None;
        }
        self.ids.copy_within(1..self.len, 0);
        self.len -= 1;
        self.matched = (self.matched + 1).min(WINDOW);
        Some(self)
    }
}

#[derive(Default)]
struct Repo {
    ids: Vec<u32>,
    // Sorted endpoints, ordered by the reversed left context. Only neighbors
    // of the insertion point can maximize the common suffix.
    ends: Vec<u32>,
}

impl Repo {
    fn load(root: &Path, tok: &tokenizer::Tokenizer) -> std::io::Result<Self> {
        let mut repo = Self {
            ids: Vec::with_capacity(LIMIT),
            ends: Vec::with_capacity(LIMIT),
        };
        repo.visit(root, tok, 0, &mut 50_000, &mut (32 * 1024 * 1024))?;
        repo.sort();
        eprintln!(
            "qwen4 workspace indexed {} tokens including boundaries",
            repo.ids.len()
        );
        Ok(repo)
    }

    fn visit(
        &mut self,
        dir: &Path,
        tok: &tokenizer::Tokenizer,
        depth: usize,
        entries: &mut usize,
        bytes: &mut usize,
    ) -> std::io::Result<()> {
        let mut files = Vec::new();
        for entry in fs::read_dir(dir)?.take(*entries) {
            *entries -= 1;
            let Ok(entry) = entry else { continue };
            let name = entry.file_name();
            if name.as_encoded_bytes().starts_with(b".")
                || name == "target"
                || name == "node_modules"
            {
                continue;
            }
            files.push(name);
        }
        files.sort_unstable();
        for name in files {
            if self.ids.len() >= LIMIT || *bytes == 0 {
                break;
            }
            let path = dir.join(name);
            let Ok(meta) = path.symlink_metadata() else {
                continue;
            };
            if meta.is_dir() && depth < 24 {
                let _ = self.visit(&path, tok, depth + 1, entries, bytes);
            } else if meta.is_file()
                && meta.len() <= FILE as u64
                && matches!(
                    path.extension().and_then(|v| v.to_str()),
                    Some(
                        "rs" | "c"
                            | "h"
                            | "cpp"
                            | "mm"
                            | "metal"
                            | "py"
                            | "ts"
                            | "js"
                            | "md"
                            | "toml"
                            | "json"
                    )
                )
            {
                use std::os::unix::fs::OpenOptionsExt;
                let Ok(file) = fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                    .open(path)
                else {
                    continue;
                };
                let mut buf = Vec::new();
                let read = file
                    .take((FILE + 1).min(*bytes) as u64)
                    .read_to_end(&mut buf);
                *bytes -= buf.len();
                if read.is_err() || buf.len() > FILE || buf.contains(&0) {
                    continue;
                }
                if let Ok(text) = std::str::from_utf8(&buf) {
                    self.add(&tok.encode(text, false, false));
                }
            }
        }
        Ok(())
    }

    fn add(&mut self, ids: &[u32]) {
        let start = self.ids.len();
        self.ids.extend(ids.iter().take(LIMIT - start - 1));
        for end in start + 6..=self.ids.len().saturating_sub(4) {
            self.ends.push(end as u32);
        }
        self.ids.push(END);
    }

    fn key(ids: &[u32], end: u32) -> impl Iterator<Item = u32> + '_ {
        ids[..end as usize]
            .iter()
            .rev()
            .copied()
            .take(WINDOW)
            .take_while(|&t| t != END)
    }

    fn sort(&mut self) {
        let ids = &self.ids;
        self.ends
            .sort_unstable_by(|&a, &b| Self::key(ids, a).cmp(Self::key(ids, b)));
    }

    fn query(&self, tail: &[u32]) -> Option<Hint> {
        let query = tail.iter().rev().copied().take(WINDOW);
        let i = self
            .ends
            .partition_point(|&e| Self::key(&self.ids, e).cmp(query.clone()).is_lt());
        self.ends[i.saturating_sub(1)..(i + 1).min(self.ends.len())]
            .iter()
            .filter_map(|&end| {
                let matched = Self::key(&self.ids, end)
                    .zip(query.clone())
                    .take_while(|(a, b)| a == b)
                    .count();
                if matched < 6 {
                    return None;
                }
                let span = &self.ids[end as usize..];
                let len = span
                    .iter()
                    .take(WIDTH + 1)
                    .take_while(|&&t| t != END)
                    .count();
                Some(Hint::new(Source::Repo, matched, &span[..len]))
            })
            .max_by_key(|h| (h.matched, h.len))
    }
}

#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    token: u32,
    votes: u8,
}
struct Weights(Box<[Entry]>);

impl Weights {
    fn new() -> Self {
        Self(vec![Entry::default(); 65536].into_boxed_slice())
    }
    fn key(ids: &[u32]) -> u64 {
        ids.iter().fold(ids.len() as u64, |v, &t| {
            (v ^ u64::from(t)).wrapping_mul(0x9e3779b97f4a7c15)
        })
    }
    fn learn(&mut self, history: &[u32], next: u32) {
        for n in [1, 3, 6, 12] {
            if history.len() < n {
                break;
            }
            let key = Self::key(&history[history.len() - n..]);
            let slot = &mut self.0[(key >> 48) as usize];
            if slot.key != key || slot.votes == 0 {
                *slot = Entry {
                    key,
                    token: next,
                    votes: 1,
                };
            } else if slot.token == next {
                slot.votes = slot.votes.saturating_add(1);
            } else {
                slot.votes -= 1;
            }
        }
    }
    fn query(&self, history: &[u32]) -> Option<Hint> {
        let mut buf = [0; 12 + WIDTH + 1];
        let start = history.len().min(12);
        buf[..start].copy_from_slice(&history[history.len() - start..]);
        let mut end = start;
        let mut matched = 0;
        while end < buf.len().min(start + WIDTH + 1) {
            let Some((n, t)) = [12, 6, 3, 1].into_iter().find_map(|n| {
                let key = Self::key(&buf[end.checked_sub(n)?..end]);
                let e = self.0[(key >> 48) as usize];
                let threshold = if n == 1 {
                    8
                } else if n == 3 {
                    3
                } else {
                    2
                };
                (e.key == key && e.votes >= threshold).then_some((n, e.token))
            }) else {
                break;
            };
            if end == start {
                matched = n;
            }
            buf[end] = t;
            end += 1;
        }
        (end >= start + 4 && matched >= 3)
            .then(|| Hint::new(Source::Online, matched, &buf[start..end]))
    }
}

#[derive(Default)]
pub(super) struct Sources {
    repo: Option<Repo>,
    weights: Option<Weights>,
    pub overlap: bool,
    pub ready: Option<(u32, Hint)>,
}

impl Sources {
    pub fn load(tok: &tokenizer::Tokenizer) -> Self {
        let repo = std::env::var_os("OXE_WORKSPACE_SAM")
            .filter(|s| !s.is_empty() && Path::new(s).is_dir())
            .and_then(|path| {
                Repo::load(Path::new(&path), tok)
                    .map_err(|err| eprintln!("workspace index unavailable: {err}"))
                    .ok()
            });
        Self {
            repo,
            weights: (std::env::var("OXE_ONLINE_FAST_WEIGHTS").as_deref() == Ok("1"))
                .then(Weights::new),
            overlap: std::env::var("OXE_ASYNC_DRAFT_OVERLAP").as_deref() == Ok("1"),
            ready: None,
        }
    }

    pub fn reset(&mut self) {
        self.ready = None;
        if let Some(w) = &mut self.weights {
            w.0.fill(Entry::default());
        }
    }
    pub fn rewind(&mut self, ids: &[u32]) {
        self.reset();
        if let Some(w) = &mut self.weights {
            for (i, &id) in ids.iter().enumerate() {
                w.learn(&ids[..i], id);
            }
        }
    }
    pub fn learn(&mut self, history: &[u32], token: u32) {
        if let Some(w) = &mut self.weights {
            w.learn(history, token);
        }
    }

    pub fn query(&self, history: &[u32], prefix: &[u32]) -> Option<Hint> {
        if self.repo.is_none() && self.weights.is_none() {
            return None;
        }
        let mut tail = [0; WINDOW];
        let n = history.len().min(WINDOW - prefix.len());
        tail[..n].copy_from_slice(&history[history.len() - n..]);
        tail[n..n + prefix.len()].copy_from_slice(prefix);
        let tail = &tail[..n + prefix.len()];
        self.repo
            .as_ref()
            .and_then(|r| r.query(tail))
            .into_iter()
            .chain(self.weights.as_ref().and_then(|w| w.query(tail)))
            .max_by_key(|h| h.matched)
    }
}

// Each candidate belongs to one exact path through the current tree.
pub(super) type Prepared = [Option<Hint>; WIDTH + 1];

pub(super) fn prepare(lookup: &super::PromptLookup, tokens: &[i32], parents: &[i32]) -> Prepared {
    let mut result = [None; WIDTH + 1];
    let mut path = [0; WIDTH + 1];
    let mut local = Vec::with_capacity(WIDTH + 1);
    for (i, slot) in result.iter_mut().enumerate().take(tokens.len()) {
        let mut j = i;
        let mut start = path.len();
        loop {
            start -= 1;
            path[start] = tokens[j] as u32;
            if j == 0 {
                break;
            }
            j = parents[j] as usize;
        }
        let prefix = &path[start..];
        *slot = lookup.sources.query(&lookup.toks, prefix);
        if let Some(matched) = lookup
            .native_sam
            .as_ref()
            .and_then(|s| s.try_draft_after(prefix, 4, WIDTH + 1, &mut local))
        {
            if local.len() >= 5 && matched >= slot.map_or(0, |h| h.matched) {
                *slot = Some(Hint::new(Source::Local, matched, &local));
            }
        }
    }
    result
}

pub(super) fn confirmed(prepared: &Prepared, row: usize, winner: u32) -> Option<Hint> {
    prepared[row]?.advance(winner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_suffix_stays_inside_one_file() {
        let mut r = Repo::default();
        r.add(&[99, 2, 3, 4, 5, 6, 7, 88, 89, 90, 91]);
        r.add(&(1..=48).collect::<Vec<_>>());
        r.sort();
        let hit = r.query(&[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert_eq!(hit.matched, 7);
        assert_eq!(hit.tokens(24), &(8..32).collect::<Vec<_>>());
        assert_eq!(
            r.query(&[99, 2, 3, 4, 5, 6, 7]).unwrap().tokens(24),
            &[88, 89, 90, 91]
        );
        assert!(r.query(&[3, 4, 5, 6, 7]).is_none());
        assert!(r.query(&[88, 89, 90, 91, 1, 2, 3]).is_none());
        assert!(r.query(&[40, 41, 42, 43, 44, 45]).is_none());
    }

    #[test]
    fn learn_only_repeated_transitions_and_invalidate_on_rewind() {
        let mut s = Sources {
            weights: Some(Weights::new()),
            ..Default::default()
        };
        let ids: Vec<_> = (1..=32).collect();
        for pass in 0..2 {
            for (i, &t) in ids.iter().enumerate() {
                s.learn(&ids[..i], t);
            }
            assert_eq!(s.query(&ids[..11], &[12]).is_some(), pass == 1);
        }
        let h = s.query(&ids[..11], &[12]).unwrap();
        assert_eq!(h.source, Source::Online);
        assert_eq!(h.tokens(4), &[13, 14, 15, 16]);
        s.rewind(&ids[..12]);
        assert!(s.query(&ids[..11], &[12]).is_none());
        assert!(std::mem::size_of::<Entry>() * 65536 < 4 * 1024 * 1024);
    }

    #[test]
    fn overlap_checks_both_path_and_target_anchor() {
        let mut lookup = super::super::PromptLookup::new();
        let mut repo = Repo::default();
        repo.add(&(1..40).collect::<Vec<_>>());
        repo.sort();
        lookup.sources.repo = Some(repo);
        lookup.extend(&[1, 2, 3, 4]);
        let prepared = prepare(&lookup, &[5, 99, 6], &[-1, 0, 0]);
        assert!(confirmed(&prepared, 1, 7).is_none());
        assert!(confirmed(&prepared, 2, 99).is_none());
        assert_eq!(
            confirmed(&prepared, 2, 7).unwrap().tokens(4),
            &[8, 9, 10, 11]
        );
    }

    #[test]
    fn scanner_uses_model_tokens_and_skips_generated_and_binary_files() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        for dir in [".git", "target", "node_modules"] {
            fs::create_dir(root.join(dir)).unwrap();
            fs::write(root.join(dir).join("skip.rs"), "skipped content").unwrap();
        }
        fs::write(root.join("binary.rs"), b"ignored\0binary").unwrap();
        fs::write(root.join("ignored.txt"), "ignored").unwrap();
        fs::write(root.join("huge.py"), vec![b'a'; FILE + 1]).unwrap();
        let src = r#"fn main() { println!("hello"); }"#;
        fs::write(root.join("lib.rs"), src).unwrap();
        std::os::unix::fs::symlink(root.join("lib.rs"), root.join("alias.rs")).unwrap();
        let tok = crate::tests_hotfix::synthetic_tokenizer();
        let r = Repo::load(root, &tok).unwrap();
        let mut expected = tok.encode(src, false, false);
        expected.push(END);
        assert_eq!(r.ids, expected);
    }

    #[test]
    fn learned_transitions_follow_the_named_tenant() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
        let store = std::sync::Arc::new(WorkspaceSamStore::new());
        let scope =
            |tenant| WorkspaceSamScope::new(WorkspaceSamKey::new(tenant, "edit"), store.clone());
        let mut l = super::super::PromptLookup::new();
        l.sources.weights = Some(Weights::new());
        l.bind_history(Some(&scope(1)));
        let ids: Vec<_> = (1..=32).collect();
        for _ in 0..2 {
            l.extend(&ids);
            l.clear();
        }
        l.bind_history(Some(&scope(1)));
        assert!(l.sources.query(&ids[..11], &[12]).is_some());
        l.bind_history(Some(&scope(2)));
        assert!(l.sources.query(&ids[..11], &[12]).is_none());
    }
}
