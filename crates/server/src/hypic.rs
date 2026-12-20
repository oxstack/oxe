//! Live mid-prompt edits only. Never infer causal equivalence from token overlap.
use std::sync::atomic::AtomicU64;

pub(crate) static ATTEMPTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static SAVED: AtomicU64 = AtomicU64::new(0);
pub(crate) static FALLBACKS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1" | "on"))
}

#[derive(Debug, PartialEq)]
pub(crate) struct Edit {
    pub prefix: usize,
    pub new_end: usize,
    pub suffix: usize,
    pub delta: isize,
}

pub(crate) fn detect(old: &[u32], new: &[u32]) -> Option<Edit> {
    const LIMIT: usize = 256;
    if old.len().min(new.len()) < 1280 || old.len().abs_diff(new.len()) > LIMIT {
        return None;
    }
    let prefix = old.iter().zip(new).take_while(|(a, b)| a == b).count();
    if prefix < 256 {
        return None;
    }
    let suffix = old[prefix..]
        .iter()
        .rev()
        .zip(new[prefix..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    if suffix < 1024 {
        return None;
    }
    let new_end = new.len() - suffix;
    let a = &old[prefix..old.len() - suffix];
    let b = &new[prefix..new_end];
    // Conservative single-hunk rule. Even a shared interior token could
    // separate two edits. Bound the quadratic check independently of context.
    if a.len().max(b.len()) > LIMIT
        || (a.is_empty() && b.is_empty())
        || a.iter().any(|t| b.contains(t))
    {
        return None;
    }
    Some(Edit {
        prefix,
        new_end,
        suffix,
        delta: b.len() as isize - a.len() as isize,
    })
}

#[test]
fn localized_edits() {
    let prompt = |mid: &[u32], n| [vec![0; 256], mid.to_vec(), vec![9; n]].concat();
    for (a, b, delta) in [
        (&[][..], &[1, 2][..], 2),
        (&[1, 2], &[], -2),
        (&[1], &[2], 0),
    ] {
        assert_eq!(
            detect(&prompt(a, 1024), &prompt(b, 1024)),
            Some(Edit {
                prefix: 256,
                new_end: 256 + b.len(),
                suffix: 1024,
                delta
            })
        );
    }
    for n in [0, 1023] {
        assert!(detect(&prompt(&[1], n), &prompt(&[2], n)).is_none());
    }
    assert!(detect(&prompt(&[1, 3, 4], 1024), &prompt(&[2, 3, 5], 1024)).is_none());
    assert!(detect(&prompt(&[1], 1024)[1..], &prompt(&[2], 1024)[1..]).is_none());
    assert!(detect(&prompt(&[1], 1024), &prompt(&[1], 1024)).is_none());
}
