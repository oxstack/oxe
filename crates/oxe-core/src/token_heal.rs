//! One-token boundary repair using decoded bytes, including partial UTF-8.
//! Index ordinary pieces only (exclude control and special tokens).
use std::collections::HashSet;

#[derive(Debug, Clone, Copy)]
pub struct Piece<'a> {
    pub id: u32,
    pub bytes: &'a [u8],
}

pub struct TokenHealer<'a>(&'a [Piece<'a>]);

#[derive(Debug)]
pub struct Healing<'a> {
    /// Prefill this many prompt tokens, then constrain one target draw to
    /// candidates. Zero means the caller needs an initial target distribution
    /// for empty prompt context.
    pub prefill_tokens: usize,
    pub candidates: &'a [Piece<'a>],
    prefix_len: usize,
}
impl<'a> Healing<'a> {
    /// Mask the first target distribution before sampling. Return None
    /// for a mismatched vocabulary, NaN or +infinity in an allowed score,
    /// or if no allowed score is finite.
    pub fn constrain<'b>(&self, logits: &[f32], scratch: &'b mut [f32]) -> Option<&'b [f32]> {
        if scratch.len() != logits.len() {
            return None;
        }
        scratch.fill(f32::NEG_INFINITY);
        let mut viable = false;
        for piece in self.candidates {
            let i = usize::try_from(piece.id).ok()?;
            let score = *logits.get(i)?;
            if score.is_nan() || score == f32::INFINITY {
                return None;
            }
            scratch[i] = score;
            viable |= score.is_finite();
        }
        viable.then_some(scratch)
    }

    /// Emit only the newly generated suffix. Reject an unconstrained draw.
    pub fn suffix(&self, verified: u32) -> Option<&'a [u8]> {
        self.candidates
            .iter()
            .find(|p| p.id == verified)?
            .bytes
            .get(self.prefix_len..)
    }
}
impl<'a> TokenHealer<'a> {
    /// Validate a borrowed vocabulary sorted by decoded bytes with unique IDs.
    pub fn new(sorted: &'a [Piece<'a>]) -> Option<Self> {
        if sorted.windows(2).any(|p| p[0].bytes > p[1].bytes) {
            return None;
        }
        let mut ids = HashSet::new();
        ids.try_reserve(sorted.len()).ok()?;
        sorted
            .iter()
            .all(|p| ids.insert(p.id))
            .then_some(Self(sorted))
    }
    /// Opt in only at a tokenizer-confirmed open boundary. Even in strict
    /// mode the original bytes must survive, including the exact-piece option.
    /// Supply the actual decoded final piece, in its prompt context.
    /// Enable healing on a one-token prompt only if the backend can produce
    /// the initial target distribution with zero prompt tokens prefilled.
    pub fn plan(
        &self,
        enabled: bool,
        open_boundary: bool,
        prompt: &[u8],
        tokens: &[u32],
        last: Piece<'_>,
    ) -> Option<Healing<'a>> {
        let (&last_id, prefill) = tokens.split_last()?;
        let prefix = last.bytes;
        if !enabled
            || !open_boundary
            || prefix.is_empty()
            || !prompt.ends_with(prefix)
            || last_id != last.id
        {
            return None;
        }
        let start = self.0.partition_point(|p| p.bytes < prefix);
        let tail = &self.0[start..];
        let candidates = &tail[..tail.partition_point(|p| p.bytes.starts_with(prefix))];
        if candidates.last()?.bytes.len() == prefix.len()
            || !candidates
                .iter()
                .any(|p| p.id == last.id && p.bytes == prefix)
        {
            return None;
        }
        Some(Healing {
            prefill_tokens: prefill.len(),
            candidates,
            prefix_len: prefix.len(),
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn byte_exact() {
        for (prompt, prefix, merged) in [
            (&b"http://"[..], &b"//"[..], &b"//www"[..]),
            (b"std::vec::Ve", b"Ve", b"Vec"),
            (br#"{"key":""#, b"\"", b"\"value"),
            (b"a ", b" ", b" word"),
            ("雪".as_bytes(), b"\xaa", b"\xaa!"),
            (b"\xe9\x9b", b"\xe9\x9b", "雪".as_bytes()),
        ] {
            let vocab = [
                Piece { id: 0, bytes: b"" },
                Piece {
                    id: 1,
                    bytes: prefix,
                },
                Piece {
                    id: 2,
                    bytes: merged,
                },
                Piece {
                    id: 3,
                    bytes: b"\xff",
                },
            ];
            let h = TokenHealer::new(&vocab).unwrap();
            let p = h.plan(true, true, prompt, &[8, 1], vocab[1]).unwrap();
            assert_eq!(p.prefill_tokens, 1);
            let mut scratch = [0.; 4];
            let masked = p.constrain(&[9., 1., 2., 10.], &mut scratch).unwrap();
            assert_eq!(masked, [f32::NEG_INFINITY, 1., 2., f32::NEG_INFINITY]);
            assert!(p.constrain(&[f32::NEG_INFINITY; 4], &mut scratch).is_none());
            assert_eq!(p.suffix(1), Some(&b""[..]));
            assert_eq!(p.suffix(2), Some(&merged[prefix.len()..]));
            assert_eq!(p.suffix(3), None);
            assert!(h.plan(false, true, prompt, &[1], vocab[1]).is_none());
            assert!(h.plan(true, false, prompt, &[1], vocab[1]).is_none());
        }
    }
    #[test]
    fn clean() {
        let piece = Piece {
            id: 1,
            bytes: b"end",
        };
        let vocab = [piece];
        let h = TokenHealer::new(&vocab).unwrap();
        assert!(h.plan(true, true, b"end", &[1], piece).is_none());
        assert!(h.plan(true, true, b"", &[], piece).is_none());
    }

    #[test]
    fn vocabulary_order_and_unique_ids() {
        let a = Piece { id: 7, bytes: b"a" };
        let b = Piece {
            id: 2,
            bytes: b"ab",
        };
        assert!(TokenHealer::new(&[b, a]).is_none());
        assert!(TokenHealer::new(&[a, b, Piece { bytes: b"ac", ..a }]).is_none());
    }

    #[test]
    fn one_token_with_duplicate_decoded_bytes() {
        let vocab = [
            Piece { id: 1, bytes: b"a" },
            Piece { id: 0, bytes: b"a" },
            Piece {
                id: 2,
                bytes: b"ab",
            },
        ];
        let h = TokenHealer::new(&vocab).unwrap();
        let p = h.plan(true, true, b"a", &[1], vocab[0]).unwrap();
        assert_eq!(p.prefill_tokens, 0);
        assert_eq!(p.candidates.len(), 3);
        assert_eq!(p.suffix(0), Some(&b""[..]));
        assert_eq!(p.suffix(1), Some(&b""[..]));
        assert_eq!(p.suffix(2), Some(&b"b"[..]));
        let mut scratch = [0.; 4];
        for invalid in [f32::NAN, f32::INFINITY] {
            assert!(p.constrain(&[1., invalid, 2., 0.], &mut scratch).is_none());
            assert_eq!(
                p.constrain(&[1., 0., 2., invalid], &mut scratch),
                Some(&[1., 0., 2., f32::NEG_INFINITY][..])
            );
        }
    }
}
