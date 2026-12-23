//! Request-local hints only. The target still verifies every proposed ID.
const MAX: usize = 32;

/// The only IDs we synthesize. Never assume consecutive vocabulary IDs.
#[derive(Default)]
pub struct Shortlist(pub [Option<u32>; 10]);

/// Try three aligned rows, allowing a constant step in each decimal column.
/// A row may start mid-record. A carry is emitted as separate digit tokens.
pub fn propose_series(ids: &[u32], vocab: &Shortlist, window: usize) -> Vec<u32> {
    let limit = window.min(MAX);
    if limit == 0 {
        return vec![];
    }
    let digit = |t| {
        vocab
            .0
            .iter()
            .position(|&id| id == Some(t))
            .map(|i| i as i32)
    };
    'rows: for width in 1..=(ids.len().saturating_sub(1) / 2).min(64) {
        // A list may start at the first number without its leading delimiter.
        // Only fill literal delimiters, never missing arithmetic evidence.
        let missing = (3 * width).saturating_sub(ids.len());
        let mut padded;
        let rows = if missing == 0 {
            &ids[ids.len() - 3 * width..]
        } else {
            let start = ids.len() - 2 * width;
            let prefix = &ids[start..start + missing];
            if digit(ids[0]).is_none()
                || prefix.iter().any(|&id| digit(id).is_some())
                || ids[start] != ids[start + width]
            {
                continue;
            }
            padded = Vec::with_capacity(3 * width);
            padded.extend_from_slice(prefix);
            padded.extend_from_slice(ids);
            &padded[..]
        };
        // Keep only varying decimal fields. Cap them at 12 digits so
        // even a 32-step extrapolation is comfortably inside i64.
        let last = &rows[2 * width..];
        let mut fields = Vec::new();
        let mut i = 0;
        while i < width {
            if digit(last[i]).is_none() {
                if rows[i] != last[i] || rows[width + i] != last[i] {
                    continue 'rows;
                }
                i += 1;
                continue;
            }
            let start = i;
            let mut values = [0i64; 3];
            while i < width && digit(last[i]).is_some() {
                if i - start == 12 {
                    continue 'rows;
                }
                for (r, value) in values.iter_mut().enumerate() {
                    let Some(d) = digit(rows[r * width + i]) else {
                        continue 'rows;
                    };
                    *value = *value * 10 + i64::from(d);
                }
                i += 1;
            }
            let [a, b, c] = values;
            if b - a != c - b {
                continue 'rows;
            }
            if c != b {
                fields.push((start, i, c, c - b));
            }
        }
        if missing > 0 && fields.is_empty() {
            continue;
        }
        let mut out = Vec::with_capacity(limit);
        for repeat in 1..=limit {
            let mut pos = 0;
            for &(start, end, base, step) in &fields {
                out.extend(last[pos..start].iter().take(limit - out.len()));
                if out.len() == limit {
                    return out;
                }
                let value = base + step * repeat as i64;
                if value < 0 {
                    return out;
                }
                for byte in format!("{value:0width$}", width = end - start).bytes() {
                    let Some(id) = vocab.0[(byte - b'0') as usize] else {
                        return out;
                    };
                    out.push(id);
                    if out.len() == limit {
                        return out;
                    }
                }
                pos = end;
            }
            out.extend(last[pos..].iter().take(limit - out.len()));
            if out.len() == limit {
                return out;
            }
        }
        return out;
    }
    vec![]
}

pub fn replaces_launch(
    match_len: usize,
    proposals: usize,
    window: usize,
    policy_trusts: bool,
    constrained: bool,
) -> bool {
    window > 0 && match_len >= 16 && proposals >= window && policy_trusts && !constrained
}

const BUCKETS: usize = 4096;
type Bucket = [usize; 4];
/// The caller retains the prompt. Positions reference ends of matching grams.
pub struct SuffixIndex {
    tables: [Vec<Bucket>; 2],
    cursor: Option<(usize, usize)>,
}
fn hash(gram: &[u32]) -> usize {
    gram.iter()
        .fold(0usize, |h, &t| h.wrapping_mul(16777619) ^ t as usize)
        % BUCKETS
}
impl SuffixIndex {
    pub fn new(prompt: &[u32]) -> Self {
        let mut tables = [vec![[0; 4]; BUCKETS], vec![[0; 4]; BUCKETS]];
        for (table, k) in tables.iter_mut().zip([3, 8]) {
            for end in k..prompt.len() {
                let bucket = &mut table[hash(&prompt[end - k..end])];
                bucket.rotate_right(1);
                bucket[0] = end;
            }
        }
        Self {
            tables,
            cursor: None,
        }
    }
    pub fn lookup<'a>(
        &mut self,
        source: &'a [u32],
        output: &[u32],
        window: usize,
    ) -> (usize, &'a [u32]) {
        let mut best = (0, 0);
        let score = |end: usize| {
            source[..end]
                .iter()
                .rev()
                .zip(output.iter().rev())
                .take(64)
                .take_while(|(a, b)| a == b)
                .count()
        };
        if let Some((end, n)) = self.cursor.take() {
            if let Some(next) = output
                .len()
                .checked_sub(n)
                .and_then(|d| end.checked_add(d))
                .filter(|&p| p < source.len())
            {
                let len = score(next);
                if len >= 16 && source.len() - next >= window {
                    best = (len, next)
                }
            }
        }
        if best.0 == 0 {
            for (table, k) in self.tables.iter().zip([3, 8]).rev() {
                if output.len() < k {
                    continue;
                }
                for &end in &table[hash(&output[output.len() - k..])] {
                    if end < k || end >= source.len() {
                        continue;
                    }
                    let len = score(end);
                    if len >= k
                        && (len.min(16), (source.len() - end).min(window), len)
                            > (best.0.min(16), (source.len() - best.1).min(window), best.0)
                    {
                        best = (len, end)
                    }
                }
            }
        }
        if best.0 == 0 {
            return (0, &[]);
        }
        self.cursor = Some((best.1, output.len()));
        (
            best.0,
            &source[best.1..][..window.min(MAX).min(source.len() - best.1)],
        )
    }
}

#[derive(Clone, Default)]
struct Mean {
    n: u32,
    value: f64,
}
impl Mean {
    fn add(&mut self, x: f64) {
        self.n = (self.n + 1).min(16);
        self.value += (x - self.value) / self.n as f64;
    }
}

/// Supply measured round milliseconds or deterministic synthetic costs in tests.
/// Cost slot zero is plain decode. Other slots count attempted draft tokens.
#[derive(Clone, Default)]
pub struct DraftPolicy {
    cost: [Mean; MAX],
    plain: Mean,
    acceptance: [Mean; 9],
    committed: Mean,
    elapsed: Mean,
    pause: usize,
    backoff: usize,
}
impl DraftPolicy {
    fn bin(p: f64) -> usize {
        ((p * 9.) as usize).min(8)
    }
    pub fn chance_rate(&self, p: f64) -> f64 {
        if !p.is_finite() {
            return 0.;
        }
        let m = &self.acceptance[Self::bin(p)];
        (m.value * m.n as f64 + 2. * p.clamp(0., 1.)) / (m.n as f64 + 2.)
    }
    pub fn cost_ms(&self, t: usize) -> f64 {
        let m = if t == 0 {
            &self.plain
        } else {
            &self.cost[t.min(MAX) - 1]
        };
        if m.n > 0 {
            m.value
        } else {
            self.plain.value * (1. + 0.25 * t as f64)
        }
    }
    pub fn plain_rate(&self) -> f64 {
        if self.plain.n == 0 {
            0.
        } else {
            1. / self.cost_ms(0)
        }
    }
    pub fn drafting_rate(&self) -> f64 {
        if self.elapsed.n == 0 {
            0.
        } else {
            self.committed.value / self.elapsed.value
        }
    }
    /// j is the zero-based candidate index, n the verification limit.
    pub fn may_verify(&self, chances: &[f64], j: usize, n: usize) -> bool {
        if j >= n.min(MAX) || j >= chances.len() {
            return false;
        }
        let mut survival = 1.;
        let mut expected = 1.;
        for &p in &chances[..j] {
            survival *= self.chance_rate(p);
            expected += survival;
        }
        self.cost_ms(j) == 0.
            || (expected + survival * self.chance_rate(chances[j])) * self.cost_ms(j)
                > expected * self.cost_ms(j + 1)
    }
    pub fn observe(&mut self, attempts: usize, accepted: usize, ms: f64, chances: &[f64]) {
        if !ms.is_finite() || ms <= 0. || accepted > attempts {
            return;
        }
        if attempts == 0 {
            self.plain.add(ms);
            return;
        }
        self.cost[attempts.min(MAX) - 1].add(ms);
        self.committed.add(1. + accepted as f64);
        self.elapsed.add(ms);
        self.calibrate(chances, accepted);
        self.update_pause();
    }
    pub fn calibrate(&mut self, chances: &[f64], accepted: usize) {
        for (i, &p) in chances.iter().take(accepted.saturating_add(1)).enumerate() {
            self.acceptance[Self::bin(p)].add(f64::from(i < accepted));
        }
    }
    fn update_pause(&mut self) {
        if self.elapsed.n >= 3 && self.plain.n > 0 {
            if self.drafting_rate() < self.plain_rate() {
                self.backoff = (2 * self.backoff).clamp(2, 64);
                self.pause = self.backoff;
            } else {
                self.backoff = 0;
            }
        }
    }
    pub fn draft_next(&mut self) -> bool {
        if self.pause > 0 {
            self.pause -= 1;
            return false;
        }
        self.plain.n > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ids(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }
    fn series(s: &str, n: usize) -> Vec<u32> {
        propose_series(
            &ids(s),
            &Shortlist(std::array::from_fn(|i| Some(48 + i as u32))),
            n,
        )
    }
    #[test]
    fn json_array() {
        let expected = r#"{"id":4},{"id":5},"#;
        assert_eq!(
            series(r#"[{"id":1},{"id":2},{"id":3},"#, expected.len()),
            ids(expected)
        );
    }
    #[test]
    fn numbered_list_and_decimal_carry() {
        assert_eq!(series("1. x\n2. x\n3. x\n", 5), ids("4. x\n"));
        assert_eq!(series("19,20,21,", 6), ids("22,23,"));
        assert_eq!(series("17,18,19,", 6), ids("20,21,"));
        assert_eq!(series("7,8,9,", 6), ids("10,11,"));
        assert_eq!(series("1, 2, 3", 3), ids(", 4"));
    }
    #[test]
    fn code_and_limits() {
        let row = "let x = foo();\n";
        for n in [0, 1, 7, 32, 64] {
            assert_eq!(series(&row.repeat(3), n), ids(&row.repeat(3))[..n.min(32)]);
        }
        assert_eq!(series(&"x".repeat(3), usize::MAX).len(), 32);
    }
    #[test]
    fn no_numeric_inference_from_token_ids() {
        assert!(series("The clouds drift slowly above the bay.", 7).is_empty());
        assert!(propose_series(&[1, 2, 3], &Shortlist::default(), 7).is_empty());
        let vocab = Shortlist(std::array::from_fn(|i| Some(99 - i as u32)));
        assert_eq!(propose_series(&[98, 97, 96], &vocab, 1), [95]);
    }
    #[test]
    fn sticky_quote_survives_trigram_churn_and_resyncs() {
        let mut source: Vec<u32> = (0..100).collect();
        for i in 0..20 {
            source.extend([400 + i, 13, 14, 15, 500]);
        }
        let mut index = SuffixIndex::new(&source);
        assert_eq!(
            index.lookup(&source, &source[..16], 7),
            (16, &source[16..23])
        );
        // Erase both directories to demonstrate that advancement needs no probe.
        for table in &mut index.tables {
            table.fill([0; 4]);
        }
        assert_eq!(
            index.lookup(&source, &source[..20], 7),
            (20, &source[20..27])
        );
        assert_eq!(index.lookup(&source, &[9, 9, 9], 7).0, 0);
        assert_eq!(
            SuffixIndex::new(&source)
                .lookup(&source, &[13, 14, 15], 1)
                .0,
            3
        );
    }
    #[test]
    fn launch_gates() {
        assert!(replaces_launch(16, 7, 7, true, false));
        for (len, n, w, trust, locked) in [
            (15, 7, 7, true, false),
            (16, 6, 7, true, false),
            (16, 7, 7, false, false),
            (16, 7, 7, true, true),
            (16, 0, 0, true, false),
        ] {
            assert!(!replaces_launch(len, n, w, trust, locked));
        }
    }
    #[test]
    fn deterministic_cost_and_confidence() {
        let mut p = DraftPolicy::default();
        assert!(!p.draft_next());
        p.observe(0, 0, 10., &[]);
        assert!(p.draft_next());
        assert!(p.may_verify(&[0.9], 0, 2));
        assert!(!p.may_verify(&[0.9, 0.01], 1, 2));
        p.observe(1, 0, 21., &[0.9]);
        assert!(p.chance_rate(0.9) < 0.9);
        assert_eq!(p.chance_rate(0.4), 0.4);
        assert!(!p.may_verify(&[1.], 0, 1));
        assert!(!p.may_verify(&[], 0, 0));
    }
    #[test]
    fn losing_rounds_pause_and_reprobe() {
        let mut p = DraftPolicy::default();
        p.observe(0, 0, 1., &[]);
        for _ in 0..2 {
            p.observe(2, 0, 2., &[]);
        }
        for gap in [2, 4, 8, 16, 32, 64, 64] {
            p.observe(2, 0, 2., &[]);
            for _ in 0..gap {
                assert!(!p.draft_next());
            }
            assert!(p.draft_next());
        }
        p.observe(32, 32, 1., &[]);
        assert!(p.drafting_rate() > p.plain_rate());
        assert!(p.draft_next());
    }
}
