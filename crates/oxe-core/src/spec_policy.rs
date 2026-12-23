//! Request-local hints only. The target still verifies every proposed ID.
pub const MAX_DRAFT: usize = 64;

/// The only IDs we synthesize. Never assume consecutive vocabulary IDs.
#[derive(Default)]
pub struct Shortlist(pub [Option<u32>; 10]);

impl Shortlist {
    fn digit(&self, token: u32) -> Option<i64> {
        self.0
            .iter()
            .position(|&id| id == Some(token))
            .map(|i| i as i64)
    }

    fn decimal(&self, field: &[u32]) -> Option<i64> {
        // Even 64 steps at the largest possible stride fit in i64.
        if field.len() > 12 {
            return None;
        }
        field
            .iter()
            .try_fold(0, |v, &id| Some(10 * v + self.digit(id)?))
    }
}

/// Convenience wrapper. The server reuses its own block via `propose_series_into`.
pub fn propose_series(ids: &[u32], vocab: &Shortlist, window: usize) -> Vec<u32> {
    let mut out = vec![0; window.min(MAX_DRAFT)];
    let n = propose_series_into(ids, vocab, &mut out);
    out.truncate(n);
    out
}

/// Match three consecutive records, starting at any phase of a record.
/// Collapse decimal runs to one column so carrying across 9 or 99 preserves
/// the alignment of subsequent fields. Literal columns must agree exactly.
pub fn propose_series_into(ids: &[u32], vocab: &Shortlist, out: &mut [u32]) -> usize {
    const ROW: usize = 64;
    let limit = out.len().min(MAX_DRAFT);
    if limit == 0 || ids.len() < 3 {
        return 0;
    }
    let ids = &ids[ids.len().saturating_sub(3 * ROW)..];
    // A stream consisting entirely of digits may itself be a sequence.
    // Require a consistent stride across the whole stream in that case.
    let digit_stream = ids.len() <= ROW && ids.iter().all(|&id| vocab.digit(id).is_some());
    if digit_stream
        && !ids.windows(3).all(|w| {
            vocab.digit(w[0]).unwrap() + vocab.digit(w[2]).unwrap()
                == 2 * vocab.digit(w[1]).unwrap()
        })
    {
        return 0;
    }
    let mut starts = [0u8; 3 * ROW + 1];
    let mut cols = 0;
    let mut in_number = false;
    for (i, &id) in ids.iter().enumerate() {
        let numeric = !digit_stream && vocab.digit(id).is_some();
        if !numeric || !in_number {
            starts[cols] = i as u8;
            cols += 1;
        }
        in_number = numeric;
    }
    starts[cols] = ids.len() as u8;
    let field = |i: usize| &ids[starts[i] as usize..starts[i + 1] as usize];

    'rows: for width in 1..=((cols.saturating_sub(1) / 2).min(ROW)) {
        let last = cols - width;
        let prev = last - width;
        if ids.len() - starts[last] as usize > ROW {
            break;
        }
        let mut steps = [0i64; ROW];
        let mut varying = false;
        let mut incomplete = false;
        for (i, step) in steps[..width].iter_mut().enumerate() {
            let c = field(last + i);
            let b = field(prev + i);
            let a = (prev + i).checked_sub(width).map(field);
            if c == b && a == Some(c) {
                continue;
            }
            if vocab.digit(c[0]).is_none() {
                // A bare list may lack its first separator, or start with an
                // array opener instead. Never invent missing numeric evidence.
                if c != b
                    || varying
                    || a.is_some_and(|x| prev + i != width || vocab.digit(x[0]).is_some())
                {
                    continue 'rows;
                }
                incomplete = true;
                continue;
            }
            let (Some(x), Some(y), Some(z)) = (
                a.and_then(|f| vocab.decimal(f)),
                vocab.decimal(b),
                vocab.decimal(c),
            ) else {
                continue 'rows;
            };
            if y - x != z - y || y == z {
                continue 'rows;
            }
            *step = z - y;
            varying = true;
        }
        if incomplete && !varying {
            continue;
        }

        let mut n = 0;
        for repeat in 1..=limit {
            for (i, &step) in steps[..width].iter().enumerate() {
                let c = field(last + i);
                if step == 0 {
                    let take = c.len().min(limit - n);
                    out[n..n + take].copy_from_slice(&c[..take]);
                    n += take;
                } else {
                    let value = vocab.decimal(c).unwrap() + step * repeat as i64;
                    if value < 0 {
                        return n;
                    }
                    let pad = if vocab.digit(c[0]) == Some(0) {
                        c.len()
                    } else {
                        1
                    };
                    let digits = (value.checked_ilog10().unwrap_or(0) as usize + 1).max(pad);
                    for power in (0..digits).rev().take(limit - n) {
                        let d = (value / 10_i64.pow(power as u32) % 10) as usize;
                        let Some(id) = vocab.0[d] else { return n };
                        out[n] = id;
                        n += 1;
                    }
                }
                if n == limit {
                    return n;
                }
            }
        }
        return n;
    }
    0
}

pub fn replaces_launch(
    match_len: usize,
    proposals: usize,
    window: usize,
    policy_trusts: bool,
    constrained: bool,
) -> bool {
    (1..=MAX_DRAFT).contains(&window)
        && match_len >= 16
        && proposals >= window
        && policy_trusts
        && !constrained
}

const BUCKETS: usize = 4096;
type Bucket = [usize; 4];
/// The caller retains the prompt. Positions reference ends of matching grams.
pub struct SuffixIndex {
    tables: [Vec<Bucket>; 2],
    cursor: Option<(usize, usize)>,
}
fn hash(gram: &[u32]) -> usize {
    let h = gram
        .iter()
        .fold(0usize, |h, &t| h.wrapping_mul(16777619) ^ t as usize);
    h ^ (h >> 16)
}
impl SuffixIndex {
    pub fn new(prompt: &[u32]) -> Self {
        let buckets = prompt.len().clamp(1, BUCKETS).next_power_of_two();
        let mut tables = [vec![[0; 4]; buckets], vec![[0; 4]; buckets]];
        for (table, k) in tables.iter_mut().zip([3, 8]) {
            for end in k..prompt.len() {
                let bucket = &mut table[hash(&prompt[end - k..end]) % buckets];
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
        let window = window.min(MAX_DRAFT);
        if window == 0 || output.len() < 3 {
            self.cursor = None;
            return (0, &[]);
        }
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
        // The cursor tracks committed output length, never the proposed end.
        // A shorter history can follow rewind. Recheck the actual IDs in either
        // direction, even if the caller replaced a suffix at the same length.
        if let Some((end, n)) = self.cursor.take() {
            let next = if output.len() >= n {
                end.checked_add(output.len() - n)
            } else {
                end.checked_sub(n - output.len())
            };
            if let Some(next) = next.filter(|&p| p < source.len()) {
                let len = score(next);
                if len >= 3 {
                    best = (len, next);
                }
            }
        }
        let rank = |(len, end)| (len, window.min(source.len() - end));
        let perfect = (output.len().min(64), window);
        for (table, k) in self.tables.iter().zip([3, 8]).rev() {
            if output.len() < k || rank(best) == perfect {
                continue;
            }
            let bucket = hash(&output[output.len() - k..]) % table.len();
            for &end in &table[bucket] {
                if end < k || end >= source.len() || end == best.1 {
                    continue;
                }
                let len = score(end);
                // Prefer the longest verified suffix. Break ties by usable
                // continuation length, then keep the sticky match.
                if len >= k && rank((len, end)) > rank(best) {
                    best = (len, end);
                }
            }
        }
        if best.0 == 0 {
            return (0, &[]);
        }
        self.cursor = Some((best.1, output.len()));
        (
            best.0,
            &source[best.1..][..window.min(source.len() - best.1)],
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
#[derive(Clone)]
pub struct DraftPolicy {
    cost: [Mean; MAX_DRAFT],
    plain: Mean,
    acceptance: [Mean; 9],
    committed: Mean,
    elapsed: Mean,
    pause: usize,
    backoff: usize,
}
impl Default for DraftPolicy {
    fn default() -> Self {
        Self {
            cost: std::array::from_fn(|_| Mean::default()),
            plain: Mean::default(),
            acceptance: Default::default(),
            committed: Mean::default(),
            elapsed: Mean::default(),
            pause: 0,
            backoff: 0,
        }
    }
}

impl DraftPolicy {
    // Ignore tiny synthetic durations before taking reciprocals or training confidence.
    const MIN_MS: f64 = 1e-12;

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    fn bin(p: f64) -> usize {
        ((p * 9.) as usize).min(8)
    }
    pub fn chance_rate(&self, p: f64) -> f64 {
        if p <= 0. || !p.is_finite() || p > 1. {
            return 0.;
        }
        let m = &self.acceptance[Self::bin(p)];
        (m.value * m.n as f64 + 2. * p) / (m.n as f64 + 2.)
    }
    pub fn cost_ms(&self, t: usize) -> f64 {
        let m = if t == 0 {
            &self.plain
        } else {
            &self.cost[t.min(MAX_DRAFT) - 1]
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
        if self.pause > 0 || j >= n.min(MAX_DRAFT) || j >= chances.len() {
            return false;
        }
        let mut survival = 1.;
        let mut expected = 1.;
        for &p in &chances[..j] {
            survival *= self.chance_rate(p);
            expected += survival;
        }
        let gain = survival * self.chance_rate(chances[j]);
        gain > 0.
            && (self.cost_ms(j) == 0.
                || (expected + gain) * self.cost_ms(j) > expected * self.cost_ms(j + 1))
    }
    pub fn observe(&mut self, attempts: usize, accepted: usize, ms: f64, chances: &[f64]) {
        if !ms.is_finite() || ms < Self::MIN_MS || accepted > attempts {
            return;
        }
        if attempts == 0 {
            self.plain.add(ms);
            return;
        }
        self.calibrate(&chances[..attempts.min(chances.len())], accepted);
        self.observe_draft(attempts, accepted, ms);
    }

    /// A paid draft can stop before its first verification. Charge wall time
    /// to the draft rate without training the plain or one-row cost estimate.
    pub fn observe_draft(&mut self, verified: usize, accepted: usize, ms: f64) {
        if !ms.is_finite() || ms < Self::MIN_MS || accepted > verified {
            return;
        }
        if verified > 0 && verified <= MAX_DRAFT {
            self.cost[verified - 1].add(ms);
        }
        self.committed.add(1. + accepted as f64);
        self.elapsed.add(ms);
        self.update_pause();
    }
    pub fn calibrate(&mut self, chances: &[f64], accepted: usize) {
        for (i, &p) in chances.iter().take(accepted.saturating_add(1)).enumerate() {
            if (0.0..=1.0).contains(&p) {
                self.acceptance[Self::bin(p)].add(f64::from(i < accepted));
            }
        }
    }
    fn update_pause(&mut self) {
        if (self.elapsed.n >= 3 || self.backoff > 0) && self.plain.n > 0 {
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
        if self.backoff > 0 {
            // Give the probe a fresh window. Stale costs or a cold first
            // launch must not veto every row of a recovered draft head.
            self.cost.fill(Mean::default());
            self.acceptance.fill(Mean::default());
            self.committed = Mean::default();
            self.elapsed = Mean::default();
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
            assert_eq!(
                series(&row.repeat(3), n),
                ids(&row.repeat(5))[..n.min(MAX_DRAFT)]
            );
        }
        assert_eq!(series(&"x".repeat(3), usize::MAX).len(), MAX_DRAFT);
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
            (64, 65, 65, true, false),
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

    #[test]
    fn arithmetic_crosses_widths_and_stops_before_negative_or_missing_digits() {
        for (history, next) in [
            ("1357", "91113"),
            ("[8,9,10", ",11,12"),
            ("95,98,101,", "104,107,"),
            ("003|006|009|", "012|015|"),
            ("12,10,8,", "6,4,2,0,"),
            ("9. abc\n10. abc\n11. abc\n", "12. abc\n"),
            ("f(3,8);f(6,7);f(9,6);", "f(12,5);f(15,4);"),
            (
                r#"{"i":8,"v":5},{"i":9,"v":7},{"i":10,"v":9},"#,
                r#"{"i":11,"v":11},"#,
            ),
        ] {
            assert_eq!(series(history, next.len()), ids(next), "{history}");
        }
        assert_eq!(series("6,4,2,", 64), ids("0,"));
        let mut missing = Shortlist(std::array::from_fn(|i| Some(48 + i as u32)));
        missing.0[5] = None;
        assert_eq!(propose_series(&ids("1,2,3,"), &missing, 64), ids("4,"));
    }

    #[test]
    fn series_is_bounded_and_needs_three_consistent_records() {
        for s in [
            "",
            "1",
            "19",
            "1,2,",
            "1,2,4,",
            "a1;b2;c3;",
            "ababa",
            "x=12;x=13;x=15;",
            "2024",
        ] {
            assert!(series(s, 8).is_empty(), "{s}");
        }
        let row = "x".repeat(63) + ";";
        let mut out = [u32::MAX; 65];
        let input = ids(&row.repeat(3));
        assert_eq!(
            propose_series_into(&input, &Shortlist::default(), &mut out),
            64
        );
        assert_eq!(&out[..64], &ids(&row));
        assert_eq!(out[64], u32::MAX);
    }

    #[test]
    fn longest_suffix_outranks_a_full_shorter_copy_and_sticky_ties() {
        let history: Vec<_> = (1..=24).collect();
        let mut source = history[8..].to_vec();
        source.extend(80..90);
        source.extend_from_slice(&history);
        source.push(97);
        let mut idx = SuffixIndex::new(&source);
        // A shorter sticky match has a full continuation but weaker evidence.
        idx.cursor = Some((16, 24));
        assert_eq!(idx.lookup(&source, &history, 7), (24, &[97][..]));
        assert_eq!(idx.lookup(&source, &history[21..], 2), (3, &[80, 81][..]));
        assert_eq!(idx.lookup(&source, &history, 0), (0, &[][..]));
        assert_eq!(idx.lookup(&[], &history, 4), (0, &[][..]));
    }

    #[test]
    fn cursor_tracks_only_kept_prefix_and_rewinds_even_after_eviction() {
        let source: Vec<_> = (1..=128).collect();
        let mut idx = SuffixIndex::new(&source);
        assert_eq!(idx.lookup(&source, &source[..20], 9).1, &source[20..29]);
        for dir in &mut idx.tables {
            dir.fill([0; 4]);
        }
        assert_eq!(idx.lookup(&source, &source[..23], 5), (23, &source[23..28]));
        assert_eq!(idx.lookup(&source, &source[..17], 5), (17, &source[17..22]));
        let mut changed = source[..18].to_vec();
        changed.push(200);
        assert_eq!(idx.lookup(&source, &changed, 5).0, 0);
        assert!(idx.cursor.is_none());
    }

    #[test]
    fn rates_use_total_wall_time_and_only_observed_edges() {
        let mut p = DraftPolicy::default();
        p.observe(0, 0, 4., &[]);
        p.observe(2, 2, 6., &[0.9, 0.9, 0.3]);
        p.observe(2, 0, 8., &[0.7, 0.4]);
        assert_eq!(p.plain_rate(), 0.25);
        assert_eq!(p.drafting_rate(), 4. / 14.);
        assert_eq!(p.cost_ms(2), 7.);
        assert!(p.chance_rate(0.9) > 0.9);
        assert!(p.chance_rate(0.7) < 0.7);
        assert_eq!(p.chance_rate(0.3), 0.3);
        assert_eq!(p.chance_rate(0.4), 0.4);
        for bad in [f64::NAN, f64::INFINITY, -1., 0.] {
            p.observe(1, 1, bad, &[0.4]);
            assert!(!p.may_verify(&[bad], 0, 1));
        }
        p.observe(1, 2, 1., &[0.4]);
        assert_eq!(p.drafting_rate(), 4. / 14.);
        assert!(!p.may_verify(&[0.9], 1, usize::MAX));
        assert!(!p.may_verify(&[0.9], 0, 0));
    }

    #[test]
    fn subnormal_times_do_not_train_rates_or_confidence() {
        let mut p = DraftPolicy::default();
        let ms = 1e-320;
        p.observe(0, 0, ms, &[]);
        p.observe(1, 1, ms, &[0.5]);
        p.observe_draft(1, 1, ms);
        assert_eq!(p.plain_rate(), 0.);
        assert_eq!(p.drafting_rate(), 0.);
        assert_eq!(p.cost_ms(1), 0.);
        assert_eq!(p.chance_rate(0.5), 0.5);
        assert!(!p.draft_next());
    }

    #[test]
    fn expensive_hits_and_zero_width_vetoes_pause_then_recover() {
        for width in [0, 1] {
            let mut p = DraftPolicy::default();
            p.observe(0, 0, 2., &[]);
            for _ in 0..3 {
                p.observe_draft(width, width, 6.);
            }
            assert_eq!(p.plain_rate(), 0.5);
            assert!(!p.may_verify(&[0.95], 0, 1));
            for _ in 0..2 {
                assert!(!p.draft_next());
                p.observe(0, 0, 2., &[]);
            }
            assert!(p.draft_next());
            assert!(p.may_verify(&[0.95], 0, 1));
            p.observe(1, 1, 3., &[0.95]);
            assert!(p.draft_next());
            assert_eq!(p.backoff, 0);
            assert_eq!(p.drafting_rate(), 2. / 3.);
            p.reset();
            assert_eq!(p.plain_rate(), 0.);
            assert_eq!(p.drafting_rate(), 0.);
            assert!(!p.draft_next());
        }
    }
}
