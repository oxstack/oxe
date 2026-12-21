//! All changes to prefix ownership happen under the same arena lock as
//! admission and drop. The final reference inherits the prefix charge.
use super::*;
use crate::graph::SharedPrefixKv;

impl NemoSession {
    pub(super) fn private_bytes(&self) -> u64 {
        let credit = if self.cohort {
            self.graph.kv.iter().map(|k| k.credit()).sum()
        } else {
            0
        };
        self.reserved as u64 * weights::kv_budget_mode(self.graph.shared.kv_mode) - credit
    }

    // A write inside the old prefix (state load, reset, deep rewind) needs
    // a fresh reservation. A failed charge leaves all logical rows intact.
    pub(super) fn detach(&mut self, arena: &mut Arena) -> Result<()> {
        let credit = self.reserved as u64 * weights::kv_budget_mode(self.graph.shared.kv_mode)
            - self.private_bytes();
        let available = self.graph.shared.available;
        if credit != 0 {
            arena.charge(credit, available)?;
        }
        let s = self.graph.s;
        for k in &mut self.graph.kv {
            if let Some(p) = k.prefix.take() {
                let row = 2 * k.words(s.att);
                let idx = k.index_words(s.idx);
                for (data, head, stride) in
                    [(&mut k.rows, &p.rows, row), (&mut k.index, &p.index, idx)]
                {
                    let n = k.shared * stride;
                    data.reserve_exact(self.reserved * stride - data.len());
                    data.extend_from_slice(&head[..n]);
                    data.rotate_right(n);
                }
                k.shared = 0;
            }
        }
        self.cohort = false;
        Ok(())
    }

    pub(super) fn coalesce(sessions: &mut [&mut Self], arena: &mut Arena) {
        for i in 0..sessions.len() {
            let (left, right) = sessions.split_at_mut(i + 1);
            let a = &mut left[i];
            for b in right {
                if b.cohort || a.graph.stats.fast_stq || b.graph.stats.fast_stq {
                    continue;
                }
                let n = if a.cohort {
                    a.graph.kv.iter().map(|k| k.shared).max().unwrap_or(0)
                } else {
                    a.tokens
                        .iter()
                        .zip(&b.tokens)
                        .take_while(|(x, y)| x == y)
                        .count()
                };
                if n == 0 || b.tokens.len() < n || a.tokens[..n] != b.tokens[..n] {
                    continue;
                }
                let s = a.graph.s;
                // A token match alone cannot certify restored or differently
                // tiled prefill. Require identical half bits, including -0.
                let mut bytes = 0;
                let mut peak = 0;
                let matches = a
                    .graph
                    .kv
                    .iter()
                    .zip(&b.graph.kv)
                    .enumerate()
                    .all(|(l, (x, y))| {
                        if x.rows.is_empty() && x.prefix.is_none() {
                            return y.rows.is_empty();
                        }
                        let len = n.saturating_sub(usize::from(l == 40));
                        if len == 0 {
                            return true;
                        }
                        let (rows, index) = match &x.prefix {
                            Some(p)
                                if x.shared == len
                                    && p.index.len() == len * x.index_words(s.idx) =>
                            {
                                (&p.rows[..], &p.index[..])
                            }
                            Some(_) => return false,
                            None => (&x.rows[..], &x.index[..]),
                        };
                        let size = len * (2 * x.words(s.att) + x.index_words(s.idx)) * 2;
                        bytes += size as u64;
                        peak = peak.max(size as u64);
                        [
                            (rows, &y.rows, 2 * x.words(s.att)),
                            (index, &y.index, x.index_words(s.idx)),
                        ]
                        .into_iter()
                        .all(|(src, dst, stride)| {
                            let end = len * stride;
                            src.len() >= end
                                && dst.len() >= end
                                && src[..end]
                                    .iter()
                                    .zip(dst)
                                    .all(|(u, v)| u.to_bits() == v.to_bits())
                        })
                    });
                if !matches || bytes == 0 {
                    continue;
                }
                let available = a.graph.shared.available;
                if !a.cohort
                    && (available)().unwrap_or(0) < RESERVE + peak + arena.cache.uncommitted_bytes()
                {
                    continue;
                }
                for (l, (x, y)) in a.graph.kv.iter_mut().zip(&mut b.graph.kv).enumerate() {
                    let len = n.saturating_sub(usize::from(l == 40));
                    if len == 0 || y.rows.is_empty() {
                        continue;
                    }
                    if x.prefix.is_none() {
                        x.prefix = Some(Arc::new(SharedPrefixKv {
                            rows: x.rows[..len * 2 * x.words(s.att)].into(),
                            index: x.index[..len * x.index_words(s.idx)].into(),
                        }));
                        trim(x, s, len, a.reserved);
                    }
                    y.prefix = x.prefix.clone();
                    trim(y, s, len, b.reserved);
                }
                let stats = &mut a.graph.stats;
                stats.cohort_hybrid_sessions += if a.cohort { 1 } else { 2 };
                if !a.cohort {
                    stats.cohort_hybrid_shared_tokens += n as u64;
                }
                stats.cohort_hybrid_kv_bytes_saved += bytes;
                a.cohort = true;
                b.cohort = true;
                arena.release(bytes, available);
            }
        }
    }
}

fn trim(k: &mut crate::graph::Kv, s: Shape, len: usize, reserved: usize) {
    let row = 2 * k.words(s.att);
    let idx = k.index_words(s.idx);
    for (data, stride) in [(&mut k.rows, row), (&mut k.index, idx)] {
        data.drain(..len * stride);
        data.shrink_to((reserved - len) * stride);
    }
    k.shared = len;
}
