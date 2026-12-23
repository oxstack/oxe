//! Usage: oxe-trace-sim SLAB_BYTES A PIN_BYTES RING_BYTES < trace.csv
//! One step per round. Demand coalesces repeated experts in first-use order.
use std::collections::{BTreeMap as Map, BTreeSet as Set, VecDeque};
use std::io::{self, BufRead, Read};

// Bound the trace and the quadratic training work on shared-memory hosts.
const MAX_REQUESTS: usize = 1_000_000;
const MAX_PAIRS: usize = 2_000_000;
type Key = (u32, u32);
type Bytes = u128;
#[derive(Default)]
struct Trace {
    sizes: Map<Key, Bytes>,
    rounds: Map<u64, Vec<Key>>,
}
impl Trace {
    fn read(input: impl BufRead) -> Result<Self, String> {
        let mut t = Self::default();
        let mut seen = Set::new();
        let mut prev = None;
        let mut input = input;
        let mut rows = 0;
        loop {
            let mut line = String::new();
            let bytes = input
                .by_ref()
                .take(129)
                .read_line(&mut line)
                .map_err(|e| e.to_string())?;
            if bytes == 0 {
                break;
            }
            rows += 1;
            if bytes > 128 || rows > MAX_REQUESTS {
                return Err("trace exceeds input limits".into());
            }

            let fields = line
                .split(',')
                .map(|s| s.trim().parse::<u64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| "expected unsigned CSV")?;
            let &[step, l, id, size] = fields.as_slice() else {
                return Err("expected step,layer,id,bytes".into());
            };
            let k = (
                u32::try_from(l).map_err(|_| "layer")?,
                u32::try_from(id).map_err(|_| "expert")?,
            );
            if prev.is_some_and(|p| p > (step, l))
                || size == 0
                || t.sizes
                    .insert(k, size.into())
                    .is_some_and(|s| s != Bytes::from(size))
            {
                return Err("unordered trace, zero or changing extent".into());
            }
            if prev != Some((step, l)) {
                seen.clear()
            }
            prev = Some((step, l));
            if seen.insert(k) {
                t.rounds.entry(step).or_default().push(k)
            }
        }
        if t.rounds.is_empty() {
            return Err("empty trace".into());
        }
        for h in 1..=4 {
            let mut pairs = 0;
            for round in t.rounds.values() {
                let mut widths = Map::new();
                for &(l, _) in round {
                    *widths.entry(l).or_insert(0usize) += 1;
                    if let Some(width) = l.checked_sub(h).and_then(|layer| widths.get(&layer)) {
                        pairs += width;
                        if pairs > MAX_PAIRS {
                            return Err("too many co-activations".into());
                        }
                    }
                }
            }
        }
        Ok(t)
    }
    // Unit-byte MIN with bypass. Aggregate equal next-use bytes into intervals.
    fn oracle(&self, budget: Bytes) -> Bytes {
        let keys = self.rounds.values().flatten().copied().collect::<Vec<_>>();
        let mut next = vec![usize::MAX; keys.len()];
        let mut last = Map::new();
        for (i, &k) in keys.iter().enumerate().rev() {
            if let Some(j) = last.insert(k, i) {
                next[i] = j
            }
        }
        let mut retained = Map::new();
        let (mut used, mut hits) = (0, 0);
        for (i, k) in keys.iter().enumerate() {
            let hit = retained.remove(&i).unwrap_or(0);
            hits += hit;
            used -= hit;
            if next[i] != usize::MAX {
                retained.insert(next[i], self.sizes[k]);
                used += self.sizes[k];
                while used > budget {
                    let (j, n) = retained.pop_last().unwrap();
                    let drop = n.min(used - budget);
                    if n > drop {
                        retained.insert(j, n - drop);
                    }
                    used -= drop;
                }
            }
        }
        hits
    }
    fn replay(&self, budget: Bytes, pin: Bytes, ring: Bytes, h: u32) -> (Bytes, Bytes) {
        let mut hot = Map::new();
        let mut pinned = Set::new();
        let mut protected = 0;
        let mut rank = Set::new();
        let mut fifo = VecDeque::new();
        let mut freq = Map::new();
        let mut pairs: Map<Key, Map<Key, usize>> = Map::new();
        let (mut used, mut speculative, mut hits, mut fetched, mut clock) = (0, 0, 0, 0, 0);
        for round in self.rounds.values() {
            let mut sources: Map<u32, Vec<Key>> = Map::new();
            for &k in round {
                clock += 1;
                let size = self.sizes[&k];
                let count = freq.entry(k).or_insert(0usize);
                *count += 1;
                if let Some(old) = hot.remove(&k) {
                    rank.remove(&old);
                    hits += size;
                    used -= size;
                } else if let Some(j) = fifo.iter().position(|&v| v == k) {
                    fifo.remove(j);
                    speculative -= size;
                    hits += size;
                }
                if pinned.contains(&k) || size <= budget - ring - protected {
                    while used + size > budget - ring {
                        let (_, _, victim) = rank.pop_first().unwrap();
                        hot.remove(&victim);
                        used -= self.sizes[&victim];
                    }
                    let entry = (*count, clock, k);
                    if !pinned.contains(&k) {
                        rank.insert(entry);
                    }
                    hot.insert(k, entry);
                    used += size;
                }
                if h > 0 {
                    if let Some(layer) = k.0.checked_sub(h).and_then(|l| sources.get(&l)) {
                        for &src in layer {
                            *pairs.entry(src).or_default().entry(k).or_default() += 1;
                        }
                    }
                    sources.entry(k.0).or_default().push(k);
                    if let Some((&guess, _)) = pairs
                        .get(&k)
                        .and_then(|m| m.iter().max_by_key(|(_, n)| **n))
                    {
                        let n = self.sizes[&guess];
                        if n <= ring && !hot.contains_key(&guess) && !fifo.contains(&guess) {
                            while speculative + n > ring {
                                speculative -= self.sizes[&fifo.pop_front().unwrap()];
                            }
                            fifo.push_back(guess);
                            speculative += n;
                            fetched += n;
                        }
                    }
                }
            }
            // Re-select a protected LFU trunk between rounds, using only past observations.
            if pin > 0 {
                let mut left = pin;
                pinned.clear();
                rank = hot.values().copied().collect();
                for entry in rank.iter().rev() {
                    let k = entry.2;
                    if self.sizes[&k] <= left {
                        pinned.insert(k);
                        left -= self.sizes[&k];
                    }
                }
                protected = pin - left;
                rank.retain(|e| !pinned.contains(&e.2));
            }
        }
        (hits, fetched)
    }
}
fn main() -> Result<(), String> {
    let args = std::env::args()
        .skip(1)
        .map(|s| s.parse::<u64>().map(Bytes::from))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "invalid argument")?;
    let &[budget, a, pin, ring] = args.as_slice() else {
        return Err("SLAB_BYTES A PIN_BYTES RING_BYTES".into());
    };
    if a == 0 || ring + pin > budget {
        return Err("invalid budget".into());
    }
    let t = Trace::read(io::stdin().lock())?;
    let mut d = 0;
    for (r, keys) in &t.rounds {
        let bytes = keys.iter().map(|k| t.sizes[k]).sum::<Bytes>();
        d += bytes;
        println!("round={r} union={} bytes={bytes}", keys.len());
    }
    let tokens = a * t.rounds.len() as Bytes;
    let report = |name: &str, hits: Bytes, prefetch: Bytes| {
        let s = d - hits + prefetch;
        println!(
            "{name} hit={hits} ({:.3}%) prefetch={prefetch} D/A={:.3} S/A={:.3} resident={} gen4={} gen5={}",
            100.*hits as f64/d as f64, d as f64/tokens as f64, s as f64/tokens as f64,
            d.div_ceil(tokens)<=200_000_000, s.div_ceil(tokens)<=40_000_000,
            s.div_ceil(tokens)<=120_000_000
        );
    };
    report("MIN", t.oracle(budget), 0);
    for h in 0..=4 {
        let (hit, p) = t.replay(budget, pin, if h == 0 { 0 } else { ring }, h);
        report(&format!("LFU H={h}"), hit, p)
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cycle(ids: &[usize]) -> Trace {
        let csv = ids
            .iter()
            .enumerate()
            .map(|(r, k)| format!("{r},0,{k},10\n"))
            .collect::<String>();
        Trace::read(csv.as_bytes()).unwrap()
    }
    #[test]
    fn bypass() {
        let t = cycle(&[1, 2, 3, 1, 2]);
        assert_eq!(t.oracle(20), 20);
        assert_eq!(t.oracle(15), 15);
        assert_eq!(t.oracle(0), 0);
        assert_eq!(t.replay(20, 0, 0, 0).0, 0);
        assert_eq!(cycle(&[1, 2, 3, 2]).replay(20, 10, 0, 0).0, 10);
    }
    #[test]
    fn union() {
        let t = Trace::read(&b"0,0,1,9\n0,0,1,9\n0,1,1,4"[..]).unwrap();
        assert_eq!(t.rounds[&0].len(), 2);
        assert!(Trace::read(&b"1,0,0,9\n0,0,0,9"[..]).is_err());
        assert!(Trace::read(&b"0,0,0,9\n1,0,0,8"[..]).is_err());
    }
    #[test]
    fn causal() {
        for h in 1..=4 {
            let csv = format!("0,0,1,10\n0,{h},2,10\n1,0,1,10\n1,{h},2,10");
            let t = Trace::read(csv.as_bytes()).unwrap();
            assert_eq!(t.replay(20, 0, 10, h), (10, 10));
            assert_eq!(t.replay(20, 10, 10, h), (10, 0));
        }
    }

    #[test]
    fn wrong_prefetch_costs_bytes() {
        let t = Trace::read(&b"0,0,1,10\n0,1,2,10\n1,0,1,10\n1,1,3,10"[..]).unwrap();
        assert_eq!(t.replay(20, 0, 10, 1), (0, 10));
    }
    #[test]
    fn exhaustive_min() {
        // Enumerate all legal cache states, including bypass, after every request.
        for mut code in 0..729 {
            let ids = std::array::from_fn::<_, 6, _>(|_| {
                let id = code % 3;
                code /= 3;
                id
            });
            let trace = cycle(&ids);
            let mut states = Map::from([(0u32, 0)]);
            for id in ids {
                let mut next = Map::new();
                for (mask, hits) in states {
                    let bit = 1 << id;
                    for keep in 0u32..8 {
                        if keep.count_ones() <= 2 && keep & !(mask | bit) == 0 {
                            let best = next.entry(keep).or_insert(0);
                            *best = (*best).max(hits + Bytes::from(mask & bit != 0));
                        }
                    }
                }
                states = next;
            }
            assert_eq!(trace.oracle(20), 10 * states.values().max().unwrap());
        }
    }
}
