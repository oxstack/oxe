//! Bounded startup profile and optional offline measurement.
//! Build with T2B_CAPTURE=1 and use a single cold
//! model per process. No runtime switch, file creation or normal-build buffer.
//! Dump after I/O shutdown so writing the trace cannot stall measured calls.
use super::{Entry, LayerGeom, LayerPool, LAYERS};
use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

pub(super) const ENABLED: bool = option_env!("T2B_CAPTURE").is_some();
pub(super) const RESERVE: u64 = if ENABLED { 16 << 20 } else { 0 };
const LIMIT: usize = 300_000;

// Access fields: base offset, stamp, oldest pin, expert, flags, observed state.
// Wait fields: layer, worker, phase, duration ns, first observed ready time
// (relative to start, not the kernel completion timestamp).
struct Event {
    ns: u64,
    tag: &'static str,
    fields: [u64; 3],
}

struct Capture {
    start: Instant,
    events: Vec<Event>,
    overflow: bool,
}

static TRACE: Mutex<Option<Capture>> = Mutex::new(None);

pub(super) fn start(geom: &[LayerGeom], pools: &[LayerPool]) {
    if !ENABLED {
        return;
    }
    let mut trace = TRACE.lock().unwrap();
    if trace.is_some() {
        // Never splice concurrent engines into one apparent calibration.
        trace.as_mut().unwrap().overflow = true;
        return;
    }
    let mut events = Vec::new();
    if events.try_reserve_exact(LIMIT).is_err() {
        return;
    }
    for (g, p) in geom.iter().zip(pools) {
        events.push(Event {
            ns: 0,
            tag: "geom",
            fields: [g.base_off, g.slot as u64, (p.n * 256 + p.hot_n) as u64],
        });
    }
    *trace = Some(Capture {
        start: Instant::now(),
        events,
        overflow: false,
    });
}

fn record(tag: &'static str, fields: [u64; 3], at: Instant) {
    if let Some(t) = TRACE.lock().unwrap().as_mut() {
        if t.events.len() >= LIMIT {
            t.overflow = true;
            return;
        }
        t.events.push(Event {
            ns: at.duration_since(t.start).as_nanos() as u64,
            tag,
            fields,
        });
    }
}

pub(super) fn access(g: &LayerGeom, e: usize, stamp: u64, keep: u64, flags: u8, state: u8) {
    // Layer offsets are 4 KiB aligned. Keep the low eight bits for the expert.
    let meta = (stamp.saturating_sub(keep) << 16) | u64::from(flags) << 8 | u64::from(state);
    record(
        "access",
        [g.base_off | e as u64, stamp, meta],
        Instant::now(),
    );
}

pub(super) fn call(layer: usize, lanes: usize, phase: i32) {
    record(
        "call",
        [layer as u64, lanes as u64, phase as u64],
        Instant::now(),
    );
}

pub(super) fn waited(c: &crate::stream::FgExpertCall, e: Entry, since: Instant) {
    let end = Instant::now();
    // Do not serialize addresses. Only report successful waits.
    if !e.is_empty() {
        record(
            "wait",
            [
                c.il as u64,
                (c.ith as u64) << 8 | c.kind as u64,
                end.duration_since(since).as_nanos() as u64,
            ],
            end,
        );
    }
}

pub(super) fn finish() {
    if !ENABLED {
        return;
    }
    let Some(t) = TRACE.lock().unwrap().take() else {
        return;
    };
    let mut out = std::io::BufWriter::new(std::io::stderr().lock());
    for event in &t.events {
        let [a, b, c] = event.fields;
        if writeln!(out, "t2b {} {} {a} {b} {c}", event.ns, event.tag).is_err() {
            return;
        }
    }
    let _ = writeln!(
        out,
        "t2b 0 end {} {} {LAYERS}",
        t.events.len(),
        u8::from(t.overflow)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_capture() {
        assert!(LIMIT * std::mem::size_of::<Event>() + 8192 < 16 << 20);
    }
}

// Profiles are frozen by expert_oracle.py at build time. No runtime file
// parsing, live migration or lookup-path optimizer. Only the benchmarking
// build may cap an otherwise larger machine at 86 to reproduce a 16 GiB run.
pub(super) const BASE: usize = 86;
pub(super) const WIDTH: Option<usize> = match option_env!("T2B_BENCH") {
    Some(s) => match s.as_bytes() {
        b"4" => Some(4),
        b"6" => Some(6),
        b"10" => Some(10),
        _ => panic!("T2B_BENCH must be 4, 6 or 10"),
    },
    None => None,
};

pub(super) fn main_slots(n: usize) -> usize {
    if (48..super::EXPERTS).contains(&n) {
        n - (n / 8).clamp(16, 24)
    } else {
        n
    }
}

pub(super) struct Plan {
    pub slots: [usize; LAYERS],
    pub predict: [bool; LAYERS],
    pub bytes: usize,
}

impl Plan {
    pub fn uniform(n: usize, bytes: usize) -> Self {
        Self {
            slots: [n; LAYERS],
            predict: [true; LAYERS],
            bytes,
        }
    }

    // Keep a common floor for verification and native hot slabs. Equalize
    // resident bytes above it, charging extra slot metadata to the same budget.
    fn weighted(geom: &[LayerGeom], hot: &[usize], n: usize, budget: usize) -> Self {
        let uniform = Self::uniform(n, budget);
        if n == super::EXPERTS
            || !geom.iter().any(|g| {
                [g.gate_w, g.down_w]
                    .iter()
                    .any(|w| matches!(w, super::W::Q2K | super::W::Q2_0))
            })
        {
            return uniform;
        }
        let mut result = Self::uniform(0, 0);
        let floor = (n - n / 8).max(32);
        let mut count = 0usize;
        for (l, g) in geom.iter().enumerate() {
            let slots = (floor..=n).find(|&v| main_slots(v) >= hot[l]).unwrap_or(n);
            result.slots[l] = slots;
            count += slots;
            result.bytes += slots * g.slot;
        }
        loop {
            let overhead = (count + 1).saturating_sub(n * LAYERS) * 4096;
            let next = geom
                .iter()
                .enumerate()
                .filter(|(l, g)| {
                    // A window opens at 48 slots, shrinking Main from 47 to 32.
                    result.slots[*l] < super::EXPERTS
                        && main_slots(result.slots[*l] + 1) >= hot[*l]
                        && result.bytes + g.slot + overhead <= budget
                })
                .min_by_key(|(l, g)| (result.slots[*l] + 1) * g.slot);
            let Some((l, g)) = next else { break };
            count += 1;
            result.slots[l] += 1;
            result.bytes += g.slot;
        }
        if count > n * LAYERS {
            result
        } else {
            uniform
        }
    }

    fn checked(
        rows: &str,
        geom: &[LayerGeom],
        hot: &[usize],
        width: usize,
        budget: usize,
    ) -> Option<Self> {
        if geom.len() != LAYERS || hot.len() != LAYERS || !matches!(width, 4 | 6 | 10) {
            return None;
        }
        let mut plan = Self::uniform(BASE, 0);
        let mut it = rows.split(';');
        let mut count = 0usize;
        for (l, g) in geom.iter().enumerate() {
            let mut row = it.next()?.split(',');
            let mut number = || row.next()?.parse::<usize>().ok();
            let (slot, native, n, predict) = (number()?, number()?, number()?, number()?);
            if row.next().is_some()
                || slot == 0
                || slot % 4096 != 0
                || slot != g.slot
                || native != hot[l]
                || predict > 1
                || !(32..=super::EXPERTS).contains(&n)
                || n < width * super::TOP_K + 4
                || main_slots(n) < native
            {
                return None;
            }
            count += n;
            plan.bytes = plan.bytes.checked_add(n.checked_mul(slot)?)?;
            plan.slots[l] = n;
            plan.predict[l] = predict == 1;
        }
        // Charge a page per extra metadata slot across all four per-slot
        // vectors. Native rpcmem and W4A8 allocations stay exactly as planned.
        let extra = count.saturating_sub(BASE * LAYERS) * 4096;
        (it.next().is_none() && plan.bytes.checked_add(extra)? <= budget).then_some(plan)
    }
}

pub(super) fn plan(
    model: &std::path::Path,
    geom: &[LayerGeom],
    hot: &[usize],
    n: usize,
    bytes: usize,
) -> Plan {
    let uniform = Plan::uniform(n, bytes);
    let Some(profile) = option_env!("T2B_PROFILE") else {
        return Plan::weighted(geom, hot, n, bytes);
    };
    if n != BASE || profile.len() > 4096 {
        return uniform;
    }
    let parse = || {
        let mut parts = profile.split('|');
        let width = parts.next()?.parse::<usize>().ok()?;
        #[cfg(target_os = "macos")]
        let device = std::env::consts::OS;
        #[cfg(target_os = "linux")]
        let device = std::fs::read_to_string("/proc/device-tree/model").ok()?;
        if width != WIDTH.unwrap_or(10)
            || model.file_name()?.to_str()? != parts.next()?
            || device.trim_end_matches('\0') != parts.next()?
        {
            return None;
        }
        let rows = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        Plan::checked(rows, geom, hot, width, bytes)
    };
    if let Some(plan) = parse() {
        eprintln!(
            "t2b-profile applied slots={:?} bytes={}",
            plan.slots, plan.bytes
        );
        plan
    } else {
        eprintln!("t2b-profile incompatible, using uniform residency");
        uniform
    }
}

pub(super) fn benchmark_limit(n: usize) -> usize {
    if WIDTH.is_some() {
        n.min(BASE)
    } else {
        n
    }
}

#[cfg(test)]
mod replay_tests {
    use super::super::{ExpertLayout, IoQueue, ReqClass, EXPERTS, FAILED, PENDING, READY, W};
    use super::*;
    use std::sync::atomic::Ordering::{Acquire, Release};

    fn geom(slot: usize) -> LayerGeom {
        LayerGeom {
            gate_w: W::Iq3S,
            down_w: W::Iq3S,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 16,
            down_bytes: 16,
            record: 48,
            slot,
            base_off: 0,
        }
    }

    #[test]
    fn compact_layers_get_more_slots_within_budget() {
        let mut sizes: Vec<_> = (0..LAYERS)
            .map(|i| geom(if i % 2 == 0 { 900 * 1024 } else { 1500 * 1024 }))
            .collect();
        sizes[0].gate_w = W::Q2K;
        let budget = BASE * sizes.iter().map(|g| g.slot).sum::<usize>();
        let mut hot = [0; LAYERS];
        hot[1] = main_slots(BASE);
        let p = Plan::weighted(&sizes, &hot, BASE, budget);
        let edge = Plan::weighted(
            &sizes,
            &[40; LAYERS],
            47,
            47 * sizes.iter().map(|g| g.slot).sum::<usize>(),
        );
        assert!(edge.slots.iter().all(|&n| main_slots(n) >= 40));
        assert!(p.slots[0] > p.slots[3]);
        assert!(main_slots(p.slots[1]) >= hot[1]);
        let count = p.slots.iter().sum::<usize>();
        assert!(count > BASE * LAYERS);
        assert!(p.bytes + (count - BASE * LAYERS) * 4096 <= budget);
        assert_eq!(
            p.bytes,
            sizes
                .iter()
                .zip(p.slots)
                .map(|(g, n)| n * g.slot)
                .sum::<usize>()
        );
    }

    #[test]
    fn uneven_budget_and_width() {
        let sizes: Vec<_> = (0..LAYERS)
            .map(|i| geom(4096 * (400 + i % 2 * 20)))
            .collect();
        let budget = BASE * sizes.iter().map(|g| g.slot).sum::<usize>();
        let hot = [4; LAYERS];
        let rows = |a, b| {
            sizes
                .iter()
                .enumerate()
                .map(|(i, g)| format!("{},4,{},1", g.slot, if i % 2 == 0 { a } else { b }))
                .collect::<Vec<_>>()
                .join(";")
        };
        let parse = |a, b, w| Plan::checked(&rows(a, b), &sizes, &hot, w, budget);
        let plan = parse(88, 84, 10).unwrap();
        assert_eq!(plan.slots[0..2], [88, 84]);
        assert!(plan.bytes < budget);
        assert!(parse(84, 88, 10).is_none());
        assert!(parse(89, 83, 10).is_none());
        assert!(parse(120, 52, 6).is_some());
        assert!(parse(120, 51, 6).is_none());
        assert!(parse(136, 36, 4).is_some());
        assert!(parse(136, 35, 4).is_none());
        assert!(parse(257, 36, 4).is_none());
        assert!(Plan::checked(&rows(88, 84), &sizes, &[70; LAYERS], 10, budget).is_none());
        assert!(Plan::checked(
            &rows(88, 84).replace(",4,", ",70,"),
            &sizes,
            &[70; LAYERS],
            10,
            budget
        )
        .is_none());
        assert!(Plan::checked("bad", &sizes, &hot, 10, budget).is_none());
        assert!(Plan::checked(&rows(86, 86), &sizes, &hot, 10, budget - 1).is_none());
        assert_eq!(main_slots(256), 256);
        assert_eq!(main_slots(86), 70);
    }

    // Same deterministically shuffled lane unions as expert_oracle.py.
    // Exercise the real W replacement code, including aging, with synchronous
    // synthetic sidecar completion. Compare every routed byte in original order.
    fn fixture(width: usize, odd: usize, n: usize, seed: u32) -> (usize, u64) {
        let slot = 64;
        let g = geom(slot);
        let io = IoQueue::new();
        let mut bytes = vec![0u8; slot * n];
        let mut pool = LayerPool::new(slot, n, bytes.as_mut_ptr());
        let mut rng = seed;
        let mut reads = 0;
        let mut hash = 0u64;
        let mut reqs = Vec::new();
        for step in 1..=32 {
            let mut ids: Vec<usize> = (0..if odd == 1 { 96 } else { 8 * width }).collect();
            for i in (1..ids.len()).rev() {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                ids.swap(i, (rng >> 8) as usize % (i + 1));
            }
            ids.truncate(width * 8);
            for &e in &ids {
                let ent = pool.lookup_into(
                    e,
                    step,
                    step,
                    ReqClass::Demand,
                    false,
                    true,
                    -1,
                    &g,
                    &io,
                    Some(&mut reqs),
                );
                if let Some(r) = reqs.pop() {
                    reads += 1;
                    let s = pool.map[e] as usize;
                    assert_eq!(r.off, (slot * e) as u64);
                    assert_eq!(pool.state[s].load(Acquire), PENDING);
                    let data = &mut bytes[s * slot..(s + 1) * slot];
                    assert_eq!(data.as_mut_ptr(), r.buf);
                    data.fill(e as u8);
                    pool.state[s].store(READY, Release);
                }
                assert!(ent.ready());
            }
            for e in ids {
                let s = pool.map[e] as usize;
                assert_eq!(pool.owner[s], e as i32);
                for &v in &bytes[s * slot..(s + 1) * slot] {
                    assert_eq!(v as usize, e);
                    hash = hash.wrapping_mul(31).wrapping_add(u64::from(v));
                }
            }
        }
        (reads, hash)
    }

    #[test]
    fn deterministic_replay() {
        for width in [10, 6, 4] {
            for odd in [0, 1] {
                let (count, hash) = fixture(width, odd, 86, 7);
                let expected = match width {
                    10 => [80, 637],
                    6 => [48, 375],
                    _ => [32, 260],
                };
                assert_eq!(count, expected[odd]);
                assert_eq!(hash, fixture(width, odd, EXPERTS, 7).1);
                assert_eq!(hash, fixture(width, odd, 8 * width + 4, 7).1);
                assert_eq!(hash, fixture(width, odd, 96, 7).1);
            }
        }
    }

    // Send the actual capture wire format to the offline reader. Intentionally
    // opt-in: uses the process-wide recorder, so run this test alone.
    #[test]
    #[ignore = "T2B_CAPTURE=1, run alone with --nocapture"]
    fn capture_wire() {
        assert!(std::hint::black_box(ENABLED));
        let mut bytes = vec![0u8; 4096 * BASE * LAYERS];
        let mut pools: Vec<_> = bytes
            .chunks_mut(4096 * BASE)
            .map(|b| LayerPool::new(4096, BASE, b.as_mut_ptr()))
            .collect();
        let geometry: Vec<_> = (0..LAYERS)
            .map(|l| LayerGeom {
                base_off: (l * 4096 * EXPERTS) as u64,
                ..geom(4096)
            })
            .collect();
        start(&geometry, &pools);
        let io = IoQueue::new();
        let mut reqs = Vec::new();
        for pass in 0..2 {
            for (l, p) in pools.iter_mut().enumerate() {
                call(l, 1, 0);
                for e in 0..8 {
                    let id = e + pass * 8;
                    p.lookup_into(
                        id,
                        pass as u64 + 1,
                        pass as u64 + 1,
                        ReqClass::Demand,
                        false,
                        true,
                        -1,
                        &geometry[l],
                        &io,
                        Some(&mut reqs),
                    );
                    p.state[p.map[id] as usize].store(READY, Release);
                }
                if pass == 1 {
                    std::thread::sleep(std::time::Duration::from_micros(10));
                    record("wait", [l as u64, 1, 8192], Instant::now());
                }
            }
        }
        finish();
    }

    #[test]
    fn failure_retry_and_pinned_saturation() {
        let g = geom(64);
        let io = IoQueue::new();
        let mut bytes = vec![0; 64 * 84];
        let mut p = LayerPool::new(64, 84, bytes.as_mut_ptr());
        let mut reqs = Vec::new();
        for e in 0..84 {
            p.lookup_into(
                e,
                1,
                1,
                ReqClass::Demand,
                false,
                true,
                -1,
                &g,
                &io,
                Some(&mut reqs),
            );
        }
        assert_eq!(reqs.len(), 84);
        assert!(!p.try_speculative_prefetch(100, -1, &g, &mut reqs));
        // A cancelled batch still owns PENDING slots until completion.
        assert_eq!(p.owner, (0..84).collect::<Vec<i32>>());
        let s = p.map[11] as usize;
        p.state[s].store(FAILED, Release);
        let ent = p.lookup_into(
            11,
            2,
            2,
            ReqClass::Demand,
            false,
            true,
            -1,
            &g,
            &io,
            Some(&mut reqs),
        );
        assert_eq!(reqs.len(), 85);
        assert_eq!(p.map[11], s as i32);
        assert_eq!(reqs[84].buf, reqs[11].buf);
        assert!(!ent.ready());
        p.state[s].store(READY, Release);
        assert!(ent.ready());
    }
}
