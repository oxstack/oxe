use crate::{
    adapters::{klein, minicpm5},
    graph::*,
    plan::*,
    *,
};
use oxe_core::{plan::PlanKey, tape::TapeStep, Mode};
use std::{hint::black_box, time::Instant};
const KEY: PlanKey = PlanKey([42; 32]);

fn direct_steps(p: &PhysicalPlan) -> Vec<TapeStep> {
    p.bindings()
        .iter()
        .map(|b| TapeStep {
            run: b.run,
            operands: b.operands,
            scratch: b.scratch_span,
            kernel: b.kernel,
            wait: b.bounds_id,
            signal: b.bounds_id + 1,
            bounds_id: b.bounds_id,
            receipt_id: b.bounds_id,
        })
        .collect()
}
fn parity(g: SemanticGraph, p: PhysicalPlan) {
    let n = g.regions[0].tensor.rows as usize * 8;
    let mut expected: Vec<_> = (0..n).map(|i| ((i * 13 % 31) as f32 - 15.) / 16.).collect();
    expected[0] = -0.;
    let mut tmp = vec![0.; n];
    let mut arena = vec![0; p.peak() as usize];
    for (out, v) in arena.as_chunks_mut::<4>().0.iter_mut().zip(&expected) {
        out.copy_from_slice(&v.to_le_bytes())
    }
    let mut intermediate = arena.clone();
    let mut states = 0;
    for (r, s) in g.regions.iter().zip(direct_steps(&p)) {
        reference::step(r.op, &mut expected, &mut tmp).unwrap();
        (s.run)(&s, &mut intermediate).unwrap();
        for (chunk, v) in intermediate.as_chunks::<4>().0.iter().zip(&expected) {
            assert!(v.is_finite());
            assert_eq!(*chunk, v.to_le_bytes(), "{:?}", r.op);
            states += 1;
        }
    }
    let program = compile_to_tape(p).unwrap();
    assert!(program.replay(&mut arena[1..]).is_err());
    let receipt = program.replay(&mut arena).unwrap();
    assert_eq!(receipt.mode, Mode::Strict);
    assert_eq!(receipt.kernel_ids.len(), g.regions.len());
    assert_eq!(receipt.useful_rows, g.regions.len() as u64 * (n / 8) as u64);
    assert_eq!(receipt.scalar_fallbacks, 0);
    if g.regions.len() == 27 {
        assert_eq!(receipt.tile_count, 26 * 16 + 4);
        assert_eq!(receipt.copied_bytes, 864);
    } else {
        let copies = g
            .regions
            .iter()
            .filter(|r| matches!(r.op, MacroOp::GatedAttn { .. } | MacroOp::SparseAttn { .. }))
            .count();
        assert_eq!(receipt.copied_bytes, (copies * n * 4) as u64);
    }
    assert_eq!(arena, intermediate);
    println!(
        "regions={} rows={} peak={} bytes checked={} f32 max_ulp=0",
        g.regions.len(),
        n / 8,
        program.peak,
        states
    );
}
#[test]
fn zero_ulp() {
    for rows in [1, 16] {
        parity(
            minicpm5::graph(rows).unwrap(),
            minicpm5::plan(rows, KEY, 1024).unwrap(),
        )
    }
    let p = klein::plan(KEY, 704).unwrap();
    assert_eq!(p.peak(), 704);
    parity(klein::graph(), p);
}
#[test]
fn reject_invalid() {
    let mut g = klein::graph();
    g.regions[0].after.push(1);
    assert_eq!(g.validate(), Err(Error::Graph));
    g.regions[0].after.clear();
    g.regions[1].tensor.dtype = Dtype::I8;
    assert_eq!(g.validate(), Err(Error::Graph));
    g.regions[1].tensor = g.regions[0].tensor;
    g.regions[1].reduction = Reduction::Reassociated;
    assert_eq!(g.validate(), Err(Error::Contract));
    g.regions[1].reduction = Reduction::Ordered;
    g.regions[1].reads.version = 0;
    assert_eq!(g.validate(), Err(Error::Graph));
    assert!(matches!(minicpm5::plan(2, KEY, 1024), Err(Error::Coverage)));
    assert!(matches!(klein::plan(KEY, 703), Err(Error::Budget)));
    assert!(matches!(
        bind(&klein::graph(), KEY, &[], 1024),
        Err(Error::Coverage)
    ));
}
#[test]
fn cost_and_budget() {
    let mut g = klein::graph();
    g.regions.truncate(1);
    let b = klein::plan(KEY, 704).unwrap();
    let slow = Candidate {
        op: g.regions[0].op,
        tensor: g.regions[0].tensor,
        mode: Mode::Strict,
        reduction: Reduction::Ordered,
        backend: BackendKind::Cpu,
        layout: LayoutId(1),
        kernel: b.bindings()[0].kernel,
        run: b.bindings()[0].run,
        scratch: 0,
        cost: 100,
        tile_rows: std::num::NonZeroU32::MIN,
        copied_bytes: 0,
    };
    let fast = Candidate {
        cost: 10,
        scratch: 32,
        ..slow.clone()
    };
    let catalog = [fast, slow];
    assert_eq!(bind(&g, KEY, &catalog, 544).unwrap().peak(), 544);
    assert_eq!(bind(&g, KEY, &catalog, 543).unwrap().peak(), 512);
    g.regions[0].tensor.rows = 15;
    assert!(matches!(bind(&g, KEY, &catalog, 544), Err(Error::Coverage)));
}
#[test]
#[ignore = "release timing, run alone"]
fn overhead() {
    for rows in [1, 16] {
        let p = minicpm5::plan(rows, KEY, 1024).unwrap();
        let steps = direct_steps(&p);
        let mut arena = vec![0; p.peak() as usize];
        let program = compile_to_tape(p).unwrap();
        let iterations = 4096 / rows;
        let mut measure = |tape: bool| {
            let start = Instant::now();
            for _ in 0..iterations {
                arena[..rows as usize * 32].fill(0x3e);
                if tape {
                    black_box(program.replay(black_box(&mut arena)).unwrap());
                } else {
                    for s in black_box(&steps) {
                        (s.run)(s, &mut arena).unwrap();
                    }
                }
                black_box(&arena);
            }
            start.elapsed().as_nanos() as f64 / iterations as f64
        };
        let mut direct = vec![];
        let mut replay = vec![];
        for i in 0..22 {
            let a = measure(i % 2 == 0);
            let b = measure(i % 2 != 0);
            if i == 0 {
                continue;
            }
            let (d, t) = if i % 2 == 0 { (b, a) } else { (a, b) };
            direct.push(d);
            replay.push(t);
        }
        direct.sort_by(f64::total_cmp);
        replay.sort_by(f64::total_cmp);
        let ns_op = (replay[10] - direct[10]) / steps.len() as f64;
        println!("dispatch delta {ns_op:.3} ns/op");
        println!("rows={rows} iterations={iterations} samples=21 direct={:.2} ns tape+receipt={:.2} ns delta={:+.3}%",direct[10],replay[10],100.*(replay[10]/direct[10]-1.));
        assert!(ns_op < 1000. && replay[10] <= direct[10] * 1.005);
    }
}

#[test]
fn separate_state_slots_and_failed_callback() {
    let mut g = klein::graph();
    g.regions.truncate(1);
    let mut second = g.regions[0].clone();
    second.reads.id = 1;
    second.writes.id = 1;
    second.after.push(0);
    g.regions.push(second);
    let candidate = Candidate {
        op: MacroOp::RmsNormLinear,
        tensor: g.regions[0].tensor,
        mode: Mode::Strict,
        reduction: Reduction::Ordered,
        backend: BackendKind::Cpu,
        layout: LayoutId(1),
        kernel: oxe_core::receipt::KernelId(std::num::NonZeroU32::MIN),
        run: |_, _| Err(oxe_core::tape::Error::Kernel),
        scratch: 64,
        cost: 1,
        tile_rows: std::num::NonZeroU32::MIN,
        copied_bytes: 0,
    };
    let p = bind(&g, KEY, &[candidate], 1088).unwrap();
    assert_eq!(p.peak(), 1088);
    assert_eq!(p.bindings()[1].operands.offset, 512);
    assert_eq!(p.bindings()[0].scratch_span.offset, 1024);
    let t = compile_to_tape(p).unwrap();
    assert!(matches!(
        t.replay(&mut [0; 1088]),
        Err(Error::Tape(oxe_core::tape::Error::Kernel))
    ));
}

#[test]
fn invalid_extents_and_shape_mismatch() {
    let mut g = klein::graph();
    g.regions[1].tensor.width = 4;
    assert_eq!(g.validate(), Err(Error::Graph));
    for (rows, width) in [(0, 8), (16, 0), (u32::MAX, u32::MAX)] {
        assert_eq!(
            Tensor {
                rows,
                width,
                dtype: Dtype::F32
            }
            .bytes(),
            Err(Error::Graph)
        );
    }
}

#[test]
fn family_reservations() {
    use family::Family::*;
    assert_eq!(std::mem::size_of::<TapeStep>(), 64);
    for (family, peak) in [
        (MiniCpm5, 1024),
        (Flux2Klein, 704),
        (Qwen4Fitq2, 1024),
        (Nano95B, 1024),
    ] {
        assert!(matches!(
            family.compile(16, KEY, peak - 1),
            Err(Error::Budget)
        ));
        let program = family.compile(16, KEY, peak).unwrap();
        assert_eq!(program.peak, peak);
        parity(
            family.graph(16).unwrap(),
            family.plan(16, KEY, peak).unwrap(),
        );
    }
}
