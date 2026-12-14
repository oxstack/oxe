//! Bounded synchronous groups of independent projections. The model owns
//! the weight mappings until the command completes, including on error.
use super::QType;
use std::sync::OnceLock;

pub fn forced() -> bool {
    static FORCE: OnceLock<bool> = OnceLock::new();
    *FORCE.get_or_init(|| std::env::var("OXE_METAL").as_deref() == Ok("on"))
}

#[repr(C)]
struct Panel {
    weight: *const u8,
    act: *const u8,
    out: *mut f32,
    wbytes: usize,
    abytes: usize,
    shape: [u32; 4],
}

extern "C" {
    fn oxe_panels(source: *const u8, panels: *const Panel, count: usize) -> i32;
}

pub struct Projection<'a> {
    pub q: QType,
    pub k: usize,
    pub weights: &'a [u8],
    pub activations: &'a [u8],
    pub output: &'a mut [f32],
}

/// Inputs use the engine's interleaved four-row groups or one GEMV row.
/// Returns false without publishing any results if the group is unsupported.
pub fn execute(rows: usize, lanes: bool, ops: &mut [Projection<'_>]) -> bool {
    if ops.is_empty()
        || ops.len() > 8
        || rows == 0
        || rows > 4096
        || (rows != 1 && !rows.is_multiple_of(4))
    {
        return false;
    }
    let mut panels = Vec::with_capacity(ops.len());
    let mut scratch = 0;
    for op in ops {
        let q = op.q;
        let k = op.k;
        if k == 0 || k > 65536 || !k.is_multiple_of(q.qk()) {
            return false;
        }
        let n = op.output.len() / rows;
        if n == 0
            || n > 262144
            || !n.is_multiple_of(q.nr())
            || n * rows != op.output.len()
            || op.weights.len() != n * q.row_bytes(k)
            || op.weights.len() > 512 << 20
            || op.weights.as_ptr().align_offset(4) != 0
            || op.activations.len() != rows * q.act().bytes(k)
        {
            return false;
        }
        scratch += op.activations.len() + n * rows * 4;
        if scratch > 64 << 20 {
            return false;
        }
        // Index in Executor's specialized pipeline table.
        let kind = match (q, rows, lanes) {
            (QType::Q4K, 1, _) => 0,
            (QType::Q4K, _, false) => 1,
            (QType::Q4K, _, true) => 2,
            (QType::Q6K, 1, _) => 3,
            (QType::Q6K, _, _) => 4,
            (QType::Q8_0, 1, _) => 5,
            (QType::Q8_0, _, _) => 6,
            _ => return false,
        };
        panels.push(Panel {
            weight: op.weights.as_ptr(),
            act: op.activations.as_ptr(),
            out: op.output.as_mut_ptr(),
            wbytes: op.weights.len(),
            abytes: op.activations.len(),
            shape: [kind, (k / q.qk()) as u32, n as u32, rows as u32],
        });
    }
    const SOURCE: &str = concat!(include_str!("../csrc/apple.metal"), "\0");
    // SAFETY: each descriptor has checked lengths and disjoint, live
    // outputs. The encoder waits before copying any result or returning.
    if unsafe { oxe_panels(SOURCE.as_ptr(), panels.as_ptr(), panels.len()) } != 1 {
        return false;
    }
    // Emit each type of successful handoff at most once in logit audits.
    static AUDIT: [std::sync::Once; 4] = [const { std::sync::Once::new() }; 4];
    let kind = match (lanes, rows, panels.len()) {
        (false, _, _) => 0,
        (true, 1, _) => 1,
        (true, _, 1) => 2,
        _ => 3,
    };
    AUDIT[kind].call_once(|| {
        if std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1") {
            eprintln!(
                "oxe Metal: first {} submission, {} panels, {rows} rows",
                ["dense", "decode", "verify", "expert"][kind],
                panels.len()
            );
        }
    });
    true
}

#[test]
fn reject_incomplete_panels() {
    let mut result = [12.; 8];
    let mut group = [Projection {
        q: QType::Q4K,
        k: 256,
        weights: &[0; 1151],
        activations: &[0; 292],
        output: &mut result,
    }];
    for rows in [0, 1, 3, usize::MAX] {
        assert!(!execute(rows, false, &mut group));
    }
    assert_eq!(result, [12.; 8]);
}
