//! Bounded synchronous groups of independent projections. The model owns
//! the weight mappings until the command completes, including on error.
use super::QType;
use std::sync::OnceLock;

const SOURCE: &str = concat!(
    include_str!("../csrc/apple.metal"),
    include_str!("../csrc/apple_matrix.metal"),
    "\0"
);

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

/// Claim a single 2048 → 512 gate/up pair. Contending workers fall back
/// immediately. Only complete pairs reach the CPU SwiGLU stage.
///
/// # Safety
/// For Q4_K and Q6_K both weights must be complete packed 512x2048
/// matrices. Each activation points to a Q8_K row of length 2048 and
/// each output to a distinct writable row of 512 floats until return.
pub unsafe fn expert_pair(
    q: QType,
    w_gate: *const u8,
    w_up: *const u8,
    act_ptrs: &[*const u8],
    gate_outs: &[*mut f32],
    up_outs: &[*mut f32],
) -> bool {
    use crate::sme;
    static OWNER: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let np = act_ptrs.len();
    if !matches!(q, QType::Q4K | QType::Q6K)
        || !(2..=128).contains(&np)
        || np != gate_outs.len()
        || np != up_outs.len()
        || !(forced() || (np >= 8 && sme::forced()))
    {
        return false;
    }
    let Ok(_lease) = OWNER.try_lock() else {
        return false;
    };
    let (k, rows) = (2048, 512);
    unsafe {
        let m = np.next_multiple_of(4);
        let rb = q.act().bytes(k);
        let mut packed = vec![0u8; rb * m];
        // SAFETY: the worker holds the sidecar entry and all routed
        // Q8_K rows through this synchronous call. Tail duplicates
        // are discarded. Neither output is published on failure.
        for t in (0..m).step_by(4) {
            let src = std::array::from_fn(|j| act_ptrs[(t + j).min(np - 1)]);
            crate::interleave_rows4_raw(q.act(), &src, packed.as_mut_ptr().add(t * rb), k);
        }
        let mut gate = vec![0f32; m * rows];
        let mut up = vec![0f32; m * rows];
        let mut pair = [(w_gate, &mut gate), (w_up, &mut up)].map(|(ptr, y)| Projection {
            q,
            k,
            weights: std::slice::from_raw_parts(ptr, q.row_bytes(k) * rows),
            activations: &packed,
            output: y,
        });
        let run = if sme::forced() { sme::execute } else { execute };
        if run(m, true, &mut pair) {
            for t in 0..np {
                std::ptr::copy_nonoverlapping(gate.as_ptr().add(t * rows), gate_outs[t], rows);
                std::ptr::copy_nonoverlapping(up.as_ptr().add(t * rows), up_outs[t], rows);
            }
            return true;
        }
    }
    false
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

/// An identity input exercises every scale, bias, bit plane and row of
/// the shared graph shader without conflating errors with dot rounding.
#[test]
#[ignore = "requires Metal SIMD group matrices"]
fn matrix_unpack() {
    use crate::{
        dequantize_row, repack,
        tests::{random_rows, Rng},
    };
    let mut rng = Rng::new(471);
    let (k, n) = (512, 128);
    let mut x = vec![0f32; k * k];
    for i in 0..k {
        x[i * k + i] = 1.;
    }
    let mut y = vec![0f32; k * n];
    for (q, kind) in [(QType::Q4K, 4), (QType::Q6K, 6), (QType::Q8_0, 8)] {
        let raw = random_rows(q, n, k, &mut rng);
        let mut packed = vec![0; raw.len()];
        repack(q, &raw, &mut packed, n, k);
        let panel = Panel {
            weight: packed.as_ptr(),
            act: x.as_ptr().cast(),
            out: y.as_mut_ptr(),
            wbytes: packed.len(),
            abytes: x.len() * 4,
            shape: [7 + kind, k as u32, n as u32, k as u32],
        };
        // SAFETY: complete 64x64 tiles, synchronous call, checked fixed shapes.
        assert_eq!(unsafe { oxe_panels(SOURCE.as_ptr(), &panel, 1) }, 1);
        let mut row = vec![0.; k];
        for (i, w) in raw.chunks_exact(q.row_bytes(k)).enumerate() {
            dequantize_row(q, w, &mut row);
            for (j, &v) in row.iter().enumerate() {
                let actual = y[j * n + i];
                assert!(
                    (actual - v).abs() <= 0.0005 * v.abs() + 1e-6,
                    "{q:?} {i} {j} {actual} vs {v}"
                );
            }
        }
    }
}
