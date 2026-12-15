//! Bounded synchronous groups of independent projections. The model owns
//! the weight mappings until the command completes, including on error.
use super::QType;
use std::sync::OnceLock;

const SOURCE: &str = concat!(
    include_str!("../csrc/apple.metal"),
    include_str!("../csrc/apple_matrix.metal"),
    include_str!("../csrc/apple_exact.metal"),
    "\0"
);

/// Permit bulk prompt projections without changing decode or verification.
pub fn prefill() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OXE_METAL_PREFILL").as_deref() == Ok("1")
            && matches!(
                std::env::var("OXE_METAL").as_deref(),
                Err(std::env::VarError::NotPresent) | Ok("auto")
            )
    })
}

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
    routes: *const ExpertTile,
    route_bytes: usize,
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
            routes: std::ptr::null(),
            route_bytes: 0,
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
        if prefill() || std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1") {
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
    for (q, kind) in [
        (QType::Q4K, 4),
        (QType::Q5K, 5),
        (QType::Q6K, 6),
        (QType::Q8_0, 8),
    ] {
        let raw = random_rows(q, n, k, &mut rng);
        let mut packed = vec![0; raw.len()];
        repack(q, &raw, &mut packed, n, k);
        let panel = Panel {
            routes: std::ptr::null(),
            route_bytes: 0,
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

#[repr(C)]
struct ExpertTile {
    offset: u32,
    token: [u32; 64],
}

/// Research FP16 matrix projection. Each list indexes input rows routed to
/// one packed expert. Results follow list order, without padding. Keep this
/// separate from the integer strict panels because operand rounding differs.
pub fn routed_matrix(
    q: QType,
    k: usize,
    n: usize,
    weights: &[u8],
    input: &[f32],
    routes: &[&[u32]],
    output: &mut [f32],
) -> bool {
    let kind = match q {
        QType::Q4K => 4,
        QType::Q5K => 5,
        QType::Q6K => 6,
        QType::Q8_0 => 8,
        _ => return false,
    };
    if !(1..=512).contains(&routes.len())
        || !(1..=16384).contains(&k)
        || !k.is_multiple_of(q.qk())
        || !(64..=16384).contains(&n)
        || !n.is_multiple_of(64)
        || input.is_empty()
        || !input.len().is_multiple_of(k)
        || input.len() > 16 << 20
        || weights.len() > 512 << 20
        || weights.as_ptr().align_offset(16) != 0
    {
        return false;
    }
    let stride = q.row_bytes(k) * n;
    if weights.len() != stride * routes.len() {
        return false;
    }
    let rows = input.len() / k;
    let mut tiles = Vec::new();
    let mut live = 0;
    for (e, ids) in routes.iter().enumerate() {
        for chunk in ids.chunks(64) {
            if (tiles.len() + 1) * 64 * n > 16 << 20 || chunk.iter().any(|&id| id as usize >= rows)
            {
                return false;
            }
            let mut token = [u32::MAX; 64];
            token[..chunk.len()].copy_from_slice(chunk);
            tiles.push(ExpertTile {
                offset: (e * stride) as u32,
                token,
            });
            live += chunk.len();
        }
    }
    if live == 0 || output.len() != live * n {
        return false;
    }
    let padded = tiles.len() * 64;
    let mut scratch = vec![0f32; padded * n];
    let panel = Panel {
        weight: weights.as_ptr(),
        act: input.as_ptr().cast(),
        out: scratch.as_mut_ptr(),
        wbytes: weights.len(),
        abytes: std::mem::size_of_val(input),
        shape: [7 + kind, k as u32, n as u32, padded as u32],
        routes: tiles.as_ptr(),
        route_bytes: std::mem::size_of_val(tiles.as_slice()),
    };
    // SAFETY: every tile has a complete weight matrix and 64 checked row
    // indices or masked sentinels. The synchronous encoder owns no storage.
    if unsafe { oxe_panels(SOURCE.as_ptr(), &panel, 1) } != 1 {
        return false;
    }
    let mut src = 0;
    let mut dst = 0;
    for ids in routes {
        let len = ids.len() * n;
        output[dst..dst + len].copy_from_slice(&scratch[src..src + len]);
        dst += len;
        src += ids.len().next_multiple_of(64) * n;
    }
    true
}

#[test]
#[ignore = "requires Metal SIMD group matrices"]
fn grouped_ragged_experts() {
    use crate::{
        dequantize_row, repack,
        tests::{random_rows, Rng},
    };
    let (k, n) = (256, 64);
    let mut rng = Rng::new(123);
    let mut input = vec![0.; k * k];
    for i in 0..k {
        input[i * k + i] = 1.;
    }
    let many: Vec<_> = (0..71).rev().collect();
    let routes: &[&[u32]] = &[&many, &[], &[255, 3, 255]];
    for q in [QType::Q4K, QType::Q5K, QType::Q6K, QType::Q8_0] {
        let raw = random_rows(q, n * 3, k, &mut rng);
        let mut packed = vec![0; raw.len()];
        repack(q, &raw, &mut packed, n * 3, k);
        let mut output = vec![0.; 74 * n];
        assert!(routed_matrix(q, k, n, &packed, &input, routes, &mut output));
        let mut row = vec![0.; k];
        for (i, w) in raw.chunks_exact(q.row_bytes(k)).enumerate() {
            dequantize_row(q, w, &mut row);
            let start: usize = routes[..i / n].iter().map(|ids| ids.len()).sum();
            for (j, &id) in routes[i / n].iter().enumerate() {
                let v = row[id as usize];
                assert!((output[(start + j) * n + i % n] - v).abs() <= 0.0005 * v.abs() + 1e-6);
            }
        }
    }
}

#[test]
fn reject_invalid_routes_without_writing() {
    let q = QType::Q4K;
    let (k, n) = (256, 64);
    let packed = vec![0; n * q.row_bytes(k)];
    let input = vec![0.; k];
    let mut y = vec![17.; n];
    for ids in [&[][..], &[1], &[u32::MAX], &[0, 0]] {
        assert!(!routed_matrix(q, k, n, &packed, &input, &[ids], &mut y));
    }
    assert!(!routed_matrix(
        q,
        k,
        n,
        &packed[..packed.len() - 1],
        &input,
        &[&[0]],
        &mut y
    ));
    assert!(!routed_matrix(
        q,
        usize::MAX,
        n,
        &packed,
        &input,
        &[&[0]],
        &mut y
    ));
    assert_eq!(y, vec![17.; n]);
}
