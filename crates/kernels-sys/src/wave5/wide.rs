use gguf::oxe2::{Chunk, Kind};
use std::cell::RefCell;

type Kernel =
    unsafe extern "C" fn(*const u8, *const *const u8, *const *mut f32, usize, usize, *const u8);
macro_rules! kernels {
    ($($name:ident),*) => {
        unsafe extern "C" {
            #[cfg(target_os = "linux")]
            safe fn oxe_m2_linux() -> bool;
            fn oxe_w6_split_quant() -> bool;
            $(fn $name(w:*const u8,a:*const *const u8,y:*const *mut f32,n:usize,panels:usize,pairs:*const u8);)*
        }

    }
}
kernels!(
    oxe_w7_q4_m2_dot,
    oxe_w7_q4_m2_mm,
    oxe_w7_q4_m3_dot,
    oxe_w7_q4_m5_dot,
    oxe_w7_q4_m7_dot,
    oxe_w7_q4_m4_dot,
    oxe_w7_q4_m4_mm,
    oxe_w7_q4_m8_dot,
    oxe_w7_q6_m2_dot,
    oxe_w7_q6_m2_mm,
    oxe_w7_q6_m3_dot,
    oxe_w7_q6_m5_dot,
    oxe_w7_q6_m7_dot,
    oxe_w7_q6_m4_dot,
    oxe_w7_q6_m4_mm,
    oxe_w7_q6_m8_dot,
    oxe_w7_q6_m8_mm,
    oxe_w7_q4_m6_dot,
    oxe_w7_q4_m10_dot,
    oxe_w7_q4_m12_dot,
    oxe_w7_q4_m14_dot,
    oxe_w7_q4_m16_dot,
    oxe_w7_q6_m6_dot,
    oxe_w7_q6_m10_dot,
    oxe_w7_q6_m12_dot,
    oxe_w7_q6_m14_dot,
    oxe_w7_q6_m16_dot,
    oxe_w7_q4_m8_mix
);

// Each row in the table advances by two lanes. The mixed Q4 leaves
// take an optional plane of paired Q8 sums. A null plane selects SDOT.
const Q4: [Kernel; 8] = [
    oxe_w7_q4_m2_dot,
    oxe_w7_q4_m4_dot,
    oxe_w7_q4_m6_dot,
    oxe_w7_q4_m8_dot,
    oxe_w7_q4_m10_dot,
    oxe_w7_q4_m12_dot,
    oxe_w7_q4_m14_dot,
    oxe_w7_q4_m16_dot,
];
const Q6: [Kernel; 8] = [
    oxe_w7_q6_m2_dot,
    oxe_w7_q6_m4_dot,
    oxe_w7_q6_m6_dot,
    oxe_w7_q6_m8_dot,
    oxe_w7_q6_m10_dot,
    oxe_w7_q6_m12_dot,
    oxe_w7_q6_m14_dot,
    oxe_w7_q6_m16_dot,
];

// SMMLA reads two adjacent eight-byte rows. Q4 consumes low and
// high nibble operands consecutively for each pair.
fn pack(dst: &mut [u8], acts: &[&[u8]], q4: bool) {
    let width = acts.len().next_multiple_of(2);
    for (b, block) in dst.chunks_exact_mut(width * 256).enumerate() {
        let mut words = block.as_chunks_mut::<16>().0.iter_mut();
        for group in (0..256).step_by(if q4 { 64 } else { 8 }) {
            for j in 0..if q4 { 4 } else { 1 } {
                for pair in acts.chunks(2) {
                    for half in 0..if q4 { 2 } else { 1 } {
                        let k = b * 292 + 4 + group + 8 * j + half * 32;
                        let d = words.next().unwrap();
                        d[..8].copy_from_slice(&pair[0][k..k + 8]);
                        d[8..].copy_from_slice(&pair[pair.len() - 1][k..k + 8]);
                    }
                }
            }
        }
    }
}

// Pair the sixteen signed partial sums to eight 32-value groups. Keep
// unsigned low and signed high bytes separate for USMMLA and SMMLA.
fn sums(dst: &mut [u8], acts: &[&[u8]]) {
    use std::arch::aarch64::*;
    let width = acts.len().next_multiple_of(2);
    for (b, block) in dst.chunks_exact_mut(width * 16).enumerate() {
        for (d, pair) in block.as_chunks_mut::<32>().0.iter_mut().zip(acts.chunks(2)) {
            let load = |a: &[u8]| {
                let bytes = &a[b * 292 + 260..][..32];
                // SAFETY: two complete unaligned NEON inputs within this block.
                unsafe {
                    let p = bytes.as_ptr().cast::<i16>();
                    vreinterpretq_s8_s16(vpaddq_s16(vld1q_s16(p), vld1q_s16(p.add(8))))
                }
            };
            let a = load(pair[0]);
            let b = load(pair[pair.len() - 1]);
            // SAFETY: two disjoint vectors fill one 32-byte pair.
            unsafe {
                vst1q_s8(d.as_mut_ptr().cast(), vuzp1q_s8(a, b));
                vst1q_s8(d[16..].as_mut_ptr().cast(), vuzp2q_s8(a, b));
            }
        }
    }
}

thread_local! {static PAIRS:RefCell<Vec<u8>>=const{RefCell::new(Vec::new())};}

pub(super) fn run(c: &Chunk<'_>, acts: &[&[u8]], outs: &mut [&mut [f32]], mm: bool) -> bool {
    let n = c.blocks_per_row;
    let r = c.rows.len();
    let m = acts.len();
    let Some(data) = c.low.raw() else {
        return false;
    };
    if !(2..=16).contains(&m)
        || m != outs.len()
        || !(1..=8192).contains(&n)
        || r == 0
        || !r.is_multiple_of(4)
        || c.panel_bytes() != Some(c.kind.dense_bytes())
        || c.high.decoded_len() != 0
        || c.cold.decoded_len() != 0
        || r.checked_mul(n * c.kind.dense_bytes()) != Some(data.len())
        || acts.iter().any(|a| a.len() != n * 292)
        || outs.iter().any(|y| y.len() != r)
    {
        return false;
    }
    // SAFETY: no arguments. Same contraction test as the single-lane reader.
    if !unsafe { oxe_w6_split_quant() } {
        return false;
    }
    let q4 = matches!(c.kind, Kind::Q4);
    let mut ap = [std::ptr::null(); 16];
    let mut yp = [std::ptr::null_mut(); 16];
    for i in 0..m {
        ap[i] = acts[i].as_ptr();
        yp[i] = outs[i].as_mut_ptr();
    }
    #[cfg(forge_asm)]
    // SAFETY: panels and pointer tables are complete and checked above.
    if unsafe { crate::forge::panels(q4, n, data.as_ptr(), &ap[..m], &yp[..m], r) } {
        return true;
    }
    let width = if m <= 8 { m } else { m.next_multiple_of(2) };
    // Pad wider odd widths by duplicating the final lane. Both stores issue
    // identical bits to the same address in this single-threaded leaf.
    if width != m {
        ap[m] = ap[m - 1];
        yp[m] = yp[m - 1];
    }
    let call = |kernel: Kernel, packed: *const u8| {
        // SAFETY: all input and output extents checked above. The selected
        // kernel consumes exactly width pointers and r/4 whole panels.
        unsafe { kernel(data.as_ptr(), ap.as_ptr(), yp.as_ptr(), n, r / 4, packed) }
    };
    // The native odd leaves read exactly m pointers and need no paired scratch.
    let native: Option<Kernel> = match (q4, m) {
        (true, 3) => Some(oxe_w7_q4_m3_dot),
        (true, 5) => Some(oxe_w7_q4_m5_dot),
        (true, 7) => Some(oxe_w7_q4_m7_dot),
        (false, 3) => Some(oxe_w7_q6_m3_dot),
        (false, 5) => Some(oxe_w7_q6_m5_dot),
        (false, 7) => Some(oxe_w7_q6_m7_dot),
        _ => None,
    };
    if let Some(kernel) = native {
        call(kernel, std::ptr::null());
        return true;
    }
    let dot = if q4 { Q4 } else { Q6 }[width / 2 - 1];
    let mixed = q4 && width >= 6;
    // Bound worker scratch to 32 KiB, including for atypically large K.
    let need = n * width * if mixed { 16 } else { 256 };
    // Avalanche SDOT wins at four lanes even before charging for packing.
    #[cfg(target_os = "linux")]
    let mm = mm && !(width == 4 && oxe_m2_linux());
    if !mm || need > 32768 || (!q4 && !matches!(width, 2 | 4 | 8)) {
        call(dot, std::ptr::null());
        return true;
    }
    PAIRS.with_borrow_mut(|scratch| {
        if scratch.len() < need {
            scratch.reserve_exact(need - scratch.len());
            scratch.resize(need, 0);
        }
        let buf = &mut scratch[..need];
        let kernel: Kernel = if mixed {
            sums(buf, acts);
            if width == 8 {
                oxe_w7_q4_m8_mix
            } else {
                dot
            }
        } else {
            pack(buf, acts, q4);
            match (q4, width) {
                (true, 2) => oxe_w7_q4_m2_mm,
                (true, 4) => oxe_w7_q4_m4_mm,
                (false, 2) => oxe_w7_q6_m2_mm,
                (false, 4) => oxe_w7_q6_m4_mm,
                (false, 8) => oxe_w7_q6_m8_mm,
                _ => unreachable!(),
            }
        };
        call(kernel, buf.as_ptr());
    });
    true
}
