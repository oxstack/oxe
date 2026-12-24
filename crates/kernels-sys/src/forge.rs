//! Counters count output vectors. Enable once before the first projection.
use crate::QType;
use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    OnceLock,
};
pub type Gemv = unsafe extern "C" fn(*mut f32, *const u8, *const u8, i32);
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Q4_K, Q6_K, Q8_0, dense Q4, dense Q6, unsupported format/lanes,
/// and out-of-shape attempts. Retries through another entry point count again.
pub fn counters() -> [u64; 7] {
    std::array::from_fn(|i| COUNTS[i].load(Relaxed))
}
fn eligible(k: usize, n: usize, rows: usize) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| match std::env::var("OXE_FORGE_KERNELS").as_deref() {
        Ok("on") => {
            if !cfg!(forge_asm) {
                panic!("Forge requires an ARM64 assembly build")
            }
            true
        }
        Ok("off") | Err(std::env::VarError::NotPresent) => false,
        _ => panic!("OXE_FORGE_KERNELS expects on or off"),
    }) {
        return false;
    }
    let admitted = matches!(
        (k, n),
        (2048, 512 | 1024 | 2048 | 4096 | 8192) | (2560, 10240)
    );
    if !admitted {
        COUNTS[6].fetch_add(rows as u64, Relaxed);
    }
    admitted
}
#[cfg(forge_asm)]
unsafe extern "C" {
    fn forge_q4_pair_2048(
        y: *mut f32,
        w: *const u8,
        a: *const u8,
        n: i32,
        y2: *mut f32,
        a2: *const u8,
    );
    fn forge_q4_pair_2560(
        y: *mut f32,
        w: *const u8,
        a: *const u8,
        n: i32,
        y2: *mut f32,
        a2: *const u8,
    );
    fn forge_q6_pair_2048(
        y: *mut f32,
        w: *const u8,
        a: *const u8,
        n: i32,
        y2: *mut f32,
        a2: *const u8,
    );
    fn forge_q6_pair_2560(
        y: *mut f32,
        w: *const u8,
        a: *const u8,
        n: i32,
        y2: *mut f32,
        a2: *const u8,
    );
    fn forge_q8_pair_2048(
        y: *mut f32,
        w: *const u8,
        a: *const u8,
        n: i32,
        y2: *mut f32,
        a2: *const u8,
    );
    fn forge_q8_pair_2560(
        y: *mut f32,
        w: *const u8,
        a: *const u8,
        n: i32,
        y2: *mut f32,
        a2: *const u8,
    );
    fn forge_q4_2048(y: *mut f32, w: *const u8, a: *const u8, n: i32);
    fn forge_q4_2560(y: *mut f32, w: *const u8, a: *const u8, n: i32);
    fn forge_q6_2048(y: *mut f32, w: *const u8, a: *const u8, n: i32);
    fn forge_q6_2560(y: *mut f32, w: *const u8, a: *const u8, n: i32);
    fn forge_q8_2048(y: *mut f32, w: *const u8, a: *const u8, n: i32);
    fn forge_q8_2560(y: *mut f32, w: *const u8, a: *const u8, n: i32);
    fn forge_dense4_2048(w: *const u8, a: *const u8, y: *mut f32, b: usize, p: usize);
    fn forge_dense4_2560(w: *const u8, a: *const u8, y: *mut f32, b: usize, p: usize);
    fn forge_dense6_2048(w: *const u8, a: *const u8, y: *mut f32, b: usize, p: usize);
    fn forge_dense6_2560(w: *const u8, a: *const u8, y: *mut f32, b: usize, p: usize);
}
// SAFETY: caller provides the same packed spans required by gemv_lanes_raw.
#[cfg_attr(not(forge_asm), allow(unused_variables))]
pub(crate) unsafe fn run(
    ty: QType,
    k: usize,
    y: &[*mut f32],
    w: *const u8,
    a: &[*const u8],
    n: usize,
) -> bool {
    if !eligible(k, n, y.len()) {
        return false;
    }
    #[cfg(forge_asm)]
    if (1..=8).contains(&y.len()) && y.len() == a.len() {
        let (id, f): (usize, Gemv) = match (ty, k) {
            (QType::Q4K, 2048) => (0, forge_q4_2048),
            (QType::Q4K, _) => (0, forge_q4_2560),
            (QType::Q6K, 2048) => (1, forge_q6_2048),
            (QType::Q6K, _) => (1, forge_q6_2560),
            (QType::Q8_0, 2048) => (2, forge_q8_2048),
            (QType::Q8_0, _) => (2, forge_q8_2560),
            _ => {
                COUNTS[5].fetch_add(y.len() as u64, Relaxed);
                return false;
            }
        };
        let pair = match (id, k) {
            (0, 2048) => forge_q4_pair_2048,
            (0, _) => forge_q4_pair_2560,
            (1, 2048) => forge_q6_pair_2048,
            (1, _) => forge_q6_pair_2560,
            (_, 2048) => forge_q8_pair_2048,
            (_, _) => forge_q8_pair_2560,
        };
        for (out, act) in y.as_chunks::<2>().0.iter().zip(a.as_chunks::<2>().0) {
            unsafe { pair(out[0], w, act[0], n as i32, out[1], act[1]) }
        }
        if y.len() % 2 == 1 {
            let i = y.len() - 1;
            unsafe { f(y[i], w, a[i], n as i32) }
        }
        COUNTS[id].fetch_add(y.len() as u64, Relaxed);
        return true;
    }
    COUNTS[5].fetch_add(y.len() as u64, Relaxed);
    false
}
#[cfg(forge_asm)]
pub(crate) unsafe fn dense(
    bytes: usize,
    b: usize,
    w: *const u8,
    a: *const u8,
    y: &mut [f32],
) -> bool {
    if !eligible(b * 256, y.len(), 1) {
        return false;
    }
    if bytes == 210 {
        // SAFETY: complete compact Q6 panels, one validated row.
        return unsafe { panels(false, b, w, &[a], &[y.as_mut_ptr()], y.len()) };
    }
    let f = match (bytes, b) {
        (148, 8) => forge_dense4_2048,
        (148, 10) => forge_dense4_2560,
        (274, 8) => forge_dense6_2048,
        (274, 10) => forge_dense6_2560,
        _ => {
            COUNTS[5].fetch_add(1, Relaxed);
            return false;
        }
    };
    // SAFETY: stream checked the exact mapped and activation lengths.
    unsafe { f(w, a, y.as_mut_ptr(), b, y.len() / 4) }
    COUNTS[if bytes == 148 { 3 } else { 4 }].fetch_add(1, Relaxed);
    true
}

/// Raw Q8_0x4 leaf for a native burst team. The caller must validate
/// complete activation, weight and output spans before entering the leaf.
pub fn burst_q8(k: usize) -> Option<Gemv> {
    #[cfg(forge_asm)]
    match k {
        2048 => Some(forge_q8_2048),
        2560 => Some(forge_q8_2560),
        _ => None,
    }
    #[cfg(not(forge_asm))]
    {
        let _ = k;
        None
    }
}

#[cfg(forge_asm)]
pub(crate) unsafe fn panels(
    q4: bool,
    b: usize,
    w: *const u8,
    a: &[*const u8],
    y: &[*mut f32],
    n: usize,
) -> bool {
    if !eligible(b * 256, n, a.len()) {
        return false;
    }
    if !(1..=8).contains(&a.len()) || a.len() != y.len() {
        COUNTS[5].fetch_add(a.len() as u64, Relaxed);
        return false;
    }
    type Tile =
        unsafe extern "C" fn(*const u8, *const *const u8, *const *mut f32, usize, usize, *const u8);
    macro_rules! tiles{
      ($($name:ident),+)=>{{
        unsafe extern "C" {$(fn $name(w:*const u8,a:*const *const u8,y:*const *mut f32,b:usize,n:usize,p:*const u8);)+}
        [$($name as Tile),+]
      }}
    }
    let kernels = match (q4, b) {
        (true, 8) => tiles!(
            forge_v2_q4_2048_m1,
            forge_v2_q4_2048_m2,
            forge_v2_q4_2048_m3,
            forge_v2_q4_2048_m4
        ),
        (false, 8) => tiles!(
            forge_v2_q6_2048_m1,
            forge_v2_q6_2048_m2,
            forge_v2_q6_2048_m3,
            forge_v2_q6_2048_m4
        ),
        (true, 10) => tiles!(
            forge_v2_q4_2560_m1,
            forge_v2_q4_2560_m2,
            forge_v2_q4_2560_m3,
            forge_v2_q4_2560_m4
        ),
        (false, 10) => tiles!(
            forge_v2_q6_2560_m1,
            forge_v2_q6_2560_m2,
            forge_v2_q6_2560_m3,
            forge_v2_q6_2560_m4
        ),
        _ => unreachable!(),
    };
    for (act, out) in a.chunks(4).zip(y.chunks(4)) {
        // SAFETY: wave5 validates all v2 panel, activation, and output lengths.
        unsafe { kernels[act.len() - 1](w, act.as_ptr(), out.as_ptr(), b, n / 4, std::ptr::null()) }
    }
    COUNTS[if q4 { 3 } else { 4 }].fetch_add(a.len() as u64, Relaxed);
    true
}
