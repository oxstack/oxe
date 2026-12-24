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
fn enabled(value: Option<&str>, built: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("on") if built => true,
        Some("off") | None => false,
        Some("on") => {
            eprintln!("Forge disabled: requires ARM64 assembly");
            false
        }
        _ => {
            eprintln!("Forge disabled: OXE_FORGE_KERNELS expects on or off");
            false
        }
    }
}
#[test]
fn forge_setting() {
    for v in [" on ", " ON "] {
        assert!(enabled(Some(v), true));
    }
    assert!(!enabled(Some("bad"), true));
    assert!(!enabled(Some("on"), false));
}
fn eligible(k: usize, n: usize, n_align: usize, rows: usize) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| {
        enabled(
            std::env::var("OXE_FORGE_KERNELS").ok().as_deref(),
            cfg!(forge_asm),
        )
    }) {
        return false;
    }
    let admitted = matches!(k, 512 | 2048 | 2560 | 3072 | 4096 | 6144 | 8192 | 10752)
        && n > 0
        && n <= i32::MAX as usize
        && n.is_multiple_of(n_align);
    if !admitted {
        miss(6, rows);
    }
    admitted
}
fn miss(i: usize, rows: usize) {
    COUNTS[i].fetch_add(rows as u64, Relaxed);
    static FORBID: OnceLock<bool> = OnceLock::new();
    assert!(
        !*FORBID.get_or_init(|| std::env::var("OXE_FORBID_FALLBACK").as_deref() == Ok("1")),
        "unsupported Forge projection"
    );
}
#[cfg(forge_asm)]
type Tile =
    unsafe extern "C" fn(*const u8, *const *const u8, *const *mut f32, usize, usize, *const u8);
#[cfg(forge_asm)]
struct Leaves {
    single: [Gemv; 3],
    pair: [unsafe extern "C" fn(*mut f32, *const u8, *const u8, i32, *mut f32, *const u8); 3],
    dense: [unsafe extern "C" fn(*const u8, *const u8, *mut f32, usize, usize); 2],
    panels: [[Tile; 4]; 2],
}
#[cfg(forge_asm)]
fn leaves(k: usize) -> Option<Leaves> {
    macro_rules! family {
        ($k:literal) => {{
            unsafe extern "C" {
                #[link_name=concat!("forge_q4_",stringify!($k))]
                fn q4(y: *mut f32, w: *const u8, a: *const u8, n: i32);
                #[link_name=concat!("forge_q4_pair_",stringify!($k))]
                fn q4_pair(
                    y: *mut f32,
                    w: *const u8,
                    a: *const u8,
                    n: i32,
                    z: *mut f32,
                    b: *const u8,
                );
                #[link_name=concat!("forge_dense4_",stringify!($k))]
                fn dense4(w: *const u8, a: *const u8, y: *mut f32, b: usize, n: usize);
                #[link_name=concat!("forge_v2_q4_",stringify!($k),"_m1")]
                fn q4m1(
                    w: *const u8,
                    a: *const *const u8,
                    y: *const *mut f32,
                    b: usize,
                    n: usize,
                    p: *const u8,
                );
                #[link_name=concat!("forge_v2_q4_",stringify!($k),"_m2")]
                fn q4m2(
                    w: *const u8,
                    a: *const *const u8,
                    y: *const *mut f32,
                    b: usize,
                    n: usize,
                    p: *const u8,
                );
                #[link_name=concat!("forge_v2_q4_",stringify!($k),"_m3")]
                fn q4m3(
                    w: *const u8,
                    a: *const *const u8,
                    y: *const *mut f32,
                    b: usize,
                    n: usize,
                    p: *const u8,
                );
                #[link_name=concat!("forge_v2_q4_",stringify!($k),"_m4")]
                fn q4m4(
                    w: *const u8,
                    a: *const *const u8,
                    y: *const *mut f32,
                    b: usize,
                    n: usize,
                    p: *const u8,
                );
                #[link_name=concat!("forge_q6_",stringify!($k))]
                fn q6(y: *mut f32, w: *const u8, a: *const u8, n: i32);
                #[link_name=concat!("forge_q6_pair_",stringify!($k))]
                fn q6_pair(
                    y: *mut f32,
                    w: *const u8,
                    a: *const u8,
                    n: i32,
                    z: *mut f32,
                    b: *const u8,
                );
                #[link_name=concat!("forge_dense6_",stringify!($k))]
                fn dense6(w: *const u8, a: *const u8, y: *mut f32, b: usize, n: usize);
                #[link_name=concat!("forge_v2_q6_",stringify!($k),"_m1")]
                fn q6m1(
                    w: *const u8,
                    a: *const *const u8,
                    y: *const *mut f32,
                    b: usize,
                    n: usize,
                    p: *const u8,
                );
                #[link_name=concat!("forge_v2_q6_",stringify!($k),"_m2")]
                fn q6m2(
                    w: *const u8,
                    a: *const *const u8,
                    y: *const *mut f32,
                    b: usize,
                    n: usize,
                    p: *const u8,
                );
                #[link_name=concat!("forge_v2_q6_",stringify!($k),"_m3")]
                fn q6m3(
                    w: *const u8,
                    a: *const *const u8,
                    y: *const *mut f32,
                    b: usize,
                    n: usize,
                    p: *const u8,
                );
                #[link_name=concat!("forge_v2_q6_",stringify!($k),"_m4")]
                fn q6m4(
                    w: *const u8,
                    a: *const *const u8,
                    y: *const *mut f32,
                    b: usize,
                    n: usize,
                    p: *const u8,
                );
                #[link_name=concat!("forge_q8_",stringify!($k))]
                fn q8(y: *mut f32, w: *const u8, a: *const u8, n: i32);
                #[link_name=concat!("forge_q8_pair_",stringify!($k))]
                fn q8_pair(
                    y: *mut f32,
                    w: *const u8,
                    a: *const u8,
                    n: i32,
                    z: *mut f32,
                    b: *const u8,
                );
            }
            Leaves {
                single: [q4, q6, q8],
                pair: [q4_pair, q6_pair, q8_pair],
                dense: [dense4, dense6],
                panels: [[q4m1, q4m2, q4m3, q4m4], [q6m1, q6m2, q6m3, q6m4]],
            }
        }};
    }
    macro_rules! select {($($k:literal),*)=>{match k {$($k=>Some(family!($k)),)* _=>None}}}
    select!(512, 2048, 2560, 3072, 4096, 6144, 8192, 10752)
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
    let n_align = match ty {
        QType::Q4K | QType::Q6K => 8,
        _ => 4,
    };
    if !eligible(k, n, n_align, y.len()) {
        return false;
    }
    #[cfg(forge_asm)]
    if (1..=8).contains(&y.len()) && y.len() == a.len() {
        let id = match ty {
            QType::Q4K if n.is_multiple_of(8) => 0,
            QType::Q6K if n.is_multiple_of(8) => 1,
            QType::Q8_0 => 2,
            _ => {
                miss(5, y.len());
                return false;
            }
        };
        let table = leaves(k).unwrap();
        let f = table.single[id];
        let pair = table.pair[id];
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
    miss(5, y.len());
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
    if !eligible(b * 256, y.len(), 4, 1) {
        return false;
    }
    if bytes == 210 {
        // SAFETY: complete compact Q6 panels, one validated row.
        return unsafe { panels(false, b, w, &[a], &[y.as_mut_ptr()], y.len()) };
    }
    let f = match bytes {
        148 | 274 => leaves(b * 256).unwrap().dense[usize::from(bytes == 274)],
        _ => {
            miss(5, 1);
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
    {
        leaves(k).map(|t| t.single[2])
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
    if !eligible(b * 256, n, 4, a.len()) {
        return false;
    }
    if !(1..=8).contains(&a.len()) || a.len() != y.len() {
        miss(5, a.len());
        return false;
    }
    let kernels = leaves(b * 256).unwrap().panels[usize::from(!q4)];
    for (act, out) in a.chunks(4).zip(y.chunks(4)) {
        // SAFETY: wave5 validates all v2 panel, activation, and output lengths.
        unsafe { kernels[act.len() - 1](w, act.as_ptr(), out.as_ptr(), b, n / 4, std::ptr::null()) }
    }
    COUNTS[if q4 { 3 } else { 4 }].fetch_add(a.len() as u64, Relaxed);
    true
}
