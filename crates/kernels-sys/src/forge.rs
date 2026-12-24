//! Counters count output vectors. Enable once before the first projection.
use crate::QType;
use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    OnceLock,
};
pub type Gemv = unsafe extern "C" fn(*mut f32, *const u8, *const u8, i32);
static COUNTS: [sched::Padded<AtomicU64>; 7] = [const { sched::Padded(AtomicU64::new(0)) }; 7];
/// Q4_K, Q6_K, Q8_0, dense Q4, dense Q6, unsupported format/lanes,
/// and out-of-shape attempts. Retries through another entry point count again.
pub fn counters() -> [u64; 7] {
    std::array::from_fn(|i| COUNTS[i].load(Relaxed))
}
pub fn forge_hits() -> u64 {
    counters()[..5].iter().sum()
}
pub fn forge_fallbacks() -> u64 {
    counters()[5..].iter().sum()
}

fn detected_profile() -> bool {
    if !cfg!(forge_asm) {
        return false;
    }
    let apple = option_env!("FORGE_APPLE") == Some("true");
    if cfg!(target_os = "macos") {
        return apple;
    }
    std::fs::read_to_string("/proc/cpuinfo").is_ok_and(|info| matches_cpu(&info, apple))
}
fn matches_cpu(info: &str, apple: bool) -> bool {
    let mut saw_core = false;
    let mut saw_impl = false;
    let mut saw_part = false;
    let mut saw_feat = false;
    let mut ok_core = true;
    for line in info.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "processor" => {
                if saw_core && (!ok_core || !saw_impl || !saw_feat || (!apple && !saw_part)) {
                    return false;
                }
                saw_core = true;
                saw_impl = false;
                saw_part = false;
                saw_feat = false;
                ok_core = true;
            }
            "CPU implementer" => {
                saw_impl = true;
                ok_core &= if apple { val == "0x61" } else { val == "0x51" };
            }
            "CPU part" => {
                saw_part = true;
                if !apple {
                    ok_core &= matches!(val, "0x001" | "0x002");
                }
            }
            "Features" => {
                saw_feat = true;
                let mut has_dp = false;
                let mut has_i8mm = false;
                for tok in val.split_whitespace() {
                    if tok == "asimddp" {
                        has_dp = true;
                    } else if tok == "i8mm" {
                        has_i8mm = true;
                    }
                }
                ok_core &= has_dp && (apple || has_i8mm);
            }
            _ => {}
        }
    }
    saw_core && ok_core && saw_impl && saw_feat && (apple || saw_part)
}

#[test]
fn apple_auto_requires_dotprod_on_every_core() {
    let dp = "processor: 0\nCPU implementer: 0x61\nFeatures: asimd asimddp\n";
    assert!(matches_cpu(dp, true));
    assert!(!matches_cpu(
        &format!("{dp}processor: 1\nCPU implementer: 0x61\nFeatures: asimd\n"),
        true
    ));
    let oryon = "processor: 0\nCPU implementer: 0x51\nCPU part: 0x001\nFeatures: asimddp";
    assert!(!matches_cpu(oryon, false));
    assert!(matches_cpu(&format!("{oryon} i8mm"), false));
    assert!(!matches_cpu(oryon, true));
}
/// Process-wide policy, resolved once before choosing packed projection paths.
#[inline]
pub fn enabled() -> bool {
    policy().gemv
}
/// Generated pairs reread each panel for every pair of verify lanes.
/// Keep native weight-sharing paths and dedicated decode kernels on Apple Linux.
#[inline]
pub fn multi_enabled() -> bool {
    policy().multi
}
#[derive(Clone, Copy, Default)]
struct Policy {
    gemv: bool,
    multi: bool,
}
fn parse_policy(value: Option<&str>, built: bool, auto_ok: bool, linux_apple: bool) -> Policy {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("auto") => Policy {
            gemv: auto_ok,
            multi: auto_ok && !linux_apple,
        },
        Some("on") => {
            if !built {
                panic!("Forge requires an ARM64 assembly build")
            }
            Policy {
                gemv: true,
                multi: true,
            }
        }
        Some("off") | None => Policy::default(),
        _ => panic!("OXE_FORGE_DISPATCH expects off, auto or on"),
    }
}
#[test]
fn forge_setting_trims_and_lowercases() {
    for v in [" on ", " ON "] {
        let p = parse_policy(Some(v), true, false, false);
        assert!(p.gemv && p.multi);
    }
    let auto = parse_policy(Some(" Auto "), true, true, true);
    assert!(auto.gemv && !auto.multi);
    let off = parse_policy(Some(" OFF "), true, true, false);
    assert!(!off.gemv && !off.multi);
}
// Linux forge_mm.S targets I8MM even in Apple builds.
// Cache both choices together so a later environment change cannot widen them.
fn policy() -> Policy {
    static ON: OnceLock<Policy> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = match std::env::var("OXE_FORGE_DISPATCH") {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => std::env::var("OXE_FORGE_KERNELS").ok(),
            Err(_) => panic!("OXE_FORGE_DISPATCH expects off, auto or on"),
        };
        let linux_apple = cfg!(target_os = "linux") && option_env!("FORGE_APPLE") == Some("true");
        parse_policy(
            raw.as_deref(),
            cfg!(forge_asm),
            detected_profile(),
            linux_apple,
        )
    })
}
fn eligible(k: usize, n: usize, n_align: usize, rows: usize) -> bool {
    if !enabled() {
        return false;
    }
    let admitted = k > 0
        && k <= i32::MAX as usize
        && k.is_multiple_of(256)
        && n > 0
        && n <= i32::MAX as usize
        && n.is_multiple_of(n_align);
    #[cfg(forge_asm)]
    let admitted = admitted && leaves(k).is_some();
    if !admitted {
        miss(6, rows);
    }
    admitted
}
fn miss(i: usize, rows: usize) {
    COUNTS[i].fetch_add(rows as u64, Relaxed);
    sched::forbid_fallback("unsupported Forge projection");
}
#[cfg(forge_asm)]
type Tile =
    unsafe extern "C" fn(*const u8, *const *const u8, *const *mut f32, usize, usize, *const u8);
#[cfg(forge_asm)]
struct Leaves {
    mm: [unsafe extern "C" fn(*mut f32, usize, *const u8, *const u8, i32, i32); 3],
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
                #[link_name=concat!("forge_mm4_",stringify!($k))]
                fn mm4(s: *mut f32, bs: usize, w: *const u8, a: *const u8, nr: i32, nc: i32);
                #[link_name=concat!("forge_mm6_",stringify!($k))]
                fn mm6(s: *mut f32, bs: usize, w: *const u8, a: *const u8, nr: i32, nc: i32);
                #[link_name=concat!("forge_mm8_",stringify!($k))]
                fn mm8(s: *mut f32, bs: usize, w: *const u8, a: *const u8, nr: i32, nc: i32);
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
                mm: [mm4, mm6, mm8],
                single: [q4, q6, q8],
                pair: [q4_pair, q6_pair, q8_pair],
                dense: [dense4, dense6],
                panels: [[q4m1, q4m2, q4m3, q4m4], [q6m1, q6m2, q6m3, q6m4]],
            }
        }};
    }
    macro_rules! select {($($k:literal),*)=>{match k {$($k=>Some(family!($k)),)* _=>None}}}
    select!(
        512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 8192, 10240, 10752, 12288, 14336
    )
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
    if ty == QType::Q5K || (y.len() != 1 && (!multi_enabled() || sched::is_snapdragon())) {
        return false;
    }
    let n_align = match ty {
        QType::Q4K | QType::Q6K => 8,
        _ => 4,
    };
    let tuned =
        y.len() == 1 && tuned_q4(ty, k) && n > 0 && n.is_multiple_of(8) && i32::try_from(n).is_ok();
    if !tuned && !eligible(k, n, n_align, y.len()) {
        return false;
    }
    #[cfg(forge_asm)]
    if (1..=crate::VL_PANEL_MAX_LANES).contains(&y.len()) && y.len() == a.len() {
        let id = match ty {
            QType::Q4K if n.is_multiple_of(8) => 0,
            QType::Q6K if n.is_multiple_of(8) => 1,
            QType::Q8_0 => 2,
            _ => {
                miss(5, y.len());
                return false;
            }
        };
        let Some(table) = leaves(k) else { return false };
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
        148 | 274 => {
            let Some(table) = leaves(b * 256) else {
                return false;
            };
            table.dense[usize::from(bytes == 274)]
        }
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
    if !multi_enabled()
        || (a.len() > 1 && sched::is_snapdragon())
        || !eligible(b * 256, n, 4, a.len())
    {
        return false;
    }
    if !(1..=crate::VL_PANEL_MAX_LANES).contains(&a.len()) || a.len() != y.len() {
        miss(5, a.len());
        return false;
    }
    let Some(table) = leaves(b * 256) else {
        return false;
    };
    let kernels = table.panels[usize::from(!q4)];
    for (act, out) in a.chunks(4).zip(y.chunks(4)) {
        // SAFETY: wave5 validates all v2 panel, activation, and output lengths.
        unsafe { kernels[act.len() - 1](w, act.as_ptr(), out.as_ptr(), b, n / 4, std::ptr::null()) }
    }
    COUNTS[if q4 { 3 } else { 4 }].fetch_add(a.len() as u64, Relaxed);
    true
}

#[cfg(forge_asm)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm(
    ty: QType,
    k: usize,
    s: *mut f32,
    bs: usize,
    w: *const u8,
    a: *const u8,
    nr: usize,
    nc: usize,
) -> bool {
    if ty == QType::Q5K || !multi_enabled() {
        return false;
    }
    // On macOS I8MM-capable silicon (M4+), forge_mm.S is built for baseline M1
    // dotprod; keep native smmla in oxe_ggml_cpp active instead of downgrading.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if std::arch::is_aarch64_feature_detected!("i8mm") {
        return false;
    }
    if nr == 0 || nr > i32::MAX as usize || !nr.is_multiple_of(4) {
        if enabled() {
            miss(5, nr);
        }
        return false;
    }
    let n_align = match ty {
        QType::Q4K | QType::Q6K => 8,
        _ => 4,
    };
    if !eligible(k, nc, n_align, nr) {
        return false;
    }
    let index = match ty {
        QType::Q4K if nc.is_multiple_of(8) => 0,
        QType::Q6K if nc.is_multiple_of(8) => 1,
        QType::Q8_0 => 2,
        _ => {
            miss(5, nr);
            return false;
        }
    };
    // SAFETY: gemm_raw guarantees complete four-row groups and packed panels.
    let Some(table) = leaves(k) else { return false };
    unsafe { (table.mm[index])(s, bs, w, a, nr as i32, nc as i32) };
    COUNTS[index].fetch_add(nr as u64, Relaxed);
    true
}

/// Only the single-lane, 2048-column Q4_K leaf is admitted by the tuner.
/// Explicit operator settings always take precedence.
static TUNED_Q4: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn q4_trial() -> Option<Gemv> {
    #[cfg(forge_asm)]
    if std::env::var_os("OXE_FORGE_DISPATCH").is_none()
        && std::env::var_os("OXE_FORGE_KERNELS").is_none()
        && detected_profile()
    {
        return Some(leaves(2048)?.single[0]);
    }
    None
}
pub fn use_tuned_q4(on: bool) {
    TUNED_Q4.store(on && q4_trial().is_some(), Relaxed);
}
#[inline]
pub(crate) fn tuned_q4(ty: QType, k: usize) -> bool {
    ty == QType::Q4K && k == 2048 && TUNED_Q4.load(Relaxed)
}

#[cfg(forge_asm)]
#[test]
#[ignore = "run with OXE_FORGE_DISPATCH=on and OXE_FORBID_FALLBACK=1"]
#[should_panic(expected = "unsupported Forge projection")]
fn aligned_k_without_leaf_is_a_fallback() {
    assert!(leaves(768).is_none());
    eligible(768, 512, 8, 1);
}
