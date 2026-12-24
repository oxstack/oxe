use super::*;
use std::ffi::{c_char, c_void, CStr};

static ENGINE: std::sync::Mutex<()> = std::sync::Mutex::new(());
extern "C" {
    fn oxe_streaming_bytes() -> usize;
    fn oxe_sme_router(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        stride: usize,
        m: usize,
        n: usize,
        k: usize,
        work: *mut f32,
    ) -> i32;
    fn sysctlbyname(
        name: *const c_char,
        out: *mut c_void,
        len: *mut usize,
        new: *mut c_void,
        size: usize,
    ) -> i32;
    fn i8g_sme(
        x: *const u8,
        w: *const u8,
        sx: *const f32,
        sw: *const f32,
        y: *mut f32,
        stride: usize,
        m: usize,
        n: usize,
        chunk: usize,
        count: usize,
        fused: i32,
    ) -> i32;
}
fn query(name: &CStr) -> Option<bool> {
    let mut value = 0i32;
    let mut len = 4;
    // SAFETY: read-only query into a four-byte integer.
    unsafe {
        (sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        ) == 0
            && len == 4)
            .then_some(value == 1)
    }
}
fn feature(name: &CStr) -> bool {
    query(name) == Some(true)
}
pub fn enabled() -> bool {
    static ENABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLE.get_or_init(|| {
        // Darwin exposes the arithmetic subfeatures without FEAT_.
        let arithmetic = |standard, darwin| query(standard).unwrap_or_else(|| feature(darwin));
        matches!(
            std::env::var("OXE_METAL").as_deref(),
            Err(std::env::VarError::NotPresent) | Ok("on" | "auto" | "sme")
        ) && feature(c"hw.optional.arm.FEAT_SME")
            && feature(c"hw.optional.arm.FEAT_SME2")
            && arithmetic(c"hw.optional.arm.FEAT_SME_F32F32", c"hw.optional.arm.SME_F32F32")
            && arithmetic(c"hw.optional.arm.FEAT_SME_I8I32", c"hw.optional.arm.SME_I8I32")
            && arithmetic(c"hw.optional.arm.FEAT_SME_B16F32", c"hw.optional.arm.SME_B16F32")
            // SAFETY: RDSVL is reached only on SME2. Reject unsupported
            // lengths before allocating panels. Each leaf rechecks SVL.
            && unsafe { oxe_streaming_bytes() == 64 }
    })
}
/// Explicit CPU-only qualification of the quantized SME paths.
pub fn forced() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| enabled() && std::env::var("OXE_METAL").as_deref() == Ok("sme"))
}

// Called after check_pair, only for single-level overwrite.
pub(super) fn run(
    x: &Packed,
    w: &Packed,
    t: &Range<usize>,
    r: &Range<usize>,
    y: &mut [f32],
    stride: usize,
    order: Order,
) -> bool {
    if x.chunk < 256
        || t.len() < 4
        || r.len() < 4
        || !t.len().is_multiple_of(4)
        || !r.len().is_multiple_of(4)
    {
        return false;
    }
    // The lease protects only hardware occupancy. No shared data to poison.
    let _lease = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    let count = x.nchunks();
    // SAFETY: both ranges contain whole 32-vector tiles. Packed owns eight
    // codes per K step per vector and one scale per chunk. Check the full
    // strided span without wrapping before passing the output to ACLE.
    if (t.len() * G - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(r.len() * G))
        .is_none_or(|end| end > y.len())
    {
        return false;
    }
    unsafe {
        i8g_sme(
            x.data.as_ptr().add(t.start * x.group_bytes()).cast(),
            w.data.as_ptr().add(r.start * w.group_bytes()).cast(),
            x.scales().as_ptr().add(t.start * count * G),
            w.scales().as_ptr().add(r.start * count * G),
            y.as_mut_ptr(),
            stride,
            t.len() * G,
            r.len() * G,
            x.chunk,
            count,
            (order == Order::Fma) as i32,
        ) != 0
    }
}

#[test]
fn smopa_panel() {
    if !enabled() {
        return;
    }
    for order in [Order::MulAdd, Order::Fma] {
        for chunk in [256, 1024, 4096] {
            let k = 4096;
            let data: Vec<_> = (0..136 * k)
                .map(|i| ((i * 37 + i / 711) % 257) as f32 / 91.0 - 1.3)
                .collect();
            let x = Packed::from_f32(&data, 136, k, chunk);
            let mut a = vec![123.0; 32 * 131];
            let mut b = a.clone();
            let now = std::time::Instant::now();
            for _ in 0..40 {
                for t in 0..4 {
                    gemm(
                        &x,
                        &x,
                        t + 1..t + 2,
                        1..17,
                        &mut a[t * 8 * 131..],
                        131,
                        order,
                        false,
                    );
                }
            }
            let cpu = now.elapsed();
            let now = std::time::Instant::now();
            for _ in 0..40 {
                assert!(run(&x, &x, &(1..5), &(1..17), &mut b, 131, order));
            }
            eprintln!(
                "{order:?} chunk {chunk}: SMMLA {cpu:?} SME {:?}",
                now.elapsed()
            );
            assert!(a.iter().zip(b).all(|(l, r)| l.to_bits() == r.to_bits()));
        }
    }
}

/// Full tiles of the F32 router, matching the NEON dot reduction.
/// Eligible calls wait for the shared streaming engine.
///
/// # Safety
/// X and W must be contiguous matrices of m and n rows respectively,
/// each k floats wide. Y owns n floats in each of m rows at stride, and
/// must not alias either input.
pub unsafe fn router(
    x: *const f32,
    w: *const f32,
    y: *mut f32,
    stride: usize,
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    if !(16..=512).contains(&m)
        || !(16..=256).contains(&n)
        || !(256..=4096).contains(&k)
        || !(m | n | k).is_multiple_of(16)
        || stride < n
        || stride > 65536
        || !enabled()
    {
        return false;
    }
    // The lease protects only hardware occupancy. No shared data to poison.
    let _lease = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    // At most 1.26 MiB for one active process-wide call. ZA transposes
    // up to 64 weight rows and one 16-token slab, plus two reduction tiles.
    // All scratch is written before it is read.
    let mut work = Vec::<f32>::new();
    if work.try_reserve_exact((n.min(64) + 16) * k + 512).is_err() {
        return false;
    }
    for r in (0..n).step_by(64) {
        // SAFETY: complete tiles within the extents required above.
        if unsafe {
            oxe_sme_router(
                x,
                w.add(r * k),
                y.add(r),
                stride,
                m,
                (n - r).min(64),
                k,
                work.as_mut_ptr(),
            )
        } != 1
        {
            return false;
        }
    }
    static AUDIT: std::sync::Once = std::sync::Once::new();
    AUDIT.call_once(|| {
        if std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1") {
            eprintln!("oxe SME: first FMOPA projection {m}x{n}x{k}");
        }
    });
    true
}

#[test]
fn contending_sme_panels_keep_the_matrix_path() {
    if !enabled() {
        return;
    }
    let x = Packed::from_f32(&vec![0.125; 32 * 256], 32, 256, 256);
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                let mut y = vec![0.; 32 * 32];
                barrier.wait();
                for _ in 0..8 {
                    assert!(run(&x, &x, &(0..4), &(0..4), &mut y, 32, Order::MulAdd));
                }
                assert!(y.iter().all(|v| (*v - 4.).abs() < 1e-5));
            });
        }
    });
}
