#![cfg(all(target_arch = "aarch64", forge_asm))]
use kernels_sys::{forge, quantize_act, QType};

#[test]
#[ignore = "time pinned GEMV in separate off and auto processes with --release"]
fn timed_gemv() {
    let (k, n) = (2048, 4096);
    for ty in [QType::Q4K, QType::Q6K, QType::Q8_0] {
        let mut weights = vec![0u8; n * ty.row_bytes(k)];
        for block in weights.chunks_exact_mut(ty.block_x_bytes()) {
            for (j, b) in block.iter_mut().enumerate() {
                *b = (j * 31) as u8;
            }
            let scales = if ty == QType::Q4K { 16 } else { ty.nr() };
            for h in block[..2 * scales].as_chunks_mut::<2>().0 {
                h.copy_from_slice(&0x3019u16.to_le_bytes());
            }
        }
        let mut act = vec![0; ty.act().bytes(k)];
        quantize_act(
            ty.act(),
            &(0..k).map(|i| (i as i8) as f32).collect::<Vec<_>>(),
            &mut act,
        );
        let mut out = vec![0.; n];
        let mut call = || kernels_sys::gemv(ty, k, &mut out, &weights, &act);
        for _ in 0..10 {
            call();
        }
        let start = std::time::Instant::now();
        for _ in 0..200 {
            call();
        }
        eprintln!("{ty:?} us={:.3}", start.elapsed().as_secs_f64() * 5000.);
        assert!(out.iter().all(|x| x.is_finite()));
    }
    assert_eq!(forge::forge_hits(), if forge::enabled() { 630 } else { 0 });
    assert_eq!(forge::forge_fallbacks(), 0);
}
