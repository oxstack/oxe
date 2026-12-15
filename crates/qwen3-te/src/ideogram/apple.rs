//! Opt-in W8 projection for the approximate Ideogram text encoder.
use super::*;
use oxe_ane::{
    f16,
    macos::{self, Precision, Resident},
};

fn prepare(m: &Mat, n: usize) -> Option<Resident> {
    let (o, k) = m.shape();
    // One program at a time. Reserve headroom for FP16 staging, protobuf
    // copies, the Core ML compiler and the full-width activation buffers.
    if (n, k, o) != (1024, 4096, 12288)
        || !macos::prefer_ane(n, k, o, Precision::W8)
        || !sched::available_memory().is_ok_and(|bytes| bytes >= 2 << 30)
        || !macos::available()
    {
        return None;
    }
    let mut weights = Vec::with_capacity(k * o);
    let mut row = vec![0.; k];
    for i in 0..o {
        m.read_row(i, &mut row).ok()?;
        weights.extend(row.iter().copied().map(f16::from_f32));
    }
    Resident::projection(n, k, o, &weights, Precision::W8).ok()?
}

pub(super) fn project(m: &Mat, x: &[f32], n: usize, out: &mut Vec<f32>) -> bool {
    let Some(mut model) = prepare(m, n) else {
        return false;
    };
    out.resize(n * m.o(), 0.);
    model.run(x, out).is_ok()
}

#[test]
fn unsupported_shapes_preserve_fallback_output() {
    for (n, k, o) in [
        (1023, 4096, 12288),
        (1024, 12288, 4096),
        (1024, 4608, 12288),
        (512, 2560, 9728),
    ] {
        // Rejection must happen before even reading the weight bytes.
        let m = Mat::Bf16 { o, k, bytes: &[] };
        let mut out = vec![42.];
        assert!(!project(&m, &[], n, &mut out));
        assert_eq!(out, [42.]);
    }
}
