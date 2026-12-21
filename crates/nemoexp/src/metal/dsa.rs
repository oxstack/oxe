//! Nano DSA. Keep selection on device through the attention reduction.
//! The CPU owns both cache packing and the two small boundary transforms.
use crate::{graph::Kv, tq4, Batch, KvMode, Shape};
use std::ptr;

unsafe extern "C" {
    fn nemo_dsa_run(
        n: u32,
        m: u32,
        format: u32,
        index: *const u8,
        kv: *const u8,
        iq: *const f32,
        proj: *const f32,
        q: *const f32,
        lut: *const f32,
        result: *mut f32,
        selected: *mut u32,
        times: *mut f64,
        scores: *const f32,
    ) -> bool;
}

#[derive(Default)]
pub(crate) struct Diagnostics<'a> {
    pub ids: Option<&'a mut [u32]>,
    pub times: Option<&'a mut [f64; 3]>,
    pub scores: Option<&'a [f32]>,
}

pub(crate) fn run(
    kv: &Kv,
    s: Shape,
    q: &Batch,
    iq: &Batch,
    proj: &Batch,
    diag: Diagnostics<'_>,
) -> Option<Batch> {
    let m = q.len();
    if (s.q, s.att, s.ih, s.idx, s.top) != (16, 256, 4, 128, 2048)
        || !(1..=4).contains(&m)
        || kv.shared != 0
        || iq.len() != m
        || proj.len() != m
        || q.iter().any(|x| x.len() != 4096)
        || iq.iter().any(|x| x.len() != 512)
        || proj.iter().any(|x| x.len() != 4)
    {
        return None;
    }
    let n = kv.len(s);
    if !(2048 + m - 1..=524288).contains(&n)
        || kv.rows.len() != n * 2 * kv.words(256)
        || kv.index.len() != n * kv.index_words(128)
        || diag.ids.as_ref().is_some_and(|x| x.len() != m * 2048)
        || diag.scores.is_some_and(|x| x.len() != m * n)
    {
        return None;
    }
    let rotated = kv.mode == KvMode::Tq4;
    let prepare = |rows: &Batch, dim| {
        let mut out = vec![0.; rows.len() * rows[0].len()];
        for (src, dst) in rows
            .iter()
            .flat_map(|r| r.chunks_exact(dim))
            .zip(out.chunks_exact_mut(dim))
        {
            if rotated {
                tq4::rotate_query(src, dst)
            } else {
                dst.copy_from_slice(src)
            }
        }
        out
    };
    let q = prepare(q, 256);
    let iq = prepare(iq, 128);
    let norm = 512f32.sqrt();
    let proj: Vec<_> = proj
        .iter()
        .flatten()
        .map(|&x| if rotated { x * norm.recip() } else { x / norm })
        .collect();
    let mut out = vec![0f32; m * 4096];
    // SAFETY: the shape and slice lengths above cover every native access.
    // No registered page extends outside a borrowed slice. Dispatch joins
    // before returning and all mutable outputs have exclusive ownership.
    let ok = unsafe {
        nemo_dsa_run(
            n as u32,
            m as u32,
            kv.mode as u32,
            kv.index.as_ptr().cast(),
            kv.rows.as_ptr().cast(),
            iq.as_ptr(),
            proj.as_ptr(),
            q.as_ptr(),
            tq4::CENTROIDS.as_ptr(),
            out.as_mut_ptr(),
            diag.ids.map_or(ptr::null_mut(), |x| x.as_mut_ptr()),
            diag.times.map_or(ptr::null_mut(), |x| x.as_mut_ptr()),
            diag.scores.map_or(ptr::null(), |x| x.as_ptr()),
        )
    };
    if !ok {
        return None;
    }
    if rotated {
        for head in out.as_chunks_mut::<256>().0 {
            for (b, block) in head.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                tq4::fwht64(block);
                tq4::apply_sign64(block, tq4::sign_mask(b as u64));
            }
        }
    }
    out.iter().all(|x| x.is_finite()).then(|| {
        out.as_chunks::<4096>()
            .0
            .iter()
            .map(|r| r.to_vec())
            .collect()
    })
}

// Validation only. Online softmax can round differently from CPU decode.
// Keep the verified target unchanged even on a one-bit difference.
pub(crate) fn shadow(kv: &Kv, s: Shape, q: &Batch, iq: &Batch, proj: &Batch) -> Option<Batch> {
    static VERIFY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*VERIFY.get_or_init(|| {
        std::env::var("OXE_NEMO_METAL_DSA").as_deref() == Ok("verify") && super::enabled()
    }) {
        return None;
    }
    run(kv, s, q, iq, proj, Diagnostics::default())
}

pub(crate) fn verify(candidate: Batch, reference: &mut Batch) {
    let mut error = 0f32;
    let mut exact = true;
    for (a, b) in candidate.iter().flatten().zip(reference.iter().flatten()) {
        exact &= a.to_bits() == b.to_bits();
        error = error.max((a - b).abs());
    }
    if exact {
        *reference = candidate;
    } else {
        static REPORT: std::sync::Once = std::sync::Once::new();
        REPORT.call_once(|| {
            eprintln!("Nano Metal DSA first mismatch (max abs {error:e}), retaining CPU attention")
        });
    }
}
