//! Only the approximate stream supplies a model file. Admit block zero
//! so a long sequential pass cannot churn the entire resident set.
use super::*;
use oxe_ane::{
    f16,
    macos::{self, ImageKey, Precision},
};
use sha2::{Digest, Sha256};
use std::os::unix::fs::MetadataExt;

fn stage(m: &Mat) -> Option<Vec<f16>> {
    let (o, k) = m.shape();
    let mut weights = Vec::with_capacity(k * o);
    let mut row = vec![0.; k];
    for i in 0..o {
        m.read_row(i, &mut row).ok()?;
        weights.extend(row.iter().copied().map(f16::from_f32));
    }
    Some(weights)
}

fn supported(kinds: &[Kind], rows: usize, fused: bool) -> bool {
    match kinds {
        [Kind::Gate, Kind::Up, Kind::Down] => fused && matches!(rows, 256 | 512 | 1024),
        [Kind::Gate | Kind::Up] => {
            !fused && macos::prefer_ane(rows, 4096, 12288, Precision::Channel8)
        }
        _ => false,
    }
}

impl Stream<'_, '_> {
    pub(super) fn apple(
        &self,
        layer: usize,
        kinds: &[Kind],
        x: &[f32],
        m: usize,
    ) -> Option<Vec<f32>> {
        if layer != 0
            || self.device.is_some()
            || !oxe_ane::enabled()
            || !supported(kinds, m, macos::image_ffn_enabled())
        {
            return None;
        }
        let ffn = kinds.len() == 3;
        // Immutable GGUF identity from the actual mapped file, never a
        // path or address that could be recycled across encoder instances.
        let meta = self.file?.metadata().ok()?;
        let mut hash = Sha256::new().chain_update(b"qwen3-vl-8b-block-0");
        for v in [
            meta.dev(),
            meta.ino(),
            meta.len(),
            meta.ctime() as u64,
            meta.ctime_nsec() as u64,
            meta.mtime() as u64,
            meta.mtime_nsec() as u64,
        ] {
            hash.update(v.to_le_bytes());
        }
        for &kind in kinds {
            let mat = self.w.layers.first()?.mat(kind);
            let shape = if kind == Kind::Down {
                (4096, 12288)
            } else {
                (12288, 4096)
            };
            if mat.shape() != shape {
                return None;
            }
            hash.update(kind.gguf());
        }
        let key = ImageKey {
            weights: hash.finalize().into(),
            m,
            k: 4096,
            ffn,
            precision: Precision::Channel8,
        };
        macos::image_run(key, x, || {
            if sched::available_memory().ok()? < if ffn { 4 << 30 } else { 2 << 30 } {
                return None;
            }
            kinds
                .iter()
                .map(|&kind| stage(self.w.layers[0].mat(kind)))
                .collect()
        })
    }
}

#[test]
fn unsupported_projections_and_fused_fallback_skip_staging() {
    for kind in [Kind::Q, Kind::K, Kind::V, Kind::O, Kind::Down] {
        assert!(!supported(&[kind], 1024, false));
    }
    for kind in [Kind::Gate, Kind::Up] {
        assert!(!supported(&[kind], 256, false));
        assert!(!supported(&[kind], 1023, false));
        assert!(supported(&[kind], 512, false));
        assert!(supported(&[kind], 1024, false));
        assert!(!supported(&[kind], 1024, true));
    }
    let triple = [Kind::Gate, Kind::Up, Kind::Down];
    assert!(!supported(&triple, 1024, false));
    assert!(supported(&triple, 256, true));
    assert!(!supported(&triple, 1025, true));
}
