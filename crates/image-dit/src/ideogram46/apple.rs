use super::Weights;
use oxe_ane::{
    f16,
    macos::{self, ImageKey, Precision},
};
use std::sync::atomic::{AtomicU64, Ordering};

/// Process-local identity for one immutable set of opened shards.
/// Reopening even at the same address must miss the cache.
pub struct ImageWeights(u64);
impl Default for ImageWeights {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

impl ImageWeights {
    /// Called through the approximate Graph::block fused FFN hook only.
    pub fn ffn(&self, w: &dyn Weights, layer: usize, x: &[f32]) -> Option<Vec<f32>> {
        const D: usize = 4608;
        const H: usize = 12288;
        if layer != 0 || !macos::image_ffn_enabled() {
            return None;
        }
        let mut weights = [0; 32];
        weights[..8].copy_from_slice(&self.0.to_le_bytes());
        let key = ImageKey {
            weights,
            m: x.len() / D,
            k: D,
            ffn: true,
            precision: Precision::Channel8,
        };
        macos::image_run(key, x, || {
            if sched::available_memory().ok()? < 4 << 30 {
                return None;
            }
            [(1, [H, D]), (3, [H, D]), (2, [D, H])]
                .into_iter()
                .map(|(i, shape)| {
                    let data = w
                        .tensor(&format!("layers.0.feed_forward.w{i}.weight"), &shape)
                        .ok()?;
                    if data.len() != D * H {
                        return None;
                    }
                    Some(data.into_iter().map(f16::from_f32).collect())
                })
                .collect()
        })
    }
}
