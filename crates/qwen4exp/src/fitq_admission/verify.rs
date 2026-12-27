//! Shared by CLI preflight and the native worker, without linking the graph into the CLI.
use std::io::{Error, Result};

pub const DEFAULT_DRAFT_DEPTH: usize = 5;

pub fn qwen_depth(depth: usize, external: bool) -> usize {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) && !external {
        depth.min(3)
    } else {
        depth
    }
}

// Each intermediate row owns one Vec per recurrent or convolution bank.
// The original pre-burst rollback bank is in the base workspace already.
pub(crate) fn checkpoint_bytes(elements: usize, banks: usize, depth: usize) -> Result<usize> {
    let invalid = || Error::other("invalid FITQ verify checkpoint size");
    let headers = banks
        .checked_mul(size_of::<Vec<f32>>())
        .ok_or_else(invalid)?;
    elements
        .checked_mul(size_of::<f32>())
        .and_then(|n| n.checked_add(headers))
        .and_then(|n| n.checked_mul(depth))
        .ok_or_else(invalid)
}

/// Inline banks for the validated 35B graph. Every fourth layer is QSA.
/// The 30 GDN layers each keep the delta state and three QKV rows.
/// PLE has four streams, a four-tap convolution and dilation three.
pub fn verify_workspace(depth: usize) -> Result<usize> {
    const GDN: usize = 30;
    const STATE: usize = 128 * 128 * 32;
    const HISTORY: usize = 3 * 128 * (2 * 16 + 32);
    const PLE: usize = 3 * 3 * 4 * 2048;
    match depth {
        0 | 1 => Ok(0),
        2..=8 => checkpoint_bytes(GDN * (STATE + HISTORY) + PLE, GDN * 2 + 1, depth),
        _ => Err(Error::other("FITQ draft depth exceeds eight")),
    }
}
