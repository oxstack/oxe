//! Metal GEMV over immutable OXF-3 planes.
use crate::{
    ensure,
    oxf3::{Digest, Layout},
    packer::verified_panel,
    Result,
};
const SOURCE: &str = concat!(include_str!("panel.metal"), "\0");
unsafe extern "C" {
    fn oxw_panel(
        src: *const u8,
        base: *const u8,
        len: usize,
        offset: usize,
        dims: *const u32,
        x: *const f32,
        y: *mut f32,
    ) -> bool;
}

/// Bind a page-aligned mapping. The file length excludes optional page padding.
/// The mapping and input must remain immutable through synchronous completion.
pub fn project(
    mapping: &[u8],
    file_len: usize,
    digest: Digest,
    layout: Layout,
    x: &[f32],
) -> Result<Vec<f32>> {
    let file = mapping.get(..file_len).ok_or("short OXF-3 mapping")?;
    let (root, panel) = verified_panel(file, digest)?;
    let [n, k] = root.extent.logical_shape;
    ensure(root.variant.layout == layout && k == x.len() as u64 && k <= 32768 && n <= 262144)?;
    let width = match layout {
        Layout::GpuVec4Aligned => 256,
        Layout::Mxfp4PlusEmax => 32,
        _ => return Err("unsupported Metal panel layout".into()),
    };
    let offset = file.len() - panel.len();
    let dims = [n as u32, k as u32, width];
    let mut y = vec![0.; n as usize];
    // SAFETY: verified_panel checks plane geometry and sidecar. The driver
    // validates page coverage and waits before releasing the borrowed bytes.
    if !unsafe {
        oxw_panel(
            SOURCE.as_ptr(),
            mapping.as_ptr(),
            mapping.len(),
            offset,
            dims.as_ptr(),
            x.as_ptr(),
            y.as_mut_ptr(),
        )
    } || y.iter().any(|v| !v.is_finite())
    {
        return Err("Metal OXF-3 projection failed".into());
    }
    Ok(y)
}
