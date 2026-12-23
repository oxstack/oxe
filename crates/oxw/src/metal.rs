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
        batch: bool,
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
    Panel::bind(mapping, file_len, digest, layout)?.project(x)
}

/// Explicit MXFP4 batch. M=1..4 preserves CPU reduction order. M=8..64
/// rounds both operands to FP16 and accumulates in FP32.
pub fn project_rows(
    mapping: &[u8],
    file_len: usize,
    digest: Digest,
    layout: Layout,
    x: &[f32],
    m: usize,
) -> Result<Vec<f32>> {
    Panel::bind(mapping, file_len, digest, layout)?.project_rows(x, m)
}

/// Verified panel borrowed for a sequence of synchronous projections.
pub struct Panel<'a> {
    mapping: &'a [u8],
    offset: usize,
    n: usize,
    k: usize,
    width: u32,
}
impl<'a> Panel<'a> {
    pub fn bind(
        mapping: &'a [u8],
        file_len: usize,
        digest: Digest,
        layout: Layout,
    ) -> Result<Self> {
        let file = mapping.get(..file_len).ok_or("short OXF-3 mapping")?;
        let (root, panel) = verified_panel(file, digest)?;
        let [n, k] = root.extent.logical_shape;
        ensure(root.variant.layout == layout && k > 0 && k <= 32768 && n > 0 && n <= 262144)?;
        let width = match layout {
            Layout::GpuVec4Aligned => 256,
            Layout::Mxfp4PlusEmax => 32,
            _ => return Err("unsupported Metal panel layout".into()),
        };
        let offset = file.len() - panel.len();
        Ok(Self {
            mapping,
            offset,
            n: n as usize,
            k: k as usize,
            width,
        })
    }

    pub fn project(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.run(x, 1, false)
    }

    pub fn project_rows(&self, x: &[f32], m: usize) -> Result<Vec<f32>> {
        ensure(self.width == 32 && matches!(m,1..=4|8..=64))?;
        self.run(x, m, true)
    }

    fn run(&self, x: &[f32], m: usize, batch: bool) -> Result<Vec<f32>> {
        let Self {
            mapping,
            offset,
            n,
            k,
            width,
        } = *self;
        ensure(x.len() == k * m)?;
        let dims = [n as u32, k as u32, width, m as u32];
        let mut y = vec![0.; n * m];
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
                batch,
            )
        } || y.iter().any(|v| !v.is_finite())
        {
            return Err("Metal OXF-3 projection failed".into());
        }
        Ok(y)
    }
}
