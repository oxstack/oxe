//! Checked, allocation-free decode and verify kernels.
#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_w5_gdn(
        history: *const *mut f32,
        input: *const *const f32,
        weights: *const *const f32,
        mixed: *const *mut f32,
        first: usize,
        dst: *mut f32,
        src: *const f32,
        n: usize,
        gate: f32,
        beta: f32,
        eps: f32,
        norm: *const f32,
        z: *const f32,
        out: *mut f32,
    );
}

/// One value head. Offsets are channel indices in the combined Q/K/V rows.
pub struct GdnHead<'a> {
    /// Disjoint Q, K and V history rows, three saved taps per channel.
    pub history: [&'a mut [f32]; 3],
    pub input: &'a [f32],
    pub weights: &'a [f32],
    pub mixed: &'a mut [f32],
    pub offsets: [usize; 3],
    pub reuse_qk: bool,
    pub dst: &'a mut [f32],
    pub src: Option<&'a [f32]>,
    pub norm: &'a [f32],
    pub z: &'a [f32],
    pub out: &'a mut [f32],
}
impl GdnHead<'_> {
    #[allow(unused_variables)]
    pub fn run(self, gate: f32, beta: f32, eps: f32) -> bool {
        #[cfg(draft_asm)]
        if crate::fused::enabled() {
            let n = self.out.len();
            if n == 0 || !n.is_multiple_of(16) {
                return false;
            }
            let state = n.checked_mul(n).unwrap();
            assert!(self.dst.len() >= state && self.norm.len() >= n && self.z.len() >= n);
            let src = self.src.map_or(self.dst.as_ptr(), |s| {
                assert!(s.len() >= state);
                s.as_ptr()
            });
            for i in self.offsets {
                let end = i.checked_add(n).unwrap();
                assert!(
                    end <= self.weights.len() / 4
                        && end <= self.input.len()
                        && end <= self.mixed.len()
                );
            }
            let history = self.history.map(|row| {
                assert!(row.len() / 3 >= n);
                row.as_mut_ptr()
            });
            let input = self.offsets.map(|i| self.input[i..].as_ptr());
            let weights = self.offsets.map(|i| self.weights[4 * i..].as_ptr());
            let mixed = self
                .offsets
                .map(|i| self.mixed.as_mut_ptr().wrapping_add(i));
            // SAFETY: each four-tap row and state span checked above. The
            // x4 loop loads the old state before updating it in place.
            unsafe {
                oxe_w5_gdn(
                    history.as_ptr(),
                    input.as_ptr(),
                    weights.as_ptr(),
                    mixed.as_ptr(),
                    if self.reuse_qk { 2 } else { 0 },
                    self.dst.as_mut_ptr(),
                    src,
                    n,
                    gate,
                    beta,
                    eps,
                    self.norm.as_ptr(),
                    self.z.as_ptr(),
                    self.out.as_mut_ptr(),
                )
            };
            return true;
        }
        false
    }
}

pub struct Lane<'a> {
    pub x: &'a mut [f32],
    pub add: Option<&'a [f32]>,
    pub packed: &'a mut [u8],
}
#[cfg(draft_asm)]
#[repr(C)]
#[derive(Clone, Copy)]
struct Row {
    x: *mut f32,
    add: *const f32,
    packed: *mut u8,
}
#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_w5_norm(
        rows: *const Row,
        w: *const f32,
        tile: *mut f32,
        n: usize,
        count: usize,
        projections: *const usize,
        eps: f32,
    );
    fn oxe_w5_gate(g: *const f32, u: *const f32, y: *mut u8, n: usize, tile: *mut f32);
}
/// All lanes must either supply a residual or omit it. Projection addresses
/// are PRFM hints only. The assembly never dereferences them.
#[allow(unused_variables)]
pub fn norm(
    lanes: &mut [Lane<'_>],
    w: &[f32],
    tile: &mut [f32],
    projections: [usize; 3],
    eps: f32,
) -> bool {
    #[cfg(draft_asm)]
    if crate::fused::enabled() && (1..=16).contains(&lanes.len()) {
        let n = lanes[0].x.len();
        let add = lanes[0].add.is_some();
        assert!(n > 0 && n.is_multiple_of(256) && w.len() >= n && tile.len() >= 256);
        let row = |l: &mut Lane<'_>| {
            assert!(l.x.len() == n && l.packed.len() >= crate::ActType::Q8K.bytes(n));
            assert_eq!(l.add.map(|a| a.len()), add.then_some(n));
            Row {
                x: l.x.as_mut_ptr(),
                add: l.add.map_or(std::ptr::null(), |a| a.as_ptr()),
                packed: l.packed.as_mut_ptr(),
            }
        };
        let mut run = |group: &[Row]| {
            // SAFETY: rows are disjoint and sized above, including the optional addends.
            unsafe {
                oxe_w5_norm(
                    group.as_ptr(),
                    w.as_ptr(),
                    tile.as_mut_ptr(),
                    n,
                    group.len(),
                    projections.as_ptr(),
                    eps,
                )
            }
        };
        // Decode needs only one descriptor. Clearing a 16-entry table
        // costs more than the packing gain on short Oryon rows.
        if let [lane] = lanes {
            run(&[row(lane)]);
            return true;
        }
        let mut rows = [Row {
            x: std::ptr::null_mut(),
            add: std::ptr::null(),
            packed: std::ptr::null_mut(),
        }; 8];
        for chunk in lanes.chunks_mut(8) {
            for (r, l) in rows.iter_mut().zip(chunk.iter_mut()) {
                *r = row(l);
            }
            let group = &rows[..chunk.len()];
            if group.len() == 8 {
                run(group);
            } else {
                group.chunks(4).for_each(&mut run);
            }
        }
        return true;
    }
    false
}
/// One or more complete expert blocks. Scratch is private to the worker.
#[allow(unused_variables)]
pub fn gate(g: &[f32], u: &[f32], out: &mut [u8], tile: &mut [f32]) -> bool {
    #[cfg(draft_asm)]
    if crate::fused::enabled() && !g.is_empty() && g.len().is_multiple_of(256) {
        assert!(
            u.len() == g.len()
                && out.len() >= crate::ActType::Q8K.bytes(g.len())
                && tile.len() >= 256
        );
        // SAFETY: complete blocks and a disjoint one-block tile.
        unsafe {
            oxe_w5_gate(
                g.as_ptr(),
                u.as_ptr(),
                out.as_mut_ptr(),
                g.len(),
                tile.as_mut_ptr(),
            )
        }
        return true;
    }
    false
}

/// Stream a validated archive chunk directly against one Q8_K activation.
/// Returns false on unsupported machines or inconsistent extents. Callers
/// must discard any partial output on failure.
pub fn stream_gemv(chunk: &gguf::oxe2::Chunk<'_>, act: &[u8], out: &mut [f32]) -> bool {
    dispatch(chunk, act, out, false)
}

#[allow(unused_variables)]
fn dispatch(chunk: &gguf::oxe2::Chunk<'_>, act: &[u8], out: &mut [f32], selective: bool) -> bool {
    #[cfg(draft_asm)]
    if crate::fused::enabled()
        && std::arch::is_aarch64_feature_detected!("dotprod")
        && chunk.blocks_per_row > 0
        && chunk.blocks_per_row <= 8192
        && out.len() == chunk.rows.len()
        && act.len() == chunk.blocks_per_row * 292
    {
        // SAFETY: dotprod detected, stream extents checked on every read.
        return unsafe { stream::run(chunk, act, out, selective) }.is_some();
    }
    false
}
#[cfg(draft_asm)]
mod stream;

/// Prefer streaming over resident native weights only for the measured
/// sparse regimes and v2 dense panels. A false return requests the ordinary packed GEMV.
/// Call stream_gemv directly when no resident copy is available.
pub fn gemv(chunk: &gguf::oxe2::Chunk<'_>, act: &[u8], out: &mut [f32]) -> bool {
    let n = chunk.blocks_per_row;
    if n == 0 || n > 8192 || out.len() < 64 || chunk.index.raw().is_none() {
        return false;
    }
    if chunk.cold.decoded_len() == 0 {
        // Structured planes were measured at K=2048. Require the
        // specialized kernel to succeed before accepting the result.
        return n == 8 && dispatch(chunk, act, out, true);
    }
    let row = n * chunk.kind.size();
    let cold = chunk.cold.decoded_len();
    if !chunk.cold.zero_runs()
        || !cold.is_multiple_of(row)
        || cold / row < out.len() - out.len() / 8
    {
        return false;
    }
    stream_gemv(chunk, act, out)
}

/// Direct v2 verify. All destinations must be independently writable.
/// Set i8mm=false to exercise the dotprod-only path. False requests a full retry.
#[allow(unused_variables)]
pub fn stream_lanes(
    chunk: &gguf::oxe2::Chunk<'_>,
    acts: &[&[u8]],
    outs: &mut [&mut [f32]],
    i8mm: bool,
) -> bool {
    #[cfg(draft_asm)]
    if crate::fused::enabled() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return wide::run(
            chunk,
            acts,
            outs,
            i8mm && std::arch::is_aarch64_feature_detected!("i8mm"),
        );
    }
    false
}
#[cfg(draft_asm)]
mod wide;
