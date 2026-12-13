//! Projection and activation layout adapted from the tsunami4 dual lab.
use super::*;
pub(super) struct Matrix<'a> {
    raw: &'a [u8],
    packed: Vec<u8>,
    q: QType,
    k: usize,
    o: usize,
}

impl WeightRows for Matrix<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.o, self.k)
    }
    fn read_row(&self, i: usize, dst: &mut [f32]) -> R<()> {
        let b = self.q.row_bytes(self.k);
        cpu::dequantize_row(self.q, &self.raw[i * b..(i + 1) * b], dst);
        Ok(())
    }
}

impl<'a> Matrix<'a> {
    pub(super) fn pack(raw: &'a [u8], q: QType, k: usize, o: usize) -> R<Self> {
        if k == 0
            || o == 0
            || !k.is_multiple_of(256)
            || !o.is_multiple_of(64)
            || raw.len() != q.row_bytes(k) * o
        {
            return Err("incomplete matrix or invalid tile alignment".into());
        }
        let mut packed = vec![0; raw.len()];
        cpu::repack(q, raw, &mut packed, o, k);
        Ok(Self {
            raw,
            packed,
            q,
            k,
            o,
        })
    }
    pub(super) fn project(&self, p: &Pool, x: &[f32], y: &mut [f32]) {
        let Self { q, k, o, .. } = *self;
        let m = x.len() / k;
        assert!(
            matches!(m, 8 | 16 | 32)
                && x.len() == m * k
                && y.len() == m * o
                && o % 64 == 0
                && matches!(p.nthreads(), 6 | 8)
        );
        let bytes = q.act().bytes(k);
        let mut a = vec![0; m * bytes];
        for (src, dst) in x.chunks_exact(4 * k).zip(a.chunks_exact_mut(4 * bytes)) {
            // SAFETY: one complete group of four rows, K divisible by 256.
            unsafe { cpu::quantize_mat4_raw(q.act(), src.as_ptr(), dst.as_mut_ptr(), k) }
        }
        let addr = y.as_mut_ptr().expose_provenance();
        p.run(|c| {
            let boundary = |i| (o / 8 * i / c.nthreads) * 8;
            let col = boundary(c.tid);
            let n = boundary(c.tid + 1) - col;
            // SAFETY: disjoint column ranges of n (multiple of 8), full
            // packed weights and m quantized rows. Pool joins before y is read.
            unsafe {
                cpu::gemm_tile_raw(
                    q,
                    k,
                    std::ptr::with_exposed_provenance_mut::<f32>(addr).add(col),
                    o,
                    self.packed.as_ptr().add(q.group_offset(col, k)),
                    a.as_ptr(),
                    m,
                    n,
                )
            }
        });
    }
}
pub(super) fn top(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold(0, |best, (i, &v)| if v > row[best] { i } else { best })
}

pub(super) fn act(ctx: &NpuCtx, x: &[f32], k: usize) -> R<NpuAct> {
    assert!(k > 0 && x.len().is_multiple_of(k));
    let a = ctx.act(0, 0, x.len() / k, k, k)?;
    for (i, row) in x.chunks_exact(k).enumerate() {
        // SAFETY: exclusive use of buffer zero until synchronous dispatch.
        unsafe { a.put(i, 0, row) }
    }
    Ok(a)
}

pub(super) fn read(out: NpuOut, y: &mut [f32]) {
    assert!(y.len().is_multiple_of(out.lay.o) && y.len() / out.lay.o <= out.lay.t_pad);
    for (i, row) in y.chunks_exact_mut(out.lay.o).enumerate() {
        // SAFETY: dispatch has returned and no other caller uses this context.
        unsafe { out.row(i, 0, row) }
    }
}
