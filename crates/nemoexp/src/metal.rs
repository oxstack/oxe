//! Synchronous, borrowed Metal views with per-matrix no-copy registrations.
use crate::{
    oxmx4z::{Record, TABLE},
    q8, Batch, Row, NANO,
};
use std::{ffi::c_void, ptr, sync::OnceLock};

#[repr(C)]
struct Image {
    data: *const u8,
    bytes: usize,
    index: *const [u32; 4],
    weight: f32,
    mapping: usize,
    row_major: u32,
}

#[derive(Default)]
pub(crate) struct Registration(OnceLock<Mapping>);
struct Mapping(usize);
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the retained buffer is uniquely owned by this mapping.
        if self.0 != 0 {
            unsafe { nemo_metal_unmap(self.0) }
        }
    }
}
unsafe extern "C" {
    fn nemo_metal_map(ptr: *const u8, n: usize) -> usize;
    fn nemo_metal_unmap(handle: usize);
    fn nemo_metal_init(verbose: bool) -> bool;
    fn nemo_metal_run(
        op: u32,
        shape: *const u32,
        images: *const Image,
        x: *const c_void,
        nx: usize,
        y: *mut c_void,
        ny: usize,
        aux: *const c_void,
        na: usize,
        ids: *mut u32,
    ) -> bool;
}

struct MetalBackend {
    zip: bool,
}
fn backend() -> Option<&'static MetalBackend> {
    static CACHE: OnceLock<Option<MetalBackend>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let mode = std::env::var("OXE_NEMO_METAL")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if !matches!(mode.as_str(), "auto" | "on") {
                return None;
            }
            // SAFETY: OnceLock publishes the immutable pipeline set after successful init.
            unsafe { nemo_metal_init(mode == "on") }.then(|| MetalBackend {
                zip: std::env::var("OXE_NEMO_METAL_OXMX4Z").as_deref() == Ok("1"),
            })
        })
        .as_ref()
}
pub(crate) fn enabled() -> bool {
    backend().is_some()
}
pub(crate) fn compressed() -> bool {
    backend().is_some_and(|b| b.zip)
}

#[derive(Clone, Copy)]
pub(crate) enum Expert<'a> {
    Raw(&'a [u8]),
    RowMajor(&'a [u8]),
    Zip(&'a Record),
}
impl Expert<'_> {
    fn image(self, d: usize, h: usize, weight: f32) -> Option<Image> {
        let (data, index) = match self {
            Self::Raw(v) | Self::RowMajor(v) if v.len() == d * h / 32 * 34 => (v, ptr::null()),
            Self::Zip(r) if d == NANO.latent && h == NANO.hidden => {
                let (data, index) = r.indexed()?;
                if index.len() != 2 * h {
                    return None;
                }
                (data, index.as_ptr())
            }
            _ => return None,
        };
        Some(Image {
            data: data.as_ptr(),
            bytes: data.len(),
            index,
            weight,
            mapping: 0,
            row_major: matches!(self, Self::RowMajor(_)).into(),
        })
    }
}

fn batch(out: Row, width: usize) -> Batch {
    out.chunks_exact(width).map(<[f32]>::to_vec).collect()
}

pub(crate) fn moe(experts: &[Expert<'_>], weights: &[f32], x: &[Row], h: usize) -> Option<Batch> {
    backend()?;
    let m = x.len();
    let d = x.first()?.len();
    if m > 32
        || !matches!((d, h), (32, 32) | (768, 4096))
        || x.iter().any(|r| r.len() != d)
        || experts.len() != weights.len()
        || !experts.len().is_multiple_of(m)
    {
        return None;
    }
    let k = experts.len() / m;
    if !(1..=10).contains(&k) {
        return None;
    }
    let images: Vec<_> = experts
        .iter()
        .zip(weights)
        .map(|(e, &w)| e.image(d, h, w))
        .collect::<Option<_>>()?;
    let zip = images.iter().any(|i| !i.index.is_null());
    if zip && !compressed() {
        return None;
    }
    let shape = [d as u32, h as u32, k as u32, m as u32];
    let input = x.concat();
    let mut out = vec![0f32; m * d];
    // SAFETY: exact image extents or private indexed records, m*k descriptors,
    // m*d inputs/outputs. The encoder joins before returning any borrowed memory.
    let ok = unsafe {
        nemo_metal_run(
            zip.into(),
            shape.as_ptr(),
            images.as_ptr(),
            input.as_ptr().cast(),
            input.len() * 4,
            out.as_mut_ptr().cast(),
            out.len() * 4,
            TABLE.as_ptr().cast(),
            512,
            ptr::null_mut(),
        )
    };
    #[cfg(test)]
    if ok {
        DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    (ok && out.iter().all(|v| v.is_finite())).then(|| batch(out, d))
}

pub(crate) enum Dense<'a> {
    F16(&'a [u8]),
    Bf16(&'a [u8]),
    Q8(&'a q8::Packed),
    Q4(&'a [u8]),
}
pub(crate) fn dense(
    registration: &Registration,
    w: Dense<'_>,
    x: &q8::Shared<'_>,
    cols: usize,
    rows: usize,
) -> Option<(Batch, Vec<u32>)> {
    backend()?;
    let m = x.rows.len();
    if !(1..=32).contains(&m)
        || !(1..=NANO.vocab).contains(&rows)
        || !(1..=NANO.dense).contains(&cols)
        || !cols.is_multiple_of(32)
        || x.rows.iter().any(|r| r.len() != cols)
    {
        return None;
    }
    let blocks = rows * cols / 32;
    let mut aux: &[u16] = &[0];
    let flat;
    let (kind, data, input, nx) = match w {
        Dense::F16(v) | Dense::Bf16(v) => {
            flat = x.rows.concat();
            (
                u32::from(matches!(w, Dense::Bf16(_))),
                v.get(..blocks * 64)?,
                flat.as_ptr().cast(),
                flat.len() * 4,
            )
        }
        Dense::Q8(q) if rows.is_multiple_of(4) && q8::use_dotprod() => {
            aux = q.peaks.get(..blocks)?;
            (
                2,
                bytemuck::cast_slice(q.codes.get(..blocks)?),
                x.blocks().as_ptr().cast(),
                std::mem::size_of_val(x.blocks()),
            )
        }
        Dense::Q4(v) if rows.is_multiple_of(4) => (
            3,
            v.get(..blocks * 18)?,
            x.rotated().as_ptr().cast(),
            std::mem::size_of_val(x.rotated()),
        ),
        _ => return None,
    };
    if kind >= 2 && nx != m * cols / 32 * 36 {
        return None;
    }
    let shape = [cols as u32, rows as u32, kind, m as u32];
    let image = Image {
        data: data.as_ptr(),
        bytes: data.len(),
        index: ptr::null(),
        weight: 1.,
        row_major: 0,
        // SAFETY: registration belongs to the immutable matrix and is
        // released before its allocation. No access outside this call.
        mapping: registration
            .0
            .get_or_init(|| Mapping(unsafe { nemo_metal_map(data.as_ptr(), data.len()) }))
            .0,
    };
    let mut out = vec![0f32; m * rows];
    let mut ids = if rows == NANO.vocab {
        vec![0; m]
    } else {
        vec![]
    };
    let winners = if ids.is_empty() {
        ptr::null_mut()
    } else {
        ids.as_mut_ptr()
    };
    // SAFETY: complete rows and input blocks checked above. q8::Block is
    // repr(C), 32 signed bytes and one float. The optional ID array has m slots.
    let ok = unsafe {
        nemo_metal_run(
            3,
            shape.as_ptr(),
            &image,
            input,
            nx,
            out.as_mut_ptr().cast(),
            out.len() * 4,
            aux.as_ptr().cast(),
            std::mem::size_of_val(aux),
            winners,
        )
    };
    (ok && out.iter().all(|v| v.is_finite())).then(|| (batch(out, rows), ids))
}

#[cfg(test)]
pub(crate) static DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) mod tests;
