//! Scoped, borrowed Metal views with per-matrix no-copy registrations.
pub(crate) mod dsa;
pub(crate) mod spectral;
pub(crate) mod stage;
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
    auxiliary: usize,
}

#[derive(Default)]
pub(crate) struct Registration(OnceLock<Mapping>, OnceLock<Mapping>, bool);
impl Registration {
    pub(crate) fn prepare_w2(&mut self, data: &[u8], bf16: bool) {
        self.2 = finite_weights(data, bf16);
    }

    pub(crate) fn sparse_w2(&self) -> bool {
        self.2
    }

    fn map(slot: &OnceLock<Mapping>, data: &[u8]) -> usize {
        // SAFETY: resident owners drop the registration before releasing
        // or replacing the mapping. The GPU reads only during a joined run.
        slot.get_or_init(|| Mapping(unsafe { nemo_metal_map(data.as_ptr(), data.len()) }))
            .0
    }
}
#[repr(C)]
struct Run {
    op: u32,
    shape: [u32; 4],
    images: *const Image,
    x: *const c_void,
    nx: usize,
    y: *mut c_void,
    ny: usize,
    aux: *const c_void,
    na: usize,
    ids: *mut u32,
    sparse: u32,
    rank: u32,
    trace: *mut f32,
}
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
    fn nemo_metal_init(verbose: bool, trellis: bool, sparse_w2: bool, spectral: bool) -> bool;
    fn nemo_metal_submit(runs: *const Run, count: usize) -> *mut c_void;
    fn nemo_metal_complete(
        ticket: *mut c_void,
        runs: *const Run,
        count: usize,
        interval: *mut f64,
    ) -> bool;
    fn nemo_metal_run(runs: *const Run, count: usize) -> bool;
}

struct MetalBackend {
    zip: bool,
    experimental: bool,
    sparse_w2: bool,
    trellis: bool,
}
fn backend() -> Option<&'static MetalBackend> {
    static CACHE: OnceLock<Option<MetalBackend>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let mode = std::env::var("OXE_NEMO_METAL")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if !matches!(mode.as_str(), "auto" | "on" | "experimental") {
                return None;
            }
            let trellis = std::env::var("OXE_NEMO_METAL_STQ").as_deref() == Ok("1");
            let sparse_w2 = std::env::var("OXE_NEMO_METAL_SPARSE_W2").as_deref() == Ok("1");
            // SAFETY: OnceLock publishes the immutable pipeline set after successful init.
            unsafe {
                nemo_metal_init(
                    mode == "on",
                    trellis || cfg!(test),
                    sparse_w2 || cfg!(test),
                    spectral::rank().is_some() || cfg!(test),
                )
            }
            .then(|| MetalBackend {
                trellis,
                experimental: mode == "experimental",
                sparse_w2,
                zip: std::env::var("OXE_NEMO_METAL_OXMX4Z").as_deref() == Ok("1"),
            })
        })
        .as_ref()
}
pub(crate) fn enabled() -> bool {
    backend().is_some()
}
pub(crate) fn experimental() -> bool {
    backend().is_some_and(|b| b.experimental)
}
pub(crate) fn compressed() -> bool {
    backend().is_some_and(|b| b.zip)
}

#[derive(Clone, Copy)]
pub(crate) enum Expert<'a> {
    #[cfg(test)]
    Raw(&'a [u8]),
    Resident(&'a [u8], &'a Registration),
    RowMajor(&'a [u8]),
    Zip(&'a Record),
}
impl Expert<'_> {
    fn image(self, d: usize, h: usize, weight: f32) -> Option<Image> {
        let (data, index) = match self {
            #[cfg(test)]
            Self::Raw(v) if v.len() == d * h / 32 * 34 => (v, ptr::null()),
            Self::Resident(v, _) | Self::RowMajor(v) if v.len() == d * h / 32 * 34 => {
                (v, ptr::null())
            }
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
            mapping: match self {
                Self::Zip(r) => Registration::map(&r.registration.0, data),
                Self::Resident(_, reg) => Registration::map(&reg.0, data),
                _ => 0,
            },
            auxiliary: match self {
                Self::Zip(r) => {
                    Registration::map(&r.registration.1, bytemuck::cast_slice(r.indexed()?.1))
                }
                _ => 0,
            },
            row_major: matches!(self, Self::RowMajor(_)).into(),
        })
    }
}

fn batch(out: Row, width: usize) -> Batch {
    out.chunks_exact(width).map(<[f32]>::to_vec).collect()
}

pub(crate) fn moe(experts: &[Expert<'_>], weights: &[f32], x: &[Row], h: usize) -> Option<Batch> {
    moe_sweep(&[Layer {
        experts,
        weights,
        x,
        h,
    }])?
    .pop()
}

#[derive(Clone, Copy)]
pub(crate) struct Layer<'a> {
    pub experts: &'a [Expert<'a>],
    pub weights: &'a [f32],
    pub x: &'a [Row],
    pub h: usize,
}

// All inputs must be available before submission. Autoregressive graph
// layers with intervening CPU dependencies still use the single-layer call.
pub(crate) fn moe_sweep(layers: &[Layer<'_>]) -> Option<Vec<Batch>> {
    scoped_sweep(layers, None)
}

pub(crate) fn scoped_sweep(
    layers: &[Layer<'_>],
    overlap: Option<&mut dyn FnMut()>,
) -> Option<Vec<Batch>> {
    sweep(layers, overlap, None)
}

pub(crate) fn sweep(
    layers: &[Layer<'_>],
    overlap: Option<&mut dyn FnMut()>,
    shared: Option<(&stage::Projection<'_>, &mut Batch)>,
) -> Option<Vec<Batch>> {
    dispatch_shared(layers, overlap, shared, backend()?.sparse_w2, None, None)
}

pub(super) fn single(
    layer: Layer<'_>,
    overlap: Option<&mut dyn FnMut()>,
    shared: Option<(&stage::Projection<'_>, &mut Batch)>,
    screen: Option<&spectral::Screen>,
) -> Option<Batch> {
    dispatch_shared(
        &[layer],
        overlap,
        shared,
        backend()?.sparse_w2,
        screen,
        None,
    )?
    .pop()
}

#[cfg(test)]
fn dispatch(
    layers: &[Layer<'_>],
    overlap: Option<&mut dyn FnMut()>,
    sparse: bool,
    screen: Option<&spectral::Screen>,
    trace: Option<&mut [f32]>,
) -> Option<Vec<Batch>> {
    dispatch_shared(layers, overlap, None, sparse, screen, trace)
}

fn dispatch_shared(
    layers: &[Layer<'_>],
    overlap: Option<&mut dyn FnMut()>,
    shared: Option<(&stage::Projection<'_>, &mut Batch)>,
    sparse: bool,
    screen: Option<&spectral::Screen>,
    mut trace: Option<&mut [f32]>,
) -> Option<Vec<Batch>> {
    backend()?;
    if layers.len() != 1 && (screen.is_some() || trace.is_some()) {
        return None;
    }
    if !(1..=28).contains(&layers.len()) {
        return None;
    }
    let mut storage = Vec::with_capacity(layers.len());
    let mut runs = Vec::with_capacity(layers.len());
    for &Layer {
        experts,
        weights,
        x,
        h,
    } in layers
    {
        let m = x.len();
        let d = x.first()?.len();
        if m > 32
            || !(matches!((d, h), (32, 32) | (768, 4096)) || cfg!(test) && (d, h) == (1024, 4096))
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
        let mut images: Vec<_> = experts
            .iter()
            .zip(weights)
            .map(|(e, &w)| e.image(d, h, w))
            .collect::<Option<_>>()?;
        let zip = images.iter().any(|i| !i.index.is_null());
        if zip && !compressed() {
            return None;
        }
        let shape = [d as u32, h as u32, k as u32, m as u32];
        let sparse = sparse
            && zip
            && experts
                .iter()
                .all(|e| !matches!(e, Expert::Zip(r) if !r.finite_down));
        let (rank, aux, na) = if let Some(screen) = screen {
            if zip || (m, d, h) != (1, 768, 4096) {
                return None;
            }
            screen.bind(&mut images)?
        } else {
            (0, TABLE.as_ptr().cast(), 512)
        };
        let trace_ptr = match trace.as_deref_mut() {
            Some(t) if !zip && t.len() == m * k * h => t.as_mut_ptr(),
            Some(_) => return None,
            None => ptr::null_mut(),
        };
        let input = x.concat();
        let mut out = vec![0f32; m * d];
        runs.push(Run {
            op: zip.into(),
            shape,
            images: images.as_ptr(),
            x: input.as_ptr().cast(),
            nx: input.len() * 4,
            y: out.as_mut_ptr().cast(),
            ny: out.len() * 4,
            aux,
            na,
            sparse: sparse.into(),
            rank,
            trace: trace_ptr,
            ids: ptr::null_mut(),
        });
        storage.push((images, input, out, d));
    }
    // A serial command buffer can also carry the independent shared
    // projection. Its row pointers and registration live through the join.
    let destinations: Vec<*mut f32>;
    if let Some((projection, out)) = shared {
        if layers.len() != 1 || overlap.is_some() {
            return None;
        }
        *out = projection.output();
        destinations = out.iter_mut().map(Vec::as_mut_ptr).collect();
        runs.push(projection.run(destinations.as_ptr().cast_mut().cast()));
    }
    // SAFETY: validated each shape and kept all backing allocations alive
    // through the synchronized submission, with distinct writable outputs.
    let ok = if let Some(work) = overlap {
        // Private guard cannot escape this scope. Join even on panic, before
        // storage, runs, or the caller's borrowed expert images can drop.
        struct Join<'a>(
            ptr::NonNull<c_void>,
            &'a [Run],
            &'a mut bool,
            Option<&'a mut [f64; 3]>,
        );
        impl Drop for Join<'_> {
            fn drop(&mut self) {
                let times = self.3.as_mut().map_or(ptr::null_mut(), |p| p.as_mut_ptr());
                // SAFETY: unique ticket, still-live runs and optional three timing values.
                *self.2 = unsafe {
                    nemo_metal_complete(self.0.as_ptr(), self.1.as_ptr(), self.1.len(), times)
                };
            }
        }
        #[cfg(test)]
        let before = tests::uptime();
        // SAFETY: all validated buffers remain borrowed until guard drop.
        let ticket = ptr::NonNull::new(unsafe { nemo_metal_submit(runs.as_ptr(), runs.len()) })?;
        let mut completed = false;
        #[cfg(test)]
        let mut gpu = [0.; 3];
        #[cfg(test)]
        let times = Some(&mut gpu);
        #[cfg(not(test))]
        let times = None;
        let guard = Join(ticket, &runs, &mut completed, times);
        #[cfg(test)]
        let start = tests::uptime();
        work();
        #[cfg(test)]
        let end = tests::uptime();
        drop(guard);
        #[cfg(test)]
        tests::record_overlap(before, start, end, gpu);
        completed
    } else {
        // SAFETY: same lifetimes, with the join inside the native call.
        unsafe { nemo_metal_run(runs.as_ptr(), runs.len()) }
    };
    if !ok {
        return None;
    }
    #[cfg(test)]
    DISPATCHES.fetch_add(runs.len(), std::sync::atomic::Ordering::Relaxed);
    storage
        .into_iter()
        .map(|(_, _, out, d)| out.iter().all(|v| v.is_finite()).then(|| batch(out, d)))
        .collect()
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
    project(registration, w, x, cols, rows, false)
}

fn finite_weights(data: &[u8], bf16: bool) -> bool {
    let exponent = if bf16 { 0x7f80 } else { 0x7c00 };
    data.as_chunks::<2>()
        .0
        .iter()
        .all(|&bytes| u16::from_le_bytes(bytes) & exponent != exponent)
}

pub(crate) fn project(
    registration: &Registration,
    w: Dense<'_>,
    x: &q8::Shared<'_>,
    cols: usize,
    rows: usize,
    sparse: bool,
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
    let kind = if sparse && kind < 2 && m == 1 && registration.sparse_w2() {
        kind + 4
    } else {
        kind
    };
    let shape = [cols as u32, rows as u32, kind, m as u32];
    let image = Image {
        data: data.as_ptr(),
        bytes: data.len(),
        index: ptr::null(),
        weight: 1.,
        row_major: 0,
        mapping: Registration::map(&registration.0, data),
        auxiliary: if kind == 2 {
            Registration::map(&registration.1, bytemuck::cast_slice(aux))
        } else {
            0
        },
    };
    let mut out = vec![vec![0f32; rows]; m];
    let mut destinations: Vec<_> = out.iter_mut().map(Vec::as_mut_ptr).collect();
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
    // repr(C), 32 signed bytes and one float. The destination array has m distinct
    // live row pointers of rows floats each. The optional ID array has m slots.
    let ok = unsafe {
        nemo_metal_run(
            &Run {
                op: 3,
                shape,
                images: &image,
                x: input,
                nx,
                y: destinations.as_mut_ptr().cast(),
                ny: m * rows * 4,
                aux: aux.as_ptr().cast(),
                na: std::mem::size_of_val(aux),
                ids: winners,
                sparse: 0,
                rank: 0,
                trace: ptr::null_mut(),
            },
            1,
        )
    };
    // Avoid an extra full-vocabulary copy. A non-short-circuit reduction
    // lets LLVM check several FP32 values at once.
    (ok && out
        .iter()
        .all(|row| row.iter().fold(true, |valid, v| valid & v.is_finite())))
    .then_some((out, ids))
}

pub(crate) fn trellis_enabled() -> bool {
    backend().is_some_and(|b| b.trellis)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StqJob {
    offset: usize,
    input: *const [i8; 32],
    factors: *const f32,
    output: *mut f32,
    rate: u32,
    m: u32,
    levels: [i8; 16],
    zeros: *mut u64,
}
unsafe extern "C" {
    fn nemo_metal_stq_scratch() -> usize;
    fn nemo_metal_stq(
        handle: usize,
        scratch: usize,
        arena: *const u8,
        length: usize,
        jobs: *const StqJob,
        count: u32,
        cols: u32,
        sparse: bool,
    ) -> bool;
}

pub(crate) struct StqPanel<'a> {
    pub offset: usize,
    pub input: &'a [[i8; 32]],
    pub factors: &'a [f32],
    pub output: &'a mut [f32],
    pub rate: crate::stq::Rate,
    pub m: usize,
    pub zeros: &'a mut u64,
}

#[derive(Default)]
pub(crate) struct StqBuffers {
    weights: OnceLock<Mapping>,
    scratch: Option<Mapping>,
}

pub(crate) fn stq<'a>(
    buffers: &mut StqBuffers,
    arena: &[u8],
    panels: impl ExactSizeIterator<Item = StqPanel<'a>>,
    cols: usize,
    sparse: bool,
) -> bool {
    if !enabled()
        || !(1..=80).contains(&panels.len())
        || !matches!(cols, 768 | 4096)
        || sparse && cols != 768
    {
        return false;
    }
    let rows = if sparse || cols == 4096 { 768 } else { 4096 };
    let count = panels.len();
    let mut jobs = vec![StqJob::default(); count];
    for (job, p) in jobs.iter_mut().zip(panels) {
        if !(1..=8).contains(&p.m)
            || count * p.m > 80
            || !p.offset.is_multiple_of(8)
            || arena.len().saturating_sub(p.offset)
                < 2 * NANO.latent * NANO.hidden / 512 * p.rate.tile()
            || p.input.len() < p.m * cols / 32
            || p.factors.len() < p.m * cols / 32
            || p.output.len() < p.m * rows
        {
            return false;
        }
        *job = StqJob {
            offset: p.offset,
            input: p.input.as_ptr(),
            factors: p.factors.as_ptr(),
            output: p.output.as_mut_ptr(),
            rate: p.rate as u32,
            m: p.m as u32,
            levels: p.rate.levels(),
            zeros: p.zeros,
        };
    }
    let handle = Registration::map(&buffers.weights, arena);
    if handle == 0 {
        return false;
    }
    let scratch = match &buffers.scratch {
        Some(mapping) => mapping.0,
        None => {
            // SAFETY: one fixed-size retained allocation per registered ring.
            let handle = unsafe { nemo_metal_stq_scratch() };
            if handle == 0 {
                return false;
            }
            buffers.scratch = Some(Mapping(handle));
            handle
        }
    };
    // SAFETY: checked complete records and panel spans above. Exclusive output
    // borrows and all shared inputs remain live until the joined command returns.
    let ok = unsafe {
        nemo_metal_stq(
            handle,
            scratch,
            arena.as_ptr(),
            arena.len(),
            jobs.as_ptr(),
            count as u32,
            cols as u32,
            sparse,
        )
    };
    #[cfg(test)]
    if ok {
        STQ_DISPATCHES.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
    }
    ok
}

#[cfg(test)]
pub(crate) static DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
pub(crate) fn gdp_wy(
    state: &mut [f32],
    out: &mut [f32],
    mixed: &[f32],
    alpha: &Batch,
    beta: &Batch,
) -> bool {
    gdp_scan(state, out, mixed, alpha, beta, false, None, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gdp_scan(
    state: &mut [f32],
    out: &mut [f32],
    mixed: &[f32],
    alpha: &Batch,
    beta: &Batch,
    recurrent: bool,
    prefix: Option<&mut [f32]>,
    timing: Option<&mut [f64; 3]>,
) -> bool {
    if alpha.len() != beta.len() {
        return false;
    }
    gdp_rows(
        state,
        out,
        mixed,
        alpha.iter().zip(beta),
        recurrent,
        prefix,
        timing,
    )
}

pub(crate) fn gdp_rows<'a>(
    state: &mut [f32],
    out: &mut [f32],
    mixed: &[f32],
    gates: impl ExactSizeIterator<Item = (&'a Row, &'a Row)>,
    recurrent: bool,
    prefix: Option<&mut [f32]>,
    timing: Option<&mut [f64; 3]>,
) -> bool {
    let t = gates.len();
    if !(1..=4096).contains(&t)
        || recurrent && t > 256
        || prefix
            .as_ref()
            .is_some_and(|p| !recurrent || p.len() != state.len())
        || mixed.len() != t * 16896
        || state.len() != 24 * 128 * 64
        || out.len() != t * 24 * 64
        || !enabled()
    {
        return false;
    }
    let mut ab = Vec::with_capacity(t * 96);
    for (a, b) in gates.take(t) {
        if a.len() != 24 || b.len() != 72 {
            return false;
        }
        ab.extend_from_slice(a);
        ab.extend_from_slice(b);
    }
    // The iterator's size hint alone cannot justify an FFI read.
    if ab.len() != t * 96 {
        return false;
    }
    unsafe extern "C" {
        fn nemo_metal_gdp(
            x: *const f32,
            ab: *const f32,
            state: *mut f32,
            out: *mut f32,
            t: u32,
            recurrent: bool,
            prefix: *mut f32,
            timing: *mut f64,
        ) -> bool;
    }
    // SAFETY: fixed Nano spans checked above, t <= 4096, exclusive outputs,
    // and all Metal work completes before returning to the caller.
    unsafe {
        nemo_metal_gdp(
            mixed.as_ptr(),
            ab.as_ptr(),
            state.as_mut_ptr(),
            out.as_mut_ptr(),
            t as u32,
            recurrent,
            prefix.map_or(ptr::null_mut(), |p| p.as_mut_ptr()),
            timing.map_or(ptr::null_mut(), |v| v.as_mut_ptr()),
        )
    }
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
pub(crate) static STQ_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Explicit projection using a verified, page-padded OXF-3 mapping.
#[cfg(target_arch = "aarch64")]
pub fn oxf3_mxfp4(
    mapping: &[u8],
    file_len: usize,
    digest: [u8; 32],
    x: &[f32],
) -> Result<Vec<f32>, String> {
    oxw::metal::project(
        mapping,
        file_len,
        digest,
        oxw::oxf3::Layout::Mxfp4PlusEmax,
        x,
    )
    .map_err(|e| e.to_string())
}

/// Explicit batched projection. M >= 8 selects rounded FP16 operands.
#[cfg(target_arch = "aarch64")]
pub fn oxf3_mxfp4_batch(
    mapping: &[u8],
    file_len: usize,
    digest: [u8; 32],
    x: &[f32],
    m: usize,
) -> Result<Vec<f32>, String> {
    oxw::metal::project_rows(
        mapping,
        file_len,
        digest,
        oxw::oxf3::Layout::Mxfp4PlusEmax,
        x,
        m,
    )
    .map_err(|e| e.to_string())
}
