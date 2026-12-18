#[cfg(target_os = "linux")]
mod affinity;
mod cache;
pub mod descriptor;
mod engine;
pub mod fp8_e4m3;
pub mod gdp_ref;
mod graph;
pub mod mxfp4;
mod pack_cache;
mod q4;
mod q8;
mod rotation;
mod spin;
mod stats;
mod weights;
#[cfg(feature = "testkit")]
pub use engine::mini::mini_engine;
pub use engine::{Engine, NemoSession, NemoShared, Snapshot};
pub use weights::{inspect, inspect_with_env, is_directory, KV_BYTES, RESERVE};

type Result<T> = std::result::Result<T, String>;
type Row = Vec<f32>;
type Batch = Vec<Row>;

#[derive(Clone, Copy)]
struct Shape {
    d: usize,
    vocab: usize,
    heads: usize,
    dk: usize,
    dv: usize,
    q: usize,
    att: usize,
    idx: usize,
    ih: usize,
    top: usize,
    latent: usize,
    hidden: usize,
    dense: usize,
    experts: usize,
}
const NANO: Shape = Shape {
    d: 3072,
    vocab: 262144,
    heads: 24,
    dk: 128,
    dv: 64,
    q: 16,
    att: 256,
    idx: 128,
    ih: 4,
    top: 2048,
    latent: 768,
    hidden: 4096,
    dense: 12288,
    experts: 512,
};

// Advise only complete OS pages owned by this allocation. Keeping the
// whole page-aligned interior lets adjacent anonymous slots coalesce.
fn advise_hugepage<T>(_data: &mut [T]) {
    #[cfg(target_os = "linux")]
    {
        let bytes = std::mem::size_of_val(_data);
        if bytes < 2 << 20 {
            return;
        }
        // SAFETY: sysconf has no pointer arguments.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        if !page.is_power_of_two() {
            return;
        }
        let ptr = _data.as_mut_ptr().cast::<u8>();
        let skip = ptr.align_offset(page);
        let len = bytes.saturating_sub(skip) / page * page;
        if len != 0 {
            // SAFETY: start and end are page aligned and inside the
            // exclusive slice. MADV_HUGEPAGE leaves its contents intact.
            unsafe {
                libc::madvise(ptr.add(skip).cast(), len, libc::MADV_HUGEPAGE);
            }
        }
    }
}
