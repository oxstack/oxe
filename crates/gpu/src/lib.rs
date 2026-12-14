//! Vulkan compute backends.
#[cfg(any(feature = "suffix", feature = "hyperdrive", feature = "image"))]
mod legacy;
#[cfg(any(feature = "suffix", feature = "hyperdrive", feature = "image"))]
pub use legacy::*;
#[cfg(feature = "jit")]
pub mod resident;
#[cfg(feature = "jit")]
mod spirv_jit;
