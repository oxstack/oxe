//! Exercise the portable reference even when the Metal crate is cfg-disabled.
#![cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[path = "../src/nax_direct.rs"]
pub mod nax_direct;
