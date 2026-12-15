//! Explicit hardware benchmark. Never fall back to emulation on a device error.
#[cfg(target_os = "linux")]
mod bench;

#[cfg(target_os = "linux")]
fn main() -> std::io::Result<()> {
    bench::run()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    panic!("requires Linux ANE DRM")
}
