#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("expected MiniCPM5 GGUF")?;
    #[cfg(feature = "mini-gemv")]
    if args.len() == 0 {
        return oxe_metal::moe::probe_linear(path.as_ref());
    }
    let mut number = || {
        args.next()
            .and_then(|s| s.to_str()?.parse::<usize>().ok())
            .ok_or("expected layer and rows")
    };
    oxe_metal::moe::probe(path.as_ref(), number()?, number()?)
}
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {}
