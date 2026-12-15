#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("expected target GGUF")?;
    let text = std::fs::read_to_string(args.next().ok_or("expected token IDs file")?)
        .map_err(|e| e.to_string())?;
    let tokens = text
        .split_whitespace()
        .take(4097)
        .map(|s| s.parse::<u32>().map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    oxe_metal::audit_resident(path.as_ref(), &tokens)
}
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {}
