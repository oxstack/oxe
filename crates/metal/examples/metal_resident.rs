#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("expected target GGUF")?;
    use std::io::Read;
    let mut text = String::new();
    std::fs::File::open(args.next().ok_or("expected token IDs file")?)
        .and_then(|f| f.take(65537).read_to_string(&mut text))
        .map_err(|e| e.to_string())?;
    if text.len() > 65536 {
        return Err("token IDs file exceeds 64 KiB".into());
    }
    let integer = match args.next() {
        None => false,
        Some(flag) if flag == "--integer" => true,
        _ => return Err("expected --integer for the Nanbeige integer audit".into()),
    };
    let tokens = text
        .split_whitespace()
        .take(4097)
        .map(|s| s.parse::<u32>().map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    oxe_metal::audit_resident(path.as_ref(), &tokens, integer)
}
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {}
