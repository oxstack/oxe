#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), String> {
    let path = std::env::args_os().nth(1).ok_or("expected Nanbeige GGUF")?;
    if let Some(draft) = std::env::args_os().nth(2) {
        if draft == "wide" {
            let file = std::env::args_os().nth(3).ok_or("expected prompt IDs")?;
            return oxe_metal::wide_verify(path.as_ref(), &read_ids(file)?);
        }
        use oxe_metal::Mode;
        let mode = match std::env::args_os().nth(3) {
            Some(flag) if flag == "cpu-prefill" => Mode::CpuPrefill,
            None => Mode::CpuPrefill,
            Some(flag) if flag == "gpu-integer" => Mode::Integer,
            Some(flag) if flag == "gpu-prefill" => Mode::Fp16Prefill,
            Some(flag) if flag == "gpu-matrix" => Mode::Fp16,
            Some(flag) if flag == "gpu-bf16" => Mode::Bf16,
            Some(flag) if flag == "overlap" => Mode::Overlap,
            _ => return Err(
                "expected cpu-prefill, gpu-integer, gpu-prefill, gpu-matrix, gpu-bf16 or overlap"
                    .into(),
            ),
        };
        if let Some(file) = std::env::args_os().nth(4) {
            let ids = read_ids(file)?;
            return oxe_metal::speculative_prompt(path.as_ref(), draft.as_ref(), mode, Some(&ids));
        }
        return oxe_metal::speculative(path.as_ref(), draft.as_ref(), mode);
    }
    oxe_metal::qualify(path.as_ref())
}
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("requires Apple Silicon")
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn read_ids(file: std::ffi::OsString) -> Result<Vec<u32>, String> {
    use std::io::Read;
    let mut text = String::new();
    std::fs::File::open(file)
        .and_then(|f| f.take(65537).read_to_string(&mut text))
        .map_err(|e| e.to_string())?;
    if text.len() > 65536 {
        return Err("prompt ID file exceeds 64 KiB".into());
    }
    let ids = text
        .split_whitespace()
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    Ok(ids)
}
