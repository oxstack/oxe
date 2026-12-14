#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), String> {
    let path = std::env::args_os().nth(1).ok_or("expected Nanbeige GGUF")?;
    if let Some(draft) = std::env::args_os().nth(2) {
        use oxe_metal::Mode;
        let mode = match std::env::args_os().nth(3) {
            None => Mode::CpuPrefill,
            Some(flag) if flag == "gpu-prefill" => Mode::Fp16Prefill,
            Some(flag) if flag == "gpu-matrix" => Mode::Fp16,
            Some(flag) if flag == "gpu-bf16" => Mode::Bf16,
            Some(flag) if flag == "overlap" => Mode::Overlap,
            _ => return Err("expected gpu-prefill, gpu-matrix, gpu-bf16 or overlap".into()),
        };
        return oxe_metal::speculative(path.as_ref(), draft.as_ref(), mode);
    }
    oxe_metal::qualify(path.as_ref())
}
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("requires Apple Silicon")
}
