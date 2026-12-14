#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), String> {
    let path = std::env::args_os().nth(1).ok_or("expected Nanbeige GGUF")?;
    if let Some(draft) = std::env::args_os().nth(2) {
        let (gpu_prefill, overlap) = match std::env::args_os().nth(3) {
            None => (false, false),
            Some(flag) if flag == "gpu-prefill" => (true, false),
            Some(flag) if flag == "overlap" => (false, true),
            _ => return Err("expected gpu-prefill or overlap".into()),
        };
        return oxe_metal::speculative(path.as_ref(), draft.as_ref(), gpu_prefill, overlap);
    }
    oxe_metal::qualify(path.as_ref())
}
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("requires Apple Silicon")
}
