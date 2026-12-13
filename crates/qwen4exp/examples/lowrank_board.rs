fn main() -> Result<(), String> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("expected a sidecar path")?;
    println!(
        "{}",
        qwen4exp::lowrank_experts::qualify(std::path::Path::new(&path))?
    );
    Ok(())
}
