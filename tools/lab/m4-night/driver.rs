// Copy into crates/server/examples/night.rs in the disposable build.
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let ids: Vec<i32> = std::fs::read_to_string(&args[2])
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let mut engine = server::qwen4_engine::Qwen4Engine::open_with_mtp(
        std::path::Path::new(&args[1]),
        8192,
        8,
        8,
        3,
        &[],
    )
    .unwrap();
    engine.night_probe(&ids, args.len() > 3);
}
