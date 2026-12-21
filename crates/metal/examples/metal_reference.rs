// Export aligned logits and continuation IDs for independent teacher forcing.
// The private FP32 engine streams original GGUF rows and uses FP32 shadow KV.
#[cfg(all(
    target_os = "macos",
    target_arch = "aarch64",
    feature = "f32-reference"
))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use model::engine::{Engine, EngineConfig, EngineOptions, KvType};
    use std::{
        fs::File,
        io::{BufWriter, Read, Write},
        path::PathBuf,
        time::Duration,
    };
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let path = args.next().ok_or("expected GGUF")?;
    let mut text = String::new();
    File::open(args.next().ok_or("expected rendered IDs")?)?
        .take(65537)
        .read_to_string(&mut text)?;
    let dir = args.next().ok_or("expected empty output directory")?;
    if text.len() > 65536 {
        return Err("ID file too large".into());
    }
    let tokens = text
        .split_whitespace()
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    if !(128..=4032).contains(&tokens.len()) {
        return Err("expected 128..4032 IDs".into());
    }
    let pool = sched::Pool::new(&[7, 6, 5, 4, 3, 2, 1, 0], Duration::from_micros(50))?;
    let m = model::load::open(&path, 8, 4096, &Default::default())?;
    if tokens.iter().any(|&t| t as usize >= m.plan.desc.n_vocab) {
        return Err("token outside vocabulary".into());
    }
    std::fs::create_dir(&dir)?;
    let engine = |kv_type| {
        Engine::with_options(
            &m.plan,
            &m.ws,
            EngineConfig {
                n_ctx: 4096,
                logits: true,
                trace: false,
                profile: false,
            },
            EngineOptions {
                kv_type,
                ..Default::default()
            },
        )
    };
    let mut gpu = engine(None)?;
    oxe_metal::moe::attach(&mut gpu)?;
    let mut id = oxe_metal::resident_prompt(&mut gpu, &tokens).ok_or("Metal unavailable")?;
    let mut ids = Vec::with_capacity(64);
    let mut trace = BufWriter::new(File::create(dir.join("tokens"))?);
    for t in &tokens {
        write!(trace, "{t} ")?;
    }
    let save = |file: &mut BufWriter<File>, row: &[f32]| -> std::io::Result<()> {
        for x in row {
            file.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    };
    let mut metal = BufWriter::new(File::create(dir.join("metal"))?);
    for i in 0..64 {
        ids.push(id);
        write!(trace, "{id} ")?;
        save(&mut metal, gpu.logits())?;
        if i != 63 {
            id = gpu.step(&pool, id);
        }
    }
    trace.flush()?;
    metal.flush()?;
    drop(gpu);
    for name in ["cpu", "fp32"] {
        let mut e = engine((name == "fp32").then_some(KvType::F16))?;
        if name == "fp32" {
            e.enable_f32_reference(gguf::Gguf::open(&path)?, &m.ws.info.model_sha256)?;
        }
        let mut output = BufWriter::new(File::create(dir.join(name))?);
        e.prefill(&pool, &tokens, 4096).ok_or("prefill failed")?;
        for (i, &t) in ids.iter().enumerate() {
            save(&mut output, e.logits())?;
            if i != 63 {
                e.step(&pool, t);
            }
        }
        output.flush()?;
    }
    Ok(())
}
#[cfg(not(all(
    target_os = "macos",
    target_arch = "aarch64",
    feature = "f32-reference"
)))]
fn main() {
    eprintln!("requires Apple Silicon and --features f32-reference");
    std::process::exit(1);
}
