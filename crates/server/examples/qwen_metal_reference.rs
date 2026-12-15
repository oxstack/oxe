// Export 64 teacher-forced logits from the same engine and chunk schedule as
// the HTTP summary. Run the Metal producer before the CPU follower.
#[cfg(all(feature = "flash", target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use server::{engine::Engine, qwen4_engine::Qwen4Engine};
    use std::{
        fs::File,
        io::{BufWriter, Read, Write},
        path::PathBuf,
    };
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let path = args.next().ok_or("expected Qwen4 GGUF")?;
    let ids = args.next().ok_or("expected 5548 prompt IDs")?;
    let dir = args.next().ok_or("expected output directory")?;
    let parse = |p: PathBuf| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        let mut s = String::new();
        File::open(p)?.take(65537).read_to_string(&mut s)?;
        if s.len() > 65536 {
            return Err("ID file too long".into());
        }
        Ok(s.split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<_>, _>>()?)
    };
    let mut tokens = parse(ids)?;
    if tokens.len() != 5548 {
        return Err("wrong prompt length".into());
    }
    let metal = qwen4exp::qwen4_experts::metal_qwen_enabled();
    if metal {
        std::fs::create_dir(&dir)?;
    } else {
        let forced = parse(dir.join("tokens"))?;
        if forced.len() != 5612 || !forced.starts_with(&tokens) {
            return Err("unaligned continuation".into());
        }
        tokens = forced;
    }
    if tokens.iter().any(|&id| id >= 248320) {
        return Err("invalid token".into());
    }
    let mut engine = Qwen4Engine::open(&path, 16384, 8, 12)?;
    // Allow the normal background loader to populate the expert pool.
    // Reject any run without the complete prewarm log before prefill.
    std::thread::sleep(std::time::Duration::from_secs(12));
    eprintln!("starting teacher forcing");
    let mut out = BufWriter::new(File::create_new(dir.join(if metal {
        "metal"
    } else {
        "cpu"
    }))?);
    // Match the system anchor and assistant opener in the rendered summary.
    if tokens[13] != 248045 || tokens[5543] != 248045 {
        return Err("unexpected message boundaries".into());
    }
    let tail = if metal {
        0
    } else {
        engine.prefill_quiet(&tokens[..13])?;
        engine.prefill_quiet(&tokens[13..4109])?;
        engine.prefill_quiet(&tokens[4109..5543])?;
        5543
    };
    for i in 0..64 {
        let logits = if i == 0 {
            engine.prefill(&tokens[tail..5548])?
        } else {
            engine.decode(tokens[5548 + i - 1])?
        };
        if logits.len() != 248320 || !logits.iter().all(|x| x.is_finite()) {
            return Err("invalid logits".into());
        }
        if metal {
            let mut best = 0;
            for j in 1..logits.len() {
                if logits[j] > logits[best] {
                    best = j;
                }
            }
            tokens.push(best as u32);
        }
        for x in logits {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()?;
    if metal {
        let mut trace = BufWriter::new(File::create_new(dir.join("tokens"))?);
        for t in tokens {
            write!(trace, "{t} ")?;
        }
        trace.flush()?;
    }
    Ok(())
}

#[cfg(not(all(feature = "flash", target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("requires Apple Silicon and --features flash");
    std::process::exit(1);
}
