use oxw::{compile, inspect, Result};
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, flag, p, input, out] if cmd == "compile-fast-dense" && flag == "--profile" => {
            dense(input, out, p.parse()?)
        }
        [cmd, input, out] if cmd == "compile-fast-dense" => {
            dense(input, out, oxw::DensePrecisionProfile::Q4K)
        }
        [cmd, path] if cmd == "inspect" => {
            println!("class\tformat\tstored_bytes\tlogical_GGUF_bytes/token\tpayload_bytes/token");
            // SAFETY: CLI requires immutable input files for the duration of the command.
            for ((class, format), row) in unsafe { inspect(path.as_ref()) }? {
                println!(
                    "{class}\t{format}\t{}\t{}\t{}",
                    row.stored,
                    row.active
                        .map_or_else(|| "unknown".into(), |v| v.to_string()),
                    row.active_payload
                        .map_or_else(|| "unknown".into(), |v| v.to_string())
                );
            }
            Ok(())
        }
        [cmd, target, input, out] if cmd == "compile" => {
            compile(input.as_ref(), out.as_ref(), target)
        }
        _ => Err(
            "oxw compile-fast-dense [--profile q4k|q6k] INPUT.gguf NEW.oxw | oxw inspect FILE | oxw compile TARGET INPUT.gguf OUTPUT.oxw (keep inputs immutable)"
                .into(),
        ),
    }
}

fn dense(input: &str, out: &str, p: oxw::DensePrecisionProfile) -> Result<()> {
    let digest = oxw::dense::compile(input.as_ref(), out.as_ref(), p)?;
    for byte in digest {
        print!("{byte:02x}");
    }
    println!();
    Ok(())
}
