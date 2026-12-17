use oxw::{compile, inspect, Result};
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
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
            "oxw inspect FILE | oxw compile TARGET INPUT.gguf OUTPUT.oxw (keep inputs immutable)"
                .into(),
        ),
    }
}
