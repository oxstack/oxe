use nemoexp::stq::{convert_format, Format, Rate, Target};
fn main() -> Result<(), String> {
    let mut args: Vec<_> = std::env::args_os().collect();
    let format = if let Some(i) = args.iter().position(|a| a == "--format") {
        args.remove(i);
        if i >= args.len() {
            return Err("missing format".into());
        }
        match args.remove(i).to_str() {
            Some("stq1") => Format::Stq1,
            Some("stq2") => Format::Stq2,
            _ => return Err("unsupported format".into()),
        }
    } else {
        Format::Stq1
    };
    if args.len() != 4 {
        return Err(
            "usage: nemo_stq_pack [--format stq1|stq2] CHECKPOINT OUTPUT 2|2.25|2.5|mixed-2.5|3"
                .into(),
        );
    }
    let target = match args[3].to_str() {
        Some("2" | "2.0") => Target::Uniform(Rate::Two),
        Some("2.25") => Target::MixedQuarter,
        Some("2.5") => Target::Uniform(Rate::TwoAndHalf),
        Some("mixed-2.5") => Target::MixedHalf,
        Some("3" | "3.0") => Target::Uniform(Rate::Three),
        _ => return Err("unsupported rate".into()),
    };
    convert_format(args[1].as_ref(), args[2].as_ref(), target, format)
}
