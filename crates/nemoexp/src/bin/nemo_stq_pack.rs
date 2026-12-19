use nemoexp::stq::{convert, Rate, Target};
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 4 {
        return Err("usage: nemo_stq_pack CHECKPOINT OUTPUT 2|2.25|2.5|mixed-2.5|3".into());
    }
    let target = match args[3].to_str() {
        Some("2" | "2.0") => Target::Uniform(Rate::Two),
        Some("2.25") => Target::MixedQuarter,
        Some("2.5") => Target::Uniform(Rate::TwoAndHalf),
        Some("mixed-2.5") => Target::MixedHalf,
        Some("3" | "3.0") => Target::Uniform(Rate::Three),
        _ => return Err("unsupported rate".into()),
    };
    convert(args[1].as_ref(), args[2].as_ref(), target)
}
