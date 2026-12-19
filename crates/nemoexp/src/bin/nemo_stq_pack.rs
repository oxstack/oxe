use nemoexp::stq::{convert_format, convert_xray, Format, Rate, Target};
use std::{ffi::OsString, path::Path};

fn main() -> Result<(), String> {
    run(std::env::args_os().collect(), convert_xray)
}

fn run(
    mut args: Vec<OsString>,
    pack_profile: impl FnOnce(&Path, &Path, Format, &Path) -> Result<(), String>,
) -> Result<(), String> {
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
    const USAGE: &str = "usage: nemo_stq_pack [--format stq1|stq2] CHECKPOINT OUTPUT (2|2.25|2.5|mixed-2.5|3 | --xray-profile PATH)";
    if let Some(i) = args.iter().position(|a| a == "--xray-profile") {
        if args.len() != 5 || i + 1 == args.len() {
            return Err(USAGE.into());
        }
        args.remove(i);
        let profile = args.remove(i);
        return pack_profile(args[1].as_ref(), args[2].as_ref(), format, profile.as_ref());
    }
    if args.len() != 4 {
        return Err(USAGE.into());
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

#[test]
fn profile_replaces_rate() {
    let args = |input: &str| input.split_whitespace().map(OsString::from).collect();
    run(
        args("pack --format stq2 --xray-profile survey.json model.gguf mixed.oxstq"),
        |model, output, format, profile| {
            assert_eq!(model, Path::new("model.gguf"));
            assert_eq!(output, Path::new("mixed.oxstq"));
            assert_eq!(format, Format::Stq2);
            assert_eq!(profile, Path::new("survey.json"));
            Ok(())
        },
    )
    .unwrap();
    for bad in [
        "pack model out --xray-profile",
        "pack model out 2 --xray-profile p",
    ] {
        assert!(run(args(bad), |_, _, _, _| unreachable!()).is_err());
    }
}
