use nemoexp::stq::{convert_format, convert_xray_budgeted, Format, Rate, Target};
use std::{ffi::OsString, path::Path};

fn main() -> Result<(), String> {
    run(std::env::args_os().collect(), convert_xray_budgeted)
}

fn run(
    mut args: Vec<OsString>,
    pack_profile: impl FnOnce(&Path, &Path, Format, &Path, Option<f64>) -> Result<(), String>,
) -> Result<(), String> {
    if args.get(1).is_some_and(|a| a == "--write-thin-bundle") {
        if args.len() != 4 {
            return Err("usage: nemo_stq_pack --write-thin-bundle CHECKPOINT OUT_DIR".into());
        }
        return nemoexp::write_thin_bundle(args[2].as_ref(), args[3].as_ref());
    }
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
    const USAGE: &str = "usage: nemo_stq_pack [--format stq1|stq2] CHECKPOINT OUTPUT (2|2.25|2.5|mixed-2.5|3 | --xray-profile PATH [--target-gb DECIMAL_GB])";
    let target = if let Some(i) = args.iter().position(|a| a == "--target-gb") {
        if !args.iter().any(|a| a == "--xray-profile") {
            return Err("--target-gb requires --xray-profile".into());
        }
        let gb = args
            .get(i + 1)
            .and_then(|a| a.to_str())
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.)
            .ok_or("--target-gb requires a positive finite number of decimal GB")?;
        args.drain(i..i + 2);
        Some(gb)
    } else {
        None
    };
    if let Some(i) = args.iter().position(|a| a == "--xray-profile") {
        if args.len() != 5 || i + 1 == args.len() {
            return Err(USAGE.into());
        }
        args.remove(i);
        let profile = args.remove(i);
        return pack_profile(
            args[1].as_ref(),
            args[2].as_ref(),
            format,
            profile.as_ref(),
            target,
        );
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
        |model, output, format, profile, target| {
            assert_eq!(target, None);
            assert_eq!(model, Path::new("model.gguf"));
            assert_eq!(output, Path::new("mixed.oxstq"));
            assert_eq!(format, Format::Stq2);
            assert_eq!(profile, Path::new("survey.json"));
            Ok(())
        },
    )
    .unwrap();
    run(
        args("pack model out --target-gb 31.25 --xray-profile p"),
        |_, _, _, _, target| {
            assert_eq!(target, Some(31.25));
            Ok(())
        },
    )
    .unwrap();
    for bad in [
        "pack model out 2 --target-gb 31",
        "pack model out --xray-profile p --target-gb",
        "pack model out --xray-profile p --target-gb NaN",
        "pack model out --xray-profile p --target-gb inf",
        "pack model out --xray-profile p --target-gb 0",
        "pack model out --xray-profile p --target-gb -1",
        "pack model out --xray-profile p --target-gb abc",
        "pack model out --xray-profile",
        "pack model out 2 --xray-profile p",
    ] {
        assert!(run(args(bad), |_, _, _, _, _| unreachable!()).is_err());
    }
}
