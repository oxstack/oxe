use qwen4exp::stq::{pack_format, pack_profile, Format};

fn main() -> Result<(), String> {
    run(std::env::args_os().skip(1).collect(), pack_profile)
}

use std::{ffi::OsString, path::Path};
fn run(
    mut args: Vec<OsString>,
    pack: impl FnOnce(&Path, &Path, &Path, Option<f64>) -> Result<(), String>,
) -> Result<(), String> {
    let format = take_format(&mut args)?;
    const USAGE:&str="usage: qwen4-stq-pack [--format oxqstq1|oxqstq2] MODEL OUTPUT (2.0|2.25|2.5|3.0|3.5 | --target-bpw 3.0..3.5 | --xray-profile PATH [--target-gb DECIMAL_GB])";
    if let Some(i) = args.iter().position(|a| a == "--target-bpw") {
        if format != Format::V2 || args.len() != 4 || i + 1 >= args.len() {
            return Err(USAGE.into());
        }
        let target = args
            .remove(i + 1)
            .to_str()
            .and_then(|v| v.parse().ok())
            .ok_or(USAGE)?;
        args.remove(i);
        return qwen4exp::stq::pack_calibrated(args[0].as_ref(), args[1].as_ref(), target);
    }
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
        if format != Format::V2 {
            return Err("--xray-profile requires oxqstq2".into());
        }
        args.remove(i);
        if args.len() != 3
            || i >= args.len()
            || args.iter().any(|a| a.as_encoded_bytes().starts_with(b"--"))
        {
            return Err(USAGE.into());
        }
        let profile = args.remove(i);
        return pack(args[0].as_ref(), args[1].as_ref(), profile.as_ref(), target);
    }
    let [model, output, rate] = args.as_slice() else {
        return Err(USAGE.into());
    };
    pack_format(
        model.as_ref(),
        output.as_ref(),
        rate.to_str().ok_or("invalid rate")?,
        format,
    )
}

fn take_format(args: &mut Vec<std::ffi::OsString>) -> Result<Format, String> {
    Ok(if let Some(i) = args.iter().position(|a| a == "--format") {
        args.remove(i);
        if i == args.len() {
            return Err("missing format".into());
        }
        match args.remove(i).to_str() {
            Some("oxqstq1") => Format::V1,
            Some("oxqstq2") => Format::V2,
            _ => return Err("unsupported format".into()),
        }
    } else {
        Format::V2
    })
}

#[test]
fn format_flag() {
    for (text, expected) in [
        ("model out 2.5", Format::V2),
        ("--format oxqstq1 model out 2.5", Format::V1),
        ("model out 2.5 --format oxqstq2", Format::V2),
    ] {
        let mut args = text.split_whitespace().map(Into::into).collect();
        assert_eq!(take_format(&mut args).unwrap(), expected);
        assert_eq!(args, ["model", "out", "2.5"]);
    }
    assert!(take_format(&mut vec!["--format".into()]).is_err());
    assert!(take_format(&mut vec!["--format".into(), "unknown".into()]).is_err());
}
#[test]
fn profile_replaces_rate() {
    let args = |input: &str| input.split_whitespace().map(OsString::from).collect();
    run(
        args("--format oxqstq2 --xray-profile survey.json model.gguf mixed.oxstq"),
        |model, output, profile, target| {
            assert_eq!(target, None);
            assert_eq!(model, Path::new("model.gguf"));
            assert_eq!(output, Path::new("mixed.oxstq"));

            assert_eq!(profile, Path::new("survey.json"));
            Ok(())
        },
    )
    .unwrap();
    run(
        args("model out --target-gb 31.25 --xray-profile p"),
        |_, _, _, target| {
            assert_eq!(target, Some(31.25));
            Ok(())
        },
    )
    .unwrap();
    for bad in [
        "model out --format oxqstq1 --xray-profile p",
        "model out --format oxqstq1 3.5",
        "model out --format oxqstq1 --target-bpw 3.5",
        "model out --target-bpw NaN",
        "model out --target-bpw 3.501",
        "model out --target-bpw 2.999",
        "model out --target-bpw 3.5 --target-gb 11",
        "model out --target-bpw 3.5 --xray-profile p",
        "model out 2 --target-gb 31",
        "model out --xray-profile p --target-gb",
        "model out --xray-profile p --target-gb NaN",
        "model out --xray-profile p --target-gb inf",
        "model out --xray-profile p --target-gb 0",
        "model out --xray-profile p --target-gb -1",
        "model out --xray-profile p --target-gb abc",
        "model out --xray-profile",
        "model out 2 --xray-profile p",
    ] {
        assert!(run(args(bad), |_, _, _, _| unreachable!()).is_err());
    }
}
