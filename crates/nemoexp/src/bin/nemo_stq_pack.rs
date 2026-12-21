use nemoexp::{
    stq::{convert_format, convert_xray_budgeted, Format, Rate, Target},
    vq,
};
use std::{ffi::OsString, path::Path};

fn main() -> Result<(), String> {
    run(std::env::args_os().collect(), convert_xray_budgeted)
}

fn parse_vq_rate(s: &str) -> Result<vq::VqRate, String> {
    match s {
        "vq3_6" | "2.0-vq3" => Ok(vq::VqRate::Vq3_6),
        "vq4_anti6" | "1.75" => Ok(vq::VqRate::Vq4Anti6),
        "vq4_6" | "1.50" | "1.5" => Ok(vq::VqRate::Vq4_6),
        "vq2_4" | "2.0-vq2" => Ok(vq::VqRate::Vq2_4),
        "vq3_anti4" | "1.67" => Ok(vq::VqRate::Vq3Anti4),
        _ => Err(format!("unsupported OXQ2H rate: {s}")),
    }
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
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PackFmt {
        Stq(Format),
        Oxq2h,
    }
    let format = if let Some(i) = args.iter().position(|a| a == "--format") {
        args.remove(i);
        if i >= args.len() {
            return Err("missing format".into());
        }
        match args.remove(i).to_str() {
            Some("stq1") => PackFmt::Stq(Format::Stq1),
            Some("stq2") => PackFmt::Stq(Format::Stq2),
            Some("oxq2h") => PackFmt::Oxq2h,
            _ => return Err("unsupported format".into()),
        }
    } else {
        PackFmt::Stq(Format::Stq1)
    };
    let w2_override = if let Some(i) = args.iter().position(|a| a == "--w2-rate") {
        if format != PackFmt::Oxq2h {
            return Err("--w2-rate requires --format oxq2h".into());
        }
        args.remove(i);
        let raw = args
            .get(i)
            .and_then(|a| a.to_str())
            .ok_or("missing --w2-rate value")?;
        let r = parse_vq_rate(raw)?;
        args.remove(i);
        Some(r)
    } else {
        None
    };
    let fast_codecs = if let Some(i) = args.iter().position(|a| a == "--fast-codecs") {
        if format != PackFmt::Oxq2h {
            return Err("--fast-codecs requires --format oxq2h".into());
        }
        args.remove(i);
        true
    } else {
        false
    };
    const USAGE: &str = "usage: nemo_stq_pack [--format stq1|stq2|oxq2h] [--w2-rate RATE] [--fast-codecs] CHECKPOINT OUTPUT (2|2.25|2.5|mixed-2.5|3|titan|titan-14|titan-12|titan-10|hybrid|fast-hybrid|fast-3tier|qual|pure-175|pure-167|pure-150|pure-200-vq2|pure-200-vq3 | --xray-profile PATH [--target-gb DECIMAL_GB])";
    let target = if let Some(i) = args.iter().position(|a| a == "--target-gb") {
        if !args.iter().any(|a| a == "--xray-profile") {
            return Err("--target-gb requires --xray-profile".into());
        }
        if format == PackFmt::Oxq2h {
            return Err("--target-gb is only supported for stq1/stq2".into());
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
        return match format {
            PackFmt::Stq(fmt) => pack_profile(
                args[1].as_ref(),
                args[2].as_ref(),
                fmt,
                profile.as_ref(),
                target,
            ),
            PackFmt::Oxq2h => vq::convert_xray(
                args[1].as_ref(),
                args[2].as_ref(),
                profile.as_ref(),
                fast_codecs,
                w2_override,
            ),
        };
    }
    if args.len() != 4 {
        return Err(USAGE.into());
    }
    match format {
        PackFmt::Oxq2h => {
            let profile = vq::Profile::parse(args[3].to_str().ok_or("unsupported rate")?)?;
            vq::convert(args[1].as_ref(), args[2].as_ref(), profile, w2_override)
        }
        PackFmt::Stq(fmt) => {
            let target = match args[3].to_str() {
                Some("2" | "2.0") => Target::Uniform(Rate::Two),
                Some("2.25") => Target::MixedQuarter,
                Some("2.5") => Target::Uniform(Rate::TwoAndHalf),
                Some("mixed-2.5") => Target::MixedHalf,
                Some("3" | "3.0") => Target::Uniform(Rate::Three),
                _ => return Err("unsupported rate".into()),
            };
            convert_format(args[1].as_ref(), args[2].as_ref(), target, fmt)
        }
    }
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
        "pack model out 2 --w2-rate vq4_6",
        "pack --format oxq2h model out --xray-profile p --target-gb 19",
    ] {
        assert!(run(args(bad), |_, _, _, _, _| unreachable!()).is_err());
    }
}
