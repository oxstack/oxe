use qwen4exp::stq::{pack_format, Format};

fn main() -> Result<(), String> {
    let mut args: Vec<_> = std::env::args_os().skip(1).collect();
    let format = take_format(&mut args)?;
    let [model, output, rate] = args.as_slice() else {
        return Err("usage: qwen4-stq-pack [--format oxqstq1|oxqstq2] MODEL.gguf OUTPUT.oxstq 2.0|2.25|2.5|3.0".into());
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
