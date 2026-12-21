use oxq2h::{Coding, Profile};
use std::path::Path;

fn main() -> Result<(), String> {
    const USAGE: &str =
        "usage: qwen4-oxq2h-pack MODEL OUTPUT --profile titan32|titan48 [--coding vq|legacy]";
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [model, output, flag, profile, rest @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    if flag != "--profile" {
        return Err(USAGE.into());
    }
    let profile = match profile.to_str() {
        Some("titan32") => Profile::Titan32,
        Some("titan48") => Profile::Titan48,
        _ => return Err(USAGE.into()),
    };
    let coding = match rest {
        [] => Coding::Vq,
        [flag, name] if flag == "--coding" && name == "vq" => Coding::Vq,
        [flag, name] if flag == "--coding" && name == "legacy" => Coding::Legacy,
        _ => return Err(USAGE.into()),
    };
    qwen4exp::oxq2h_store::pack(Path::new(model), Path::new(output), profile, coding)
}
