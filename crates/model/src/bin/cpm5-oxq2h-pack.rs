use oxq2h::{Coding, Profile};
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("missing MODEL")?;
    let output = args.next().ok_or("missing OUTPUT")?;
    let mut profile = Profile::Cpm31;
    let mut coding = Coding::Vq;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(32));
    let mut layers = 27;
    while let Some(arg) = args.next() {
        let value = args.next().ok_or("missing value")?;
        match arg.as_str() {
            "--profile" => {
                profile = match value.as_str() {
                    "cpm15" => Profile::Cpm15,
                    "cpm25" => Profile::Cpm25,
                    "cpm31" => Profile::Cpm31,
                    "titan32" => Profile::Titan32,
                    "titan48" => Profile::Titan48,
                    _ => return Err("unknown profile".into()),
                }
            }
            "--coding" => {
                coding = match value.as_str() {
                    "vq" => Coding::Vq,
                    "trellis" => Coding::Trellis,
                    _ => return Err("unknown coding".into()),
                }
            }
            "--threads" => threads = value.parse().map_err(|_| "invalid threads")?,
            "--layers" => layers = value.parse().map_err(|_| "invalid layers")?,
            _ => return Err("unknown option".into()),
        }
    }
    model::engine::oxq2h_cpm5::pack(
        model.as_ref(),
        output.as_ref(),
        profile,
        coding,
        threads,
        layers,
    )
}
