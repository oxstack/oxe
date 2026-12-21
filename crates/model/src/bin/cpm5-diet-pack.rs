//! Offline MiniCPM5 mixed quantization.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut head, mut router) = (false, false);
    let mut paths = Vec::new();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--head-q4k" => head = true,
            "--router-q8" => router = true,
            "--down-q4k" => {}
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}").into()),
            _ => paths.push(arg),
        }
    }
    let [src, dst] = paths.as_slice() else {
        return Err(
            "usage: cpm5-diet-pack [--down-q4k] [--head-q4k] [--router-q8] INPUT OUTPUT".into(),
        );
    };
    if router {
        eprintln!("Warning: Q8_0 router conversion is lossy and may change expert selection. Omit --router-q8 to preserve router weights.");
    }
    model::diet::pack(src.as_ref(), dst.as_ref(), head, router)
}
