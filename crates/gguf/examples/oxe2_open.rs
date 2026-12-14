//! Warm mapped validation benchmark. Supply an immutable GGUF and its v2 image.
use gguf::{oxe2::DenseImage, Gguf};
use std::{path::PathBuf, time::Instant};

fn main() {
    let mut args = std::env::args_os().skip(1);
    let source = Gguf::open(args.next().expect("source GGUF")).unwrap();
    let path = PathBuf::from(args.next().expect("v2 image"));
    println!(
        "GGUF {} bytes, OXE2 {} bytes",
        source.file_bytes,
        path.metadata().unwrap().len()
    );
    let mut times = [0.; 5];
    for time in &mut times {
        let t = Instant::now();
        let image = DenseImage::open(&path, &source).unwrap();
        *time = t.elapsed().as_secs_f64() * 1000.;
        std::hint::black_box(&image);
    }
    println!("verified open ms {times:?}");
    times.sort_by(f64::total_cmp);
    println!("median {:.3} ms", times[2]);
}
