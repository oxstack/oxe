use oxez::census::{measure, Stats};
fn show(name: &str, s: &Stats) {
    println!(
        "{name:?}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.4}\t{:.6}\t{:.4}",
        s.weights,
        s.raw,
        s.packed,
        s.saved(),
        s.bpw(),
        s.gb_s(),
        s.ratio(),
        s.entropy_bits / s.decoded.max(1) as f64
    );
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let mut r = std::io::BufReader::new(std::fs::File::open(
        args.next().ok_or("usage: oxez-census FILE [THREADS]")?,
    )?);
    let threads = args
        .next()
        .map(|s| s.to_string_lossy().parse())
        .transpose()?
        .unwrap_or(std::thread::available_parallelism()?.get().min(16));
    println!("name\tweights\traw_B\tpacked_B\tsaved_pct\tbpw\tverified_GB_s\tratio\tcoded_H0_bits_per_byte");
    let mut tensors = Stats::default();
    let total = measure(&mut r, threads, |t, s| {
        show(&t.name, s);
        tensors.raw += s.raw;
        tensors.packed += s.packed;
    })?;
    let tensors = Stats {
        raw: tensors.raw,
        packed: tensors.packed,
        ..total
    };
    show("all tensors", &tensors);
    // The file total includes metadata. Keep the tensor denominator visible.
    show("whole file", &total);
    Ok(())
}
