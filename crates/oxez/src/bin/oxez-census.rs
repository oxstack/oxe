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
        s.entropy_bits / s.scanned.max(1) as f64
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
    println!("name\tweights\traw_B\tpacked_B\tsaved_pct\tbpw\tverified_GB_s\tratio\tscanned_H0_bits_per_byte");
    let mut tensors = Stats::default();
    let mut formats = std::collections::BTreeMap::<&str, Stats>::new();
    let total = measure(&mut r, threads, |t, s| {
        show(&t.name, s);
        let label = match t.id {
            8 => "Q8_0",
            12 => "Q4_K",
            13 => "Q5_K",
            14 => "Q6_K",
            20 => "IQ4_NL",
            23 => "IQ4_XS",
            30 => "BF16",
            _ => "other",
        };
        let group = formats.entry(label).or_default();
        group.raw = group.raw.saturating_add(s.raw);
        group.packed = group.packed.saturating_add(s.packed);
        group.weights = group.weights.saturating_add(s.weights);
        group.decoded = group.decoded.saturating_add(s.decoded);
        group.scanned = group.scanned.saturating_add(s.scanned);
        group.elapsed += s.elapsed;
        group.entropy_bits += s.entropy_bits;
        tensors.raw = tensors.raw.saturating_add(s.raw);
        tensors.packed = tensors.packed.saturating_add(s.packed);
    })?;
    let tensors = Stats {
        raw: tensors.raw,
        packed: tensors.packed,
        ..total
    };
    for (label, group) in formats {
        show(&format!("{label} tensors"), &group);
    }
    show("all tensors", &tensors);
    // The file total includes metadata. Keep the tensor denominator visible.
    show("whole file", &total);
    Ok(())
}
