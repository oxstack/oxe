//! Differential exercise on real blocks. The small projection assembled here
//! is a test fixture, not a layer of either source model.
use oxe2::{decode_row, Expert};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let survey = PathBuf::from(args.next().ok_or("expected survey directory")?);
    let file = File::open(args.next().ok_or("expected Qwen3 Q6_K GGUF")?)?;
    let mut buf = vec![0; 8 << 20];
    file.read_exact_at(&mut buf, 0)?;
    let header = gguf::parse_header(&buf)?;
    gguf::check_bounds(&header, file.metadata()?.len())?;
    let emb = header
        .tensor("token_embd.weight")
        .ok_or("missing embeddings")?;
    if emb.ty.0 != 14 || emb.shape != [1024, 151936] {
        return Err("expected Qwen3-0.6B Q6_K token embeddings".into());
    }
    let mut samples = vec![0; 10032 * 840];
    file.read_exact_at(&mut samples, header.data_offset + emb.offset)?;

    // Take the first complete Q4_K block from each selected survey row.
    let mut slices = [vec![0; 589824], vec![0; 589824]];
    for (j, b) in slices.iter_mut().enumerate() {
        File::open(survey.join(format!("0-0-{j}")))?.read_exact(b)?;
    }
    let mut gate = Vec::new();
    let mut up = Vec::new();
    let mut counts = [0, 0];
    for (g, u) in slices[0].chunks(1152).zip(slices[1].chunks(1152)) {
        let silent = g.chunks(144).chain(u.chunks(144)).all(|b| b[..4] == [0; 4]);
        let k = usize::from(silent);
        if counts[k] < [8, 24][k] {
            gate.extend_from_slice(&g[..144]);
            up.extend_from_slice(&u[..144]);
            counts[k] += 1;
        }
    }
    assert_eq!(counts, [8, 24]);
    let mut down = Vec::new();
    for row in samples.chunks(840).take(256) {
        for v in &decode_row(14, 256, &row[210..420])?[..32] {
            down.extend(v.to_le_bytes());
        }
    }
    let e = Expert::new(256, 32, [12, 12, 0], [&gate, &up, &down])?;
    let record = e.pack([0, 1, 0]);
    assert!(!record.is_empty());
    let v = e.verify([0, 1, 0], &record)?;
    let mut nonzero = 0;
    for (n, row) in samples.chunks(840).enumerate() {
        let mut x = decode_row(14, 256, &row[..210])?;
        let rms = (x.iter().map(|a| a * a).sum::<f32>() / 256.0 + 1e-6).sqrt();
        for a in &mut x {
            *a /= rms;
        }
        let (h, y) = v.evaluate(&x, false)?;
        let (hp, yp) = v.evaluate(&x, true)?;
        if y.iter().any(|&a| a != 0.0) {
            nonzero += 1;
        }
        for (a, b) in h.iter().chain(&y).zip(hp.iter().chain(&yp)) {
            assert!(a.is_finite());
            assert_eq!(a.to_bits(), b.to_bits(), "state {n}");
        }
    }
    assert!(nonzero > 9900);
    println!(
        "10032 embedding states, {nonzero} nonzero outputs, {} silent pairs, 0 bit mismatches",
        e.scan().silent
    );
    Ok(())
}
