//! Read-only qualification of eight fixed expert slices. Never writes a cache.
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("metal_experts requires macOS");
    std::process::exit(1);
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use oxez::census::{directory, Tensor};
    use oxq2h::{metal::Metal, Expert, Profile, Rank, Weights};
    use std::io::{BufReader, Read, Seek, SeekFrom};
    use std::time::Instant;

    const K: usize = 2048;
    const N: usize = 512;
    fn matrix(
        file: &mut (impl Read + Seek),
        tensor: &Tensor,
        expert: u64,
        count: u64,
        down: bool,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let block = match tensor.id {
            12 => 144,
            13 => 176,
            _ => return Err("expected Q4_K or Q5_K".into()),
        };
        if expert >= count || tensor.weights != count * (K * N) as u64 {
            return Err("unexpected expert extent".into());
        }
        let mut buf = vec![0; K * N / 256 * block];
        let start = tensor
            .offset
            .checked_add(expert * buf.len() as u64)
            .ok_or("offset overflow")?;
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut buf)?;
        let mut x = vec![0.; K * N];
        for (i, b) in buf.chunks_exact(block).enumerate() {
            let h = |j: usize| half::f16::from_le_bytes([b[j], b[j + 1]]).to_f32();
            let (d, m) = (h(0), h(2));
            let sc = &b[4..16];
            for j in 0..8 {
                let (scale, min) = if j < 4 {
                    (sc[j] & 63, sc[j + 4] & 63)
                } else {
                    (
                        (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4),
                        (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                    )
                };
                for k in 0..32 {
                    let low = (b[block - 128 + j / 2 * 32 + k] >> (4 * (j % 2))) & 15;
                    let high = if block == 176 {
                        ((b[16 + k] >> j) & 1) * 16
                    } else {
                        0
                    };
                    let r = i * 256 + j * 32 + k;
                    // GGUF down is [K,N]. The packer consumes [N,K].
                    let index = if down { r % N * K + r / N } else { r };
                    x[index] = d * scale as f32 * (low + high) as f32 - m * min as f32;
                }
            }
        }
        Ok(x)
    }

    let mut args = std::env::args_os().skip(1);
    let mut gpu = Metal::new()?;
    for (layer, count, profiles) in [
        (3, 160, &[Profile::Cpm25, Profile::Cpm31][..]),
        (10, 256, &[Profile::Titan48][..]),
    ] {
        let path = args
            .next()
            .ok_or("expected MiniCPM5 Q4_K_M then Qwen4 UD-Q4_K_S shard 1")?;
        let mut file = BufReader::new(std::fs::File::open(path)?);
        let tensors = directory(&mut file)?;
        for &profile in profiles {
            let mut records = Vec::new();
            let mut times = [0.; 8];
            for (expert, time) in times.iter_mut().enumerate() {
                let mut read = |kind: &str| {
                    let name = format!("blk.{layer}.ffn_{kind}_exps.weight");
                    let tensor = tensors
                        .iter()
                        .find(|t| t.name == name)
                        .ok_or("missing projection")?;
                    matrix(&mut file, tensor, expert as u64, count, kind == "down")
                };
                let weights = Weights {
                    k: K,
                    gate: Some(&read("gate")?),
                    up: &read("up")?,
                    down: &read("down")?,
                };
                drop(gpu.pack(&weights, profile, Rank::Sum, [0; 32])?);
                let start = Instant::now();
                let record = gpu.pack(&weights, profile, Rank::Sum, [0; 32])?;
                *time = start.elapsed().as_secs_f64() * 1000.;
                if record != weights.pack(profile, Rank::Sum, [0; 32])? {
                    return Err(format!("{profile:?} expert {expert} record mismatch").into());
                }
                records.push(record);
            }
            times.sort_by(f64::total_cmp);
            let experts = records
                .iter()
                .map(|r| Expert::open(r, [0; 32]))
                .collect::<Result<Vec<_>, _>>()?;
            let batch = gpu.load_batch(&experts.iter().collect::<Vec<_>>())?;
            for m in [1, 8] {
                let input = (0..K * m)
                    .map(|i| ((i * 37 % 257) as f32 - 128.) / 128.)
                    .collect::<Vec<_>>();
                let mut expected = Vec::new();
                for expert in &experts {
                    expected.extend(expert.forward_fp32(&input)?);
                }
                let actual = gpu.forward_exact(&batch, &input)?;
                if actual.len() != expected.len()
                    || actual
                        .iter()
                        .zip(&expected)
                        .any(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                {
                    return Err(format!("{profile:?} M={m} ordered output mismatch").into());
                }
            }
            println!(
                "{profile:?} bytes={} median_pack_ms={:.5} exact=8/8 M=1,8",
                records[0].len(),
                (times[3] + times[4]) * 0.5
            );
        }
    }
    Ok(())
}
