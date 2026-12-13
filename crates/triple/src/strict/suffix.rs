//! Request-private W8A8 suffix index, shared read-only with Turnip.
use super::*;
use adreno::{Suffix, Upload, INDEX_BYTES};
use model::triple::DraftGpu;
use shared_memory::{SharedAllocator, SharedMemory};
use std::os::fd::{AsFd, AsRawFd};

const WEIGHTS: usize = w8a8_weight_bytes(N as u32, 1024, 256);
const _: () = assert!(WEIGHTS == 67584 * 4 && WEIGHTS + N * 12 <= INDEX_BYTES);

fn pack(prompt: &[u32; N], dst: &mut [u8]) -> R<()> {
    dst.fill(0);
    let (weights, meta) = dst.split_at_mut(WEIGHTS);
    let (bias, future) = meta.split_at_mut(4 * N);
    let mut row = [0.; 1024];
    let mut scratch = [0.; 256];
    let size = w8a8_kblk_col_bytes(256);
    for i in 0..N {
        Index(prompt).read_row(i, &mut row)?;
        for (k, block) in row.chunks_exact(256).enumerate() {
            let off = (k * (N / 32) + i / 32) * size;
            pack_w8a8_record_row(
                &mut weights[off..off + size],
                i % 32,
                block,
                256,
                false,
                &mut scratch,
            );
        }
        // Only the first 16 of each token's 128 bipolar features take
        // part in the GPU score. HMX's own correction covers all 1024.
        let sum: i32 = row
            .chunks_exact(128)
            .flat_map(|t| &t[..16])
            .map(|&x| x as i32 * 127)
            .sum();
        bias[4 * i..4 * i + 4].copy_from_slice(&(-128 * sum).to_le_bytes());
        if i + 24 <= N {
            for j in 0..8 {
                future[8 * i + j] = prompt
                    .iter()
                    .position(|&t| t == prompt[i + 16 + j])
                    .unwrap() as u8;
            }
        }
    }
    Ok(())
}

fn shared_index(prompt: &[u32; N]) -> R<SharedMemory> {
    // Use the installed rpcmem system-heap allocator. No second DMA
    // allocation or mutable alias crosses a device boundary.
    let mut m = SharedAllocator::open(INDEX_BYTES)?.allocate(INDEX_BYTES)?;
    let sync = |fd, flags: u64| loop {
        // SAFETY: DMA_BUF_IOCTL_SYNC takes one u64. The allocation owns
        // this fd through both calls. Reject non-DMA-BUF exporters.
        if unsafe { libc::ioctl(fd, libc::_IOW::<u64>(b'b' as u32, 0), &flags) } == 0 {
            return Ok(());
        }
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::Interrupted {
            return Err(format!("DMA_BUF_IOCTL_SYNC: {e}"));
        }
    };
    let fd = m.as_fd().as_raw_fd();
    sync(fd, 2)?; // START | WRITE
    let result = pack(prompt, m.as_mut_bytes());
    sync(fd, 2 | 4)?; // END | WRITE
    result?;
    Ok(m.seal())
}

fn query(key: &Key) -> [i8; 128] {
    let v = encode(key, 128);
    std::array::from_fn(|i| v[i] as i8)
}

fn tail(out: &adreno::Output, prompt: &[u32; N]) -> R<Key> {
    if !out.votes.iter().flatten().all(|v| v.is_finite()) {
        return Err("nonfinite GPU vote".into());
    }
    Ok(std::array::from_fn(|j| {
        let mut id = 0;
        for bit in 0..8 {
            let vote: f32 = out.votes.iter().map(|h| h[8 * j + bit]).sum();
            if vote > 0. {
                id |= 1 << bit;
            }
        }
        prompt[id]
    }))
}

type Job<'a, T> = Box<dyn FnMut(Key) -> R<T> + Send + 'a>;
type Jobs<'a> = (Job<'a, Block>, Job<'a, Key>, &'static str);

fn open_index(prompt: &[u32; N], share: bool) -> R<(Suffix, Option<SharedMemory>)> {
    let memory = share.then(|| shared_index(prompt)).transpose()?;
    let vk = if let Some(m) = &memory {
        Suffix::open(Upload::Imported(m.clone()))?
    } else {
        let mut packed = vec![0; INDEX_BYTES];
        pack(prompt, &mut packed)?;
        Suffix::open(Upload::Staged(&packed))?
    };
    Ok((vk, memory))
}

fn mixed(prompt: &[u32; N], share: bool) -> R<Jobs<'_>> {
    let (mut vk, memory) = open_index(prompt, share)?;
    let npu = npu_index(prompt, memory.as_ref())?;
    let name = if share {
        "mixed-dmabuf"
    } else {
        "mixed-staged"
    };
    Ok((
        Box::new(npu),
        Box::new(move |key| tail(vk.run(&query(&key))?, prompt)),
        name,
    ))
}

pub(super) fn indexes(prompt: &[u32; N]) -> R<Jobs<'_>> {
    for &candidate in DraftGpu::candidates() {
        if candidate == DraftGpu::F16 {
            return Ok((
                Box::new(npu_index(prompt, None)?),
                Box::new(gpu_index(prompt)?),
                "f16",
            ));
        }
        match mixed(prompt, candidate == DraftGpu::MixedDmaBuf) {
            Ok(jobs) => return Ok(jobs),
            Err(e) if std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1") => {
                eprintln!("oxe-triple: {candidate:?} unavailable: {e}");
            }
            Err(_) => {}
        }
    }
    Err("no suffix backend".into())
}

pub(crate) fn check() -> R<()> {
    let prompt = std::array::from_fn(|i| (i * 8377 % 251) as u32);
    let mut baseline = gpu_index(&prompt)?;
    let mut first = Vec::new();
    for share in [false, true] {
        let (mut vk, memory) = open_index(&prompt, share)?;
        let mut npu = npu_scores(&prompt, memory.as_ref())?;
        let mut samples = Vec::new();
        let mut fp16 = Vec::new();
        for r in 0..=N - 24 {
            let key = prompt[r..r + 8].try_into().unwrap();
            let q = query(&key);
            let start = Instant::now();
            let out = vk.run(&q)?;
            samples.push(us(start));
            for i in 0..N {
                let weights = if i + 24 <= N {
                    query(prompt[i..i + 8].try_into().unwrap())
                } else {
                    [0; 128]
                };
                let mut value = 0;
                for h in 0..8 {
                    for k in (7 - h) * 16..(8 - h) * 16 {
                        value += q[k] as i32 * weights[k] as i32 * 127;
                    }
                    if out.scores[h][i] != value {
                        return Err(format!(
                            "score mismatch r={r} i={i} h={h}: {} vs {value}",
                            out.scores[h][i]
                        ));
                    }
                }
            }
            let scores = npu(key)?;
            if !scores.iter().all(|s| s.is_finite()) {
                return Err("nonfinite HMX output".into());
            }
            let b = scores.map(f32::to_bits);
            if !share {
                first.push(b);
            } else if b != first[r] {
                return Err("HMX score mismatch".into());
            }
            let start = Instant::now();
            let reference = baseline(key)?;
            fp16.push(us(start));
            if tail(out, &prompt)? != reference {
                return Err(format!("vote mismatch {r}"));
            }
        }
        println!(
            "mixed=1 signed=0 dmabuf={share} exact_scores={} tails={} median_gpu_us={:.2} median_f16_us={:.2}",
            (N - 23) * 8 * N,
            N - 23,
            median(samples),
            median(fp16),
        );
    }
    println!("staged_vs_dmabuf exact_hmx_scores={}", first.len() * N);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_hmx_layout_and_correction_cover_every_suffix() {
        let prompt = std::array::from_fn(|i| (i % 199) as u32);
        let mut bytes = vec![0xaa; INDEX_BYTES];
        pack(&prompt, &mut bytes).unwrap();
        for i in 0..N {
            let valid = i + 24 <= N;
            let w = if valid {
                query(prompt[i..i + 8].try_into().unwrap())
            } else {
                [0; 128]
            };
            let start = WEIGHTS + i * 4;
            let bias = i32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
            let future = WEIGHTS + N * 4 + i * 8;
            for j in 0..8 {
                let expected = if valid { prompt[i + 16 + j] as u8 } else { 0 };
                assert_eq!(bytes[future + j], expected);
            }
            for h in 0..8 {
                let mut mixed = bias;
                let mut signed = 0;
                for k in 0..128 {
                    // Mirror the shader's strided word reads through all HMX tiles.
                    let word =
                        (k / 32 * 8 + i / 32) * 2112 + k / 16 % 2 * 1024 + k / 4 % 4 * 32 + i % 32;
                    let weight = bytes[4 * word + k % 4] as i8;
                    let a = if k < (7 - h) * 16 {
                        0
                    } else {
                        [-128i8, -1, 0, 1, 127][(i + k) % 5]
                    };
                    mixed += ((a as u8 ^ 128) as i32) * weight as i32;
                    signed += a as i32 * w[k] as i32 * 127;
                }
                assert_eq!(mixed, signed, "row={i} head={h}");
            }
        }
    }
}
