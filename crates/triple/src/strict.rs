//! Look one block ahead using the tentative suffix. Only the CPU target owns KV.
use super::*;
use model::engine::{Engine, EngineConfig, EngineOptions};
use tokenizer::Tokenizer;

pub(super) mod suffix;
const N: usize = adreno::ROWS;
type Key = [u32; 8];
type Block = [u32; 16];

// Encode an ordered suffix as eight independent bipolar token fingerprints.
fn encode(key: &Key, width: usize) -> Vec<f32> {
    let mut x = Vec::with_capacity(width);
    for &token in key {
        let mut state = token.wrapping_add(1).wrapping_mul(0x9e3779b9);
        for _ in 0..width / 8 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            x.push(if state & 1 == 0 { -1. } else { 1. });
        }
    }
    x
}
struct Index<'a>(&'a [u32; N]);
impl WeightRows for Index<'_> {
    fn shape(&self) -> (usize, usize) {
        (N, 1024)
    }
    fn read_row(&self, i: usize, dst: &mut [f32]) -> R<()> {
        if i + 24 <= N {
            dst.copy_from_slice(&encode(self.0[i..i + 8].try_into().unwrap(), 1024))
        } else {
            dst.fill(0.)
        }
        Ok(())
    }
}

fn npu_index<'a>(
    prompt: &'a [u32; N],
    shared: Option<&shared_memory::SharedMemory>,
) -> R<impl FnMut(Key) -> R<Block> + Send + 'a> {
    let mut project = npu_scores(prompt, shared)?;
    Ok(move |key| {
        let scores = project(key)?;
        let start = top(&scores[..=N - 24]) + 8;
        Ok(prompt[start..start + 16].try_into().unwrap())
    })
}

fn npu_scores(
    prompt: &[u32; N],
    shared: Option<&shared_memory::SharedMemory>,
) -> R<impl FnMut(Key) -> R<[f32; N]> + Send> {
    let mut dev = device()?;
    // Device retains the sealed allocation until its CDSP mapping is drained.
    let imported = shared.map(|mem| dev.import_weight(0, mem)).transpose()?;
    // One 256 x 1024 index. Avoid the projection benchmark's large slabs.
    let mut ctx = NpuCtx::new(
        Box::new(dev),
        NpuConfig {
            budget_bytes: 48 << 20,
            kc_max: 0,
            ycol: true,
            pack_threads: 1,
            cpu_rows_pct: 0,
            weights: WFmt::W8,
            max_blob_bytes: 32 << 20,
            audit: false,
            act_bytes: 1 << 20,
            out_bytes: 1 << 20,
        },
    )?;
    // Short K blocks keep highly correlated bipolar matches in range.
    let linear = if imported.is_some() {
        None
    } else {
        Some(
            ctx.add_linear_w8a8_rows("suffix", &Index(prompt), 256, false, false)?
                .ok_or("index placement")?,
        )
    };
    Ok(move |key| {
        let query = encode(&key, 1024);
        let mut scores = [0.; N];
        let x = act(&ctx, &query, 1024)?;
        if let Some(w) = &imported {
            let y = ctx.out_buf_info(0)?;
            let lay = tiles::OutLayout {
                t_pad: 32,
                o: N,
                nchunks: 1,
                ycol: true,
            };
            if y.len < lay.bytes() {
                return Err("short suffix output".into());
            }
            ctx.run_w8a8(
                0,
                &GemmW8a8Args {
                    x_slot: x.slot,
                    w_slot: w.buf().slot,
                    y_slot: y.slot,
                    t: 32,
                    k: 1024,
                    o: N as u32,
                    k_blk: 256,
                    flags: W8A8_F_YCOL | W8A8_F_X_TILES,
                    ..Default::default()
                },
            )?;
            // SAFETY: one complete, synchronously written tile row, size
            // checked above. Only this worker accesses the output buffer.
            unsafe { tiles::read_out_row(y.ptr.cast(), &lay, 0, 0, &mut scores) };
        } else {
            read(ctx.run(linear.as_ref().unwrap(), &x)?, &mut scores);
        }
        Ok(scores)
    })
}

fn gpu_index(prompt: &[u32; N]) -> R<impl FnMut(Key) -> R<Key> + Send + '_> {
    let mut vk = VkGqaAttn::open()?;
    let mut keys = vec![0.; N * 128];
    let mut values = vec![0.; N * 128];
    // V stores eight future tokens as bipolar bits of their first prompt index.
    // A mixture of conflicting continuations still decodes to in-vocabulary IDs.
    for i in 0..=N - 24 {
        let key = prompt[i..i + 8].try_into().unwrap();
        keys[i * 128..(i + 1) * 128].copy_from_slice(&encode(key, 128));
        for j in 0..8 {
            let id = prompt
                .iter()
                .position(|&t| t == prompt[i + 16 + j])
                .unwrap();
            for bit in 0..8 {
                values[(j * 8 + bit) * N + i] = if id & (1 << bit) != 0 { 1. } else { -1. };
            }
        }
    }
    let (k, v) = (half(&keys), half(&values));
    Ok(move |key| {
        let mut q = encode(&key, 128).repeat(8);
        // Ensemble of suffix lengths 1..8, with one head per length.
        for (i, head) in q.chunks_exact_mut(128).enumerate() {
            head[..(7 - i) * 16].fill(0.)
        }
        let mut out = vec![0.; 8 * 128];
        // SAFETY: one query, eight D128 heads, one complete K and transposed V
        // head of stride N. No input changes or drops until the synchronous wait.
        unsafe {
            vk.run_gqa_f16_vt(
                1,
                8,
                1,
                N,
                N - 1,
                0.5,
                q.as_ptr(),
                k.as_ptr(),
                N * 128,
                v.as_ptr(),
                N,
                out.as_mut_ptr(),
            )?
        }
        Ok(std::array::from_fn(|j| {
            let mut idx = 0;
            for bit in 0..8 {
                let vote: f32 = out.chunks_exact(128).map(|h| h[j * 8 + bit]).sum();
                if vote > 0. {
                    idx |= 1 << bit
                }
            }
            prompt[idx]
        }))
    })
}

/// Private pipe protocol. One immutable request index per child. EOF joins
/// both workers and releases FastRPC, including when the server disconnects.
pub fn serve() -> R<()> {
    use std::io::{Read, Write};
    let start = Instant::now();
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    let mut prompt = [0; N];
    let mut word = [0; 4];
    for token in &mut prompt {
        input.read_exact(&mut word).map_err(|e| e.to_string())?;
        *token = u32::from_le_bytes(word);
    }
    std::thread::scope(|s| -> R<()> {
        let (npu, gpu, backend) = suffix::indexes(&prompt)?;
        let npu = Worker::new(s, NPU_CORE, npu);
        let gpu = Worker::new(s, GPU_CORE, gpu);
        let setup = start.elapsed();
        let mut jobs = 0;
        let mut overlap = Duration::ZERO;
        let mut key = [0; 8];
        while input.read_exact(&mut word).is_ok() {
            key[0] = u32::from_le_bytes(word);
            for token in &mut key[1..] {
                input.read_exact(&mut word).map_err(|e| e.to_string())?;
                *token = u32::from_le_bytes(word);
            }
            npu.launch(key)?;
            gpu.launch(key)?;
            let (a, b, mut block) = npu.join()?;
            let (c, d, tail) = gpu.join()?;
            overlap += b.min(d).saturating_duration_since(a.max(c));
            jobs += 1;
            block[8..].copy_from_slice(&tail);
            let mut frame = [0; 64];
            for (dst, token) in frame.chunks_exact_mut(4).zip(block) {
                dst.copy_from_slice(&token.to_le_bytes());
            }
            output
                .write_all(&frame)
                .and_then(|_| output.flush())
                .map_err(|e| e.to_string())?;
        }
        if std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1") {
            let status = if cfg!(target_os="linux") { std::fs::read_to_string("/proc/self/status").unwrap_or_default() } else {String::new()};
            let hwm = status
                .lines()
                .find_map(|l| l.strip_prefix("VmHWM:"))
                .unwrap_or("unknown")
                .trim();
            eprintln!(
                "oxe-triple: jobs={jobs} device_overlap_us={} setup_us={} VmHWM={hwm} gpu={backend} npu_core={NPU_CORE} gpu_core={GPU_CORE}",
                overlap.as_micros(),
                setup.as_micros()
            );
        }
        Ok(())
    })
}

fn accepted(inputs: &[u32], winners: &[u32]) -> usize {
    assert!(!inputs.is_empty() && winners.len() >= inputs.len());
    1 + inputs[1..]
        .iter()
        .zip(winners)
        .take_while(|(a, b)| a == b)
        .count()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Step,
    Lookup,
    Latest,
    Dual8,
    Dual16,
    Triple,
    Reject,
}
struct Trace {
    tokens: Vec<u32>,
    logits: Vec<f32>,
    calls: usize,
    overlap: f64,
}

fn decode(
    e: &mut impl target::Target,
    tok: &Tokenizer,
    prompt: &[u32; N],
    mut next: u32,
    mode: Mode,
    npu: &Worker<Key, Block>,
    gpu: &Worker<Key, Key>,
    capture: bool,
) -> R<Trace> {
    let mut trace = Trace {
        tokens: vec![],
        logits: vec![],
        calls: 0,
        overlap: 0.,
    };
    let width = match mode {
        Mode::Step => 1,
        Mode::Dual8 => 8,
        _ => 16,
    };
    let mut history = prompt.to_vec();
    let mut pending = None;
    while trace.tokens.len() < 64 && !tok.is_eog(next) {
        let size = width.min(64 - trace.tokens.len());
        if mode == Mode::Step {
            trace.tokens.push(next);
            next = e.step(next)?;
            if capture {
                trace.logits.extend_from_slice(e.logits(0))
            }
            trace.calls += 1;
            continue;
        }
        let key: Key = history[history.len() - 8..].try_into().unwrap();
        let launch = |k| {
            if !matches!(mode, Mode::Lookup | Mode::Latest) {
                npu.launch(k)?
            }
            if matches!(mode, Mode::Triple | Mode::Reject) {
                gpu.launch(k)?
            }
            Ok::<_, String>(())
        };
        let collect = |k: Key| {
            let mut block: Block = [0; 16];
            let mut overlap = None;
            if matches!(mode, Mode::Lookup | Mode::Latest) {
                let mut rows = prompt.windows(24);
                let start = if mode == Mode::Latest {
                    rows.rposition(|s| s[..8] == k)
                } else {
                    rows.position(|s| s[..8] == k)
                }
                .unwrap_or(0)
                    + 8;
                block.copy_from_slice(&prompt[start..start + 16]);
            } else {
                let (a, b, first) = npu.join()?;
                block = first;
                if matches!(mode, Mode::Triple | Mode::Reject) {
                    let (c, d, last) = gpu.join()?;
                    block[8..].copy_from_slice(&last);
                    overlap = Some((a.max(c), b.min(d)));
                }
            }
            Ok::<_, String>((block, overlap))
        };
        let mut block = if let Some(b) = pending.take() {
            b
        } else {
            launch(key)?;
            collect(key)?.0
        };
        block[0] = next;
        // Exercise a short commit, stale lookahead discard, and a partial final block.
        if mode == Mode::Reject && trace.calls == 0 {
            block[3] = 0;
        }
        let future: Key = block[width - 8..width].try_into().unwrap();
        let more = trace.tokens.len() + size < 64;
        if more {
            launch(future)?
        }
        let start = Instant::now();
        let winners = e.verify(&block[..size])?;
        let end = Instant::now();
        let mut count = accepted(&block[..size], &winners);
        if let Some(i) = block[..count].iter().position(|&t| tok.is_eog(t)) {
            count = i
        }
        e.commit(count)?;
        trace.calls += 1;
        trace.tokens.extend_from_slice(&block[..count]);
        history.extend_from_slice(&block[..count]);
        next = winners[count - 1];
        if capture {
            for lane in 0..count {
                trace.logits.extend_from_slice(e.logits(lane))
            }
        }
        if more {
            let (candidate, span) = collect(future)?;
            if let Some((a, b)) = span {
                trace.overlap += b
                    .min(end)
                    .saturating_duration_since(a.max(start))
                    .as_secs_f64()
                    * 1e6
            }
            if count == size {
                pending = Some(candidate)
            }
        }
    }
    Ok(trace)
}

pub fn live(path: &str, qwen: bool, conflict: bool, capture: Option<&str>) -> R<()> {
    if std::env::var("OXE_VK_ATTN").as_deref() != Ok("0")
        || std::env::var("OXE_VK_VERIFY").as_deref() != Ok("0")
    {
        return Err("disable target Vulkan attention and verify".into());
    }
    let tok = Tokenizer::from_gguf(path).map_err(|e| e.to_string())?;
    let prompt = if let Some(dir) = capture {
        // Fixed non-periodic prefix for both head replays.
        let source = include_str!("../../server/src/service.rs");
        let prefix = source.get(..4096).ok_or("invalid source prefix")?;
        let ids = tok.encode(prefix, true, false);
        let prefix = ids.get(..N).ok_or("short source")?.try_into().unwrap();
        std::fs::create_dir(dir).map_err(|e| e.to_string())?;
        prefix
    } else {
        let sequence = tok.encode(
            " red green blue yellow orange purple black white",
            false,
            false,
        );
        println!("period={sequence:?}");
        if sequence.len() != 8 {
            return Err("expected eight-token period".into());
        }
        let mut prompt: [u32; N] = std::array::from_fn(|i| sequence[i % sequence.len()]);
        // The earliest matching suffix has a stale second half.
        if conflict {
            prompt[16] = sequence[1];
        }
        prompt
    };
    if qwen {
        return target::qwen(path, &tok, prompt, capture);
    }
    let p = Pool::new(CPUS, Duration::from_millis(1)).map_err(|e| e.to_string())?;
    let g = Gguf::open(path).map_err(|e| e.to_string())?;
    if g.header.tensor("output.weight").ok_or("no head")?.shape != [2048, 130560] {
        return Err("expected MiniCPM5-15B".into());
    }

    let l = model::load::open(&g.path, p.nthreads(), 512, &Default::default())?;
    let e = Engine::with_options(
        &l.plan,
        &l.ws,
        EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        },
        EngineOptions {
            verify_lanes: 16,
            mtp: None,
            kv_type: None,
        },
    )?;
    if e.relax_delta() != 0. {
        return Err("strict required".into());
    }
    let start = Instant::now();
    let next = e.prefill(&p, &prompt, 256).ok_or("no prefill")?;
    println!("prefill {:.2} us next={next}", us(start));
    if let Some(dir) = capture {
        let mut bytes = Vec::with_capacity(CAPTURE_ROWS * HEAD_WIDTH * 4);
        let mut token = next;
        for _ in 0..CAPTURE_ROWS {
            token = e.step(&p, token);
            if e.hidden(0).len() != HEAD_WIDTH {
                return Err("unexpected hidden width".into());
            }
            bytes.extend(e.hidden(0).iter().flat_map(|v| v.to_le_bytes()));
        }
        return std::fs::write(std::path::Path::new(dir).join("hidden.f32"), bytes)
            .map_err(|e| e.to_string());
    }
    let mut target = target::Mini {
        snapshot: e.save_recurrent(),
        engine: e,
        pool: &p,
    };
    replay(&mut target, &tok, prompt, next)
}

pub fn replay(e: &mut impl target::Target, tok: &Tokenizer, prompt: [u32; N], next: u32) -> R<()> {
    let vocab = e.logits(0).len();
    std::thread::scope(|s| -> R<()> {
        let init = Instant::now();
        let (npu, gpu, backend) = suffix::indexes(&prompt)?;
        let npu = Worker::new(s, NPU_CORE, npu);
        let gpu = Worker::new(s, GPU_CORE, gpu);
        println!("device gpu={backend} setup_us={:.2}", us(init));
        let mut reference: Option<Trace> = None;
        let modes = [
            Mode::Step,
            Mode::Lookup,
            Mode::Latest,
            Mode::Dual8,
            Mode::Dual16,
            Mode::Triple,
            Mode::Reject,
        ];
        let mut times = [const { Vec::new() }; 7];
        for run in 0..6 {
            for j in 0..modes.len() {
                let i = (j + run) % modes.len();
                let mode = modes[i];
                e.restore()?;
                let t = Instant::now();
                let result = decode(e, tok, &prompt, next, mode, &npu, &gpu, run == 0)?;
                let wall = us(t);
                println!(
                    "{mode:?} run={run} us={wall:.2} tokens={} calls={} overlap_us={:.2}",
                    result.tokens.len(),
                    result.calls,
                    result.overlap
                );
                if result.tokens.len() != 64 || (mode == Mode::Reject && result.calls < 5) {
                    return Err("incomplete rejection fixture".into());
                }
                if let Some(r) = &reference {
                    if result.tokens != r.tokens {
                        return Err("strict token mismatch".into());
                    }
                    if run == 0 {
                        compare("logits", &r.logits, &result.logits, vocab)?;
                        if r.logits
                            .iter()
                            .zip(&result.logits)
                            .any(|(a, b)| a.to_bits() != b.to_bits())
                        {
                            return Err("strict logits mismatch".into());
                        }
                    }
                } else {
                    println!("{:?}", result.tokens);
                    reference = Some(result)
                }
                if run > 0 {
                    times[i].push(wall)
                }
            }
        }
        for (mode, v) in modes.into_iter().zip(times) {
            println!("{mode:?} median_us={:.2}", median(v))
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn commit_stops_at_first_disagreement() {
        for n in 1..=16 {
            let inputs: Vec<_> = (0..n as u32).collect();
            let mut winners: Vec<_> = (1..=n as u32).collect();
            assert_eq!(accepted(&inputs, &winners), n);
            for i in 0..n - 1 {
                winners[i] = 999;
                assert_eq!(accepted(&inputs, &winners), i + 1);
                winners[i] = i as u32 + 1;
            }
        }
    }
    #[test]
    fn index_last_row_and_padding() {
        let prompt = std::array::from_fn(|i| i as u32);
        let mut row = [1.; 1024];
        Index(&prompt).read_row(N - 24, &mut row).unwrap();
        assert_eq!(
            row.as_slice(),
            encode(&prompt[N - 24..N - 16].try_into().unwrap(), 1024)
        );
        Index(&prompt).read_row(N - 23, &mut row).unwrap();
        assert_eq!(row, [0.; 1024]);
    }
}
