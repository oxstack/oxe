//! Attended v73 experiments. Run one test per process, with --test-threads=1.
use super::*;
use crate::tiles;
use kernels_sys::{quantize_act, ActType, QType};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

extern "C" {
    fn oxn_host_empty(h: *mut Opaque) -> c_int;
}

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn terminate(_: i32) {
    STOP.store(true, Ordering::Relaxed);
}

fn open() -> Device {
    // SAFETY: process-local attended test. Handler only writes a lock-free atomic.
    unsafe {
        assert_ne!(
            libc::signal(libc::SIGTERM, terminate as *const () as usize),
            libc::SIG_ERR
        );
    }
    Device::open(1).unwrap()
}

fn command(d: &mut Device, op: u32, a: &[u32]) -> [u32; 12] {
    let mut r = OxnRsp {
        status: 0,
        op: 0,
        v: [0; 12],
        magic: 0,
        pad: 0,
    };
    let mut err = [0; ERR_LEN];
    assert!(a.len() <= 14);
    // SAFETY: test owns open session zero. All FFI buffers live through this synchronous call.
    let rc = unsafe {
        oxn_host_cmd(
            d.h,
            0,
            op,
            a.as_ptr(),
            a.len() as i32,
            &mut r,
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            ERR_LEN,
        )
    };
    assert_eq!(rc, 0, "{}", err_text(&err));
    r.v
}

fn report(name: &str, mut times: Vec<u128>, count: usize) {
    if times.is_empty() {
        return;
    }
    times.sort_unstable();
    let us = |p: usize| times[(times.len() * p).div_ceil(100) - 1] as f64 / 1000. / count as f64;
    println!(
        "{name} n={} count={count} us/op {:.4} {:.4} {:.4}",
        times.len(),
        us(50),
        us(95),
        us(99)
    );
}

fn sync_line(word: &AtomicU32) {
    // SAFETY: every word is aligned on its own 128-byte line in live rpcmem.
    unsafe {
        core::arch::asm!("dc civac, {p}","dsb sy",p=in(reg) word,options(nostack));
    }
}

#[test]
#[ignore = "attended stream-capable CDSP only, run separately for unset/auto/off/on"]
fn prefill_doorbell_scope() {
    let mode = std::env::var("OXN_DOORBELL").unwrap_or_else(|_| "auto".into());
    let mut d = open();
    // A single ECHO in a BATCH takes the same eligible path as prefill.
    let mut echo = [0; 64];
    put(&mut echo, 0, 1);
    put(&mut echo, 4, 3);
    put(&mut echo, 8, 1);
    let cmd = upload(&mut d, &echo);
    for active in [false, true, false, true, false] {
        d.prefill_stream(active);
        let before = d.invoke_count();
        for _ in 0..8 {
            assert_eq!(command(&mut d, 17, &[cmd.slot, 0, 1, 0])[7], 1);
        }
        let calls = d.invoke_count() - before;
        match mode.as_str() {
            "on" => assert!(calls <= 1),
            "auto" if active => assert_eq!(calls, 1),
            "off" | "auto" => assert_eq!(calls, 8),
            _ => panic!("unknown doorbell mode"),
        }
    }
}

#[test]
#[ignore = "attended live CDSP only"]
fn doorbell() {
    assert_eq!(std::env::var("OXN_DOORBELL").as_deref(), Ok("on"));
    let mut d = open();
    let mut empty = Vec::with_capacity(4096);
    for _ in 0..4096 {
        let start = Instant::now();
        // SAFETY: session zero is live and exclusively owned by this test.
        assert_eq!(unsafe { oxn_host_empty(d.h) }, 0);
        empty.push(start.elapsed().as_nanos());
    }
    report("empty", empty, 1);
    let cmd = d.alloc(0, 4096).unwrap();
    // SAFETY: populate 64 aligned 64-byte commands before the first RPC.
    for i in 0..64 {
        unsafe {
            cmd.ptr.cast::<[u32; 16]>().add(i).write({
                let mut c = [0; 16];
                c[..3].copy_from_slice(&[1, 3, i as u32 + 1]);
                c
            })
        }
    }
    for (op, n) in [(1, 1), (17, 1), (17, 64), (23, 64)] {
        let mut t = Vec::with_capacity(4096);
        for _ in 0..4096 {
            if STOP.load(Ordering::Relaxed) {
                return;
            }
            let start = Instant::now();
            let val = if op == 17 {
                command(&mut d, op, &[cmd.slot, 0, n, 0])[7]
            } else {
                command(&mut d, op, &[n])[0]
            };
            t.push(start.elapsed().as_nanos());
            assert_eq!(val, n);
        }
        report(&format!("op={op}"), t, n as usize);
    }
    ring(&mut d, false);
    if !STOP.load(Ordering::Relaxed) {
        // A fresh slot cannot contain stale sequences from the throughput run.
        let idle = d.alloc(0, 16384).unwrap();
        let start = Instant::now();
        assert_eq!(command(&mut d, 22, &[idle.slot])[0], 0);
        println!("timeout {:?}", start.elapsed());
        let ticks = || {
            std::fs::read_to_string("/proc/self/stat")
                .unwrap()
                .split_whitespace()
                .skip(13)
                .take(2)
                .map(|v| v.parse::<u64>().unwrap())
                .sum::<u64>()
        };
        let before = ticks();
        std::thread::sleep(Duration::from_secs(2));
        println!("idle ticks in 2s {}", ticks() - before);
    }
    d.close().unwrap();
}

#[test]
#[ignore = "attended SIGTERM injection, run alone"]
fn ring_term() {
    assert_eq!(std::env::var("OXN_DOORBELL").as_deref(), Ok("on"));
    let mut d = open();
    ring(&mut d, true);
    assert!(STOP.load(Ordering::Relaxed));
    d.close().unwrap();
}

fn ring(d: &mut Device, inject: bool) {
    let queue = d.alloc(0, 16384).unwrap();
    // SAFETY: allocation outlives all scoped threads. Only the producer writes
    // requests, only CDSP writes acknowledgements. No host non-atomic accesses.
    let words = unsafe { std::slice::from_raw_parts(queue.ptr.cast::<AtomicU32>(), 4096) };
    for word in words.iter().step_by(32) {
        sync_line(word)
    }
    let mut t = Vec::with_capacity(8192);
    std::thread::scope(|scope| {
        let rpc = scope.spawn(|| command(d, 22, &[queue.slot]));
        for i in 0..=8192 {
            let seq = if i == 8192 || STOP.load(Ordering::Relaxed) {
                u32::MAX
            } else {
                i + 1
            };
            let off = (i as usize % 64) * 64;
            let (req, ack) = (&words[off], &words[off + 32]);
            let start = Instant::now();
            req.store(seq, Ordering::Release);
            sync_line(req);
            loop {
                sync_line(ack);
                if ack.load(Ordering::Acquire) == seq {
                    break;
                }
                assert!(start.elapsed() < Duration::from_secs(1), "timeout at {seq}");
            }
            if inject && i == 127 {
                // SAFETY: open installed the atomic-only handler before this thread started.
                assert_eq!(unsafe { libc::raise(libc::SIGTERM) }, 0);
            }
            if seq == u32::MAX {
                break;
            }
            t.push(start.elapsed().as_nanos());
        }
        assert_eq!(rpc.join().unwrap()[0], u32::MAX);
    });
    report("ring", t, 1);
}

const K: usize = 2048;
const N: usize = 512;
const B: usize = K / 256;
const MAX_M: usize = 2048;
const CHUNK: usize = 64;

// Private owned allocations only. No slices escape, no concurrent access.
fn upload(d: &mut Device, src: &[u8]) -> Buf {
    let dst = d.alloc(0, src.len().next_multiple_of(4096)).unwrap();
    // SAFETY: fresh page-rounded mapping at least src.len() bytes long.
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.ptr, src.len()) }
    dst
}

fn put(dst: &mut [u8], offset: usize, v: i32) {
    dst[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
}

fn weights(raw: &[u8]) -> Vec<u8> {
    let mut w = vec![0; N / 32 * B * 11264];
    for (i, block) in raw.as_chunks::<144>().0.iter().enumerate() {
        let col = i / B;
        let n = col % 32;
        let meta = &block[4..16];
        for s in 0..8 {
            let rec = &mut w[((col / 32 * B + i % B) * 8 + s) * 1408..];
            let (scale, min) = if s < 4 {
                (meta[s] & 63, meta[s + 4] & 63)
            } else {
                (
                    (meta[s + 4] & 15) | ((meta[s - 4] >> 6) << 4),
                    (meta[s + 4] >> 4) | ((meta[s] >> 6) << 4),
                )
            };
            let mut sum = 0;
            for k in 0..32 {
                let q = ((block[16 + s / 2 * 32 + k] >> (s % 2 * 4)) & 15) as i32 - 8;
                rec[k / 4 * 128 + n * 4 + k % 4] = q as u8;
                sum += q;
            }
            put(rec, 1024 + 4 * n, -128 * sum);
            put(rec, 1152 + 4 * n, scale.into());
            put(rec, 1280 + 4 * n, min.into());
        }
    }
    w
}

fn activations(dst: &mut [u8], a: &[u8], lanes: usize) {
    dst.fill(0);
    for rec in dst.as_chunks_mut::<18432>().0 {
        rec[..16384].fill(128)
    }
    for (i, block) in a.as_chunks::<292>().0.iter().enumerate() {
        for l in 0..lanes {
            let m = i / B * lanes + l;
            let rec = &mut dst[(m / 64 * B + i % B) * 18432..];
            for s in 0..8 {
                let mut sum = 0;
                for k in (l..32).step_by(lanes) {
                    let q = block[4 + s * 32 + k] as i8;
                    rec[s * 2048 + (m % 64) / 4 * 128 + k * 4 + m % 4] = (q as u8) ^ 128;
                    sum += q as i32;
                }
                put(rec, 16384 + 4 * (s * 64 + m % 64), sum);
            }
        }
    }
}

// Match the eight AArch64 FMA chains and the separate minimum chain.
// Folding on the host avoids any dependency on qf32 rounding.
fn fold(y: &[i32], a: &[u8], w: &[u8], lanes: usize, out: &mut [f32]) {
    for (i, value) in out.iter_mut().enumerate() {
        let m = i / N;
        let n = i % N;
        let mut sums = [0f32; 8];
        let mut min = 0f32;
        for b in 0..B {
            let off = ((m * lanes / 64 * (N / 32) + n / 32) * B + b) * 4096
                + (m * lanes % 64) * 32
                + n % 32;
            let act = &a[(m * B + b) * 292..];
            let scale = f32::from_le_bytes(act[..4].try_into().unwrap());
            let rec = &w[(n * B + b) * 144..];
            let d = tiles::half_to_f32(u16::from_le_bytes([rec[0], rec[1]])) * scale;
            let dm = tiles::half_to_f32(u16::from_le_bytes([rec[2], rec[3]])) * scale;
            let mut corr = 0;
            for l in 0..lanes {
                sums[l] = d.mul_add(y[off + l * 32] as f32, sums[l]);
                corr += y[off + 2048 + l * 32];
            }
            min = (-dm).mul_add(corr as f32, min);
        }
        *value = sums.into_iter().fold(min, |s, v| s + v);
    }
}

#[test]
#[ignore = "attended live CDSP and Q4_K GGUF required"]
fn q4k() {
    assert_eq!(std::env::var("OXN_Q4K_HMX").as_deref(), Ok("on"));
    let f = gguf::Gguf::open(std::env::var("GGUF").unwrap()).unwrap();
    let name = if f.header.architecture() == Some("qwen4exp") {
        "blk.10.ffn_gate_exps.weight"
    } else {
        "blk.1.ffn_gate_exps.weight"
    };
    let t = f.header.tensor(name).unwrap();
    assert_eq!(t.ty, gguf::GgmlType::Q4_K);
    assert_eq!(t.shape[..2], [K as u64, N as u64]);
    let raw = &f.tensor_data(t)[..N * B * 144];
    let mut d = open();
    let w = upload(&mut d, &weights(raw));
    let mut fp = vec![0u8; N * K * 2];
    let mut q8 = vec![0u8; N * K / 32 * 34];
    let mut row = vec![0f32; K];
    for (n, src) in raw.as_chunks::<{ B * 144 }>().0.iter().enumerate() {
        kernels_sys::dequantize_row(QType::Q4K, src, &mut row);
        quantize_act(ActType::Q8_0, &row, &mut q8[n * K / 32 * 34..]);
        for (k, &v) in row.iter().enumerate() {
            let idx =
                ((n / 32 * (K / 32) + k / 32) * 1024 + tiles::wt_elem_idx(k % 32, n % 32)) * 2;
            fp[idx..idx + 2].copy_from_slice(&tiles::f32_to_half(v).to_le_bytes());
        }
    }
    let wf = upload(&mut d, &fp);
    let mut packed = vec![0; tiles::w8_bytes(N, K)];
    tiles::pack_w8_from_q8_0(&mut packed, &q8, N, K, K, None);
    let w8 = upload(&mut d, &packed);
    let layout = tiles::ActLayout::new(MAX_M, K, K);
    let xf = d.alloc(0, layout.bytes()).unwrap();
    let mut a = vec![0; MAX_M * B * 292];
    let mut seed = 42u32;
    for (m, act) in a.as_chunks_mut::<{ B * 292 }>().0.iter_mut().enumerate() {
        for v in &mut row {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = seed as i32 as f32 / 2147483648.;
        }
        quantize_act(ActType::Q8K, &row, act);
        // SAFETY: layout sizes xf, m < MAX_M and row covers exactly K.
        unsafe { tiles::write_act_row(xf.ptr.cast(), &layout, m, 0, &row) }
    }
    let x = d.alloc(0, 8 * B * 18432).unwrap();
    let y = d.alloc(0, 8 * N / 32 * B * 16384).unwrap();
    println!("{name} vtcm={}", d.vtcm_bytes());
    let mut reference = vec![0f32; MAX_M * N];
    for (m, act) in a.as_chunks::<{ B * 292 }>().0.iter().enumerate() {
        for (n, src) in raw.as_chunks::<{ B * 144 }>().0.iter().enumerate() {
            reference[m * N + n] = kernels_sys::vec_dot_generic(QType::Q4K, K, src, act);
        }
    }
    for m in [16usize, 32, 64, 256, 2048] {
        for (buf, flags) in [(wf, 0), (w8, crate::GF_W8)] {
            let args = GemmArgs {
                x_slot: xf.slot,
                w_slot: buf.slot,
                y_slot: y.slot,
                t: m.next_multiple_of(32) as u32,
                k: K as u32,
                o: N as u32,
                flags,
                ..Default::default()
            };
            d.gemm(0, &args).unwrap();
            let mut measurements = (0..5)
                .map(|_| d.gemm(0, &args).unwrap())
                .collect::<Vec<_>>();
            measurements.sort_by_key(|s| s.pcycles);
            let st = measurements[2];
            println!(
                "m={m} flags={flags} cycles={} tok/s={:.0}",
                st.pcycles,
                m as f64 / st.wall_s
            );
        }
        for lanes in [1, 8] {
            let mut result = vec![0f32; m * N];
            let mut cycles = [0u64; 3];
            let start = Instant::now();
            for (i, out) in result.chunks_mut(CHUNK * N).enumerate() {
                if STOP.load(Ordering::Relaxed) {
                    return;
                }
                let act = &a[i * CHUNK * B * 292..][..out.len() / N * B * 292];
                let rows = (out.len() / N * lanes).div_ceil(64);
                // SAFETY: rows <= 8. Exclusive host fill ends before RPC.
                activations(
                    unsafe { std::slice::from_raw_parts_mut(x.ptr, rows * B * 18432) },
                    act,
                    lanes,
                );
                let rsp = command(
                    &mut d,
                    21,
                    &[
                        x.slot,
                        w.slot,
                        y.slot,
                        rows as u32,
                        (N / 32) as u32,
                        B as u32,
                        lanes as u32,
                    ],
                );
                for j in 0..3 {
                    cycles[j] += u64::from(rsp[j]);
                }
                // SAFETY: DSP DMA is complete. y is page aligned, sized for eight tiles of rows.
                fold(
                    unsafe { std::slice::from_raw_parts(y.ptr.cast(), y.len / 4) },
                    act,
                    raw,
                    lanes,
                    out,
                );
            }
            let rate = m as f64 / start.elapsed().as_secs_f64();
            let bad = result
                .iter()
                .zip(&reference)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            println!("m={m} lanes={lanes} cycles={cycles:?} tok/s={rate:.1} bad={bad}/{} first={} ref={}",result.len(),result[0],reference[0]);
            if lanes == 8 {
                assert_eq!(bad, 0)
            }
        }
    }
    d.close().unwrap();
}

#[inline]
fn f32_to_f16_bits(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | if man != 0 { 0x7e00 } else { 0x7c00 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut hm = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && hm & 1 != 0) {
            hm += 1;
        }
        return sign | hm as u16;
    }
    let hm = man >> 13;
    let rem = man & 0x1fff;
    let mut h = sign | ((e as u16) << 10) | hm as u16;
    if rem > 0x1000 || (rem == 0x1000 && hm & 1 != 0) {
        h += 1;
    }
    h
}

#[test]
#[ignore = "attended live CDSP v73 async doorbell overlap + stress benchmark"]
fn async_stream_overlap_and_stress() {
    let mut d = open();
    assert!(d.supports_stream(), "skeleton lacks OXN_CAP_STREAM");
    d.prefill_stream(true);
    assert!(d.stream_ready(0), "stream ring not active");

    let t = 128u32;
    let k = 2048u32;
    let o = 4096u32;
    let x_bytes = (t * k * 2) as usize;
    let w_bytes = (o * k * 2) as usize;
    let y_bytes = (t * o * 2) as usize;
    let x = d.alloc(0, x_bytes.next_multiple_of(4096)).unwrap();
    let w = d.alloc(0, w_bytes.next_multiple_of(4096)).unwrap();
    let y = d.alloc(0, y_bytes.next_multiple_of(4096)).unwrap();

    // Populate deterministic finite FP16 inputs.
    unsafe {
        let xp = std::slice::from_raw_parts_mut(x.ptr.cast::<u16>(), (t * k) as usize);
        let wp = std::slice::from_raw_parts_mut(w.ptr.cast::<u16>(), (o * k) as usize);
        for (i, v) in xp.iter_mut().enumerate() {
            let f = ((i % 97) as f32 - 48.0) * 0.015625;
            *v = f32_to_f16_bits(f);
        }
        for (i, v) in wp.iter_mut().enumerate() {
            let f = ((i % 89) as f32 - 44.0) * 0.0078125;
            *v = f32_to_f16_bits(f);
        }
    }
    let args = GemmArgs {
        x_slot: x.slot,
        w_slot: w.slot,
        y_slot: y.slot,
        t,
        k,
        o,
        flags: crate::GF_YCOL,
        ..Default::default()
    };

    // Warmup + synchronous 0-ULP reference output.
    let ref_stats = d.gemm(0, &args).unwrap();
    let y_ref = unsafe { std::slice::from_raw_parts(y.ptr, y_bytes).to_vec() };
    println!(
        "ref sync gemm {t}x{k}x{o}: wall={:.3}ms dsp_us={}",
        ref_stats.wall_s * 1e3,
        ref_stats.dsp_us
    );

    // Clear Y, run one async op, verify 0-ULP bit-identical output + overlapping output refusal.
    unsafe { std::ptr::write_bytes(y.ptr, 0, y_bytes) };
    d.stream_submit_gemm(0, &args).unwrap();
    assert!(!d.stream_ready(0), "ready must be false while in flight");
    assert!(
        d.stream_submit_gemm(0, &args).is_err(),
        "overlapping output must be refused until completion"
    );
    let _ = d.stream_wait_stats(0).unwrap();
    assert!(d.stream_ready(0));
    let y_async = unsafe { std::slice::from_raw_parts(y.ptr, y_bytes) };
    assert_eq!(
        y_async,
        y_ref.as_slice(),
        "async GEMM must be 0-ULP bit-identical"
    );

    // Measure pure async stream_submit dispatch latency across 200 back-to-back ops.
    let mut submit_ns = Vec::with_capacity(200);
    let mut dsp_us = Vec::with_capacity(200);
    let mut poll_hits = 0usize;
    for i in 0..200 {
        let t0 = Instant::now();
        d.stream_submit_gemm(0, &args).unwrap();
        submit_ns.push(t0.elapsed().as_nanos());
        // Poll once immediately to prove non-blocking, then wait.
        let stats = if let Some(s) = d.stream_poll_stats(0).unwrap() {
            poll_hits += 1;
            s
        } else {
            d.stream_wait_stats(0).unwrap()
        };
        dsp_us.push(stats.dsp_us as u128);
        if i == 100 {
            // Exercise >50ms DSP idle timeout restart race.
            std::thread::sleep(Duration::from_millis(80));
        }
    }
    report("async_submit_ns", submit_ns, 1);
    report("async_dsp_us", dsp_us, 1);
    println!("stress 200 ops complete (immediate_poll_hits={poll_hits})");
    let y_after = unsafe { std::slice::from_raw_parts(y.ptr, y_bytes) };
    assert_eq!(
        y_after,
        y_ref.as_slice(),
        "post-stress GEMM must be 0-ULP bit-identical"
    );

    // Measure real physical Hexagon v73 + 6-core Oryon CPU overlap!
    let n_cpu = 6usize;
    let m_cpu = 256usize;
    let k_cpu = 256usize;
    let a_cpu: Vec<f32> = (0..m_cpu * k_cpu)
        .map(|i| ((i % 127) as f32 - 63.0) * 0.01)
        .collect();
    let b_cpu: Vec<f32> = (0..n_cpu * m_cpu * k_cpu)
        .map(|i| ((i % 113) as f32 - 56.0) * 0.01)
        .collect();
    let cpu_work = |iters: usize| -> f32 {
        std::thread::scope(|sc| {
            let mut hs = Vec::with_capacity(n_cpu);
            for tid in 0..n_cpu {
                let a = &a_cpu;
                let b = &b_cpu[tid * m_cpu * k_cpu..(tid + 1) * m_cpu * k_cpu];
                hs.push(sc.spawn(move || {
                    let mut acc = 0.0f32;
                    for _ in 0..iters {
                        for r in 0..m_cpu {
                            let row_a = &a[r * k_cpu..(r + 1) * k_cpu];
                            let row_b = &b[r * k_cpu..(r + 1) * k_cpu];
                            let mut s = 0.0f32;
                            for c in 0..k_cpu {
                                s += row_a[c] * row_b[c];
                            }
                            acc += s;
                        }
                    }
                    std::hint::black_box(acc)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        })
    };

    // Calibrate CPU workload duration to roughly match T_dsp (~1-3ms).
    let mut t_dsp_samples = Vec::with_capacity(15);
    for _ in 0..15 {
        let t0 = Instant::now();
        d.stream_submit_gemm(0, &args).unwrap();
        let _ = d.stream_wait_stats(0).unwrap();
        t_dsp_samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    t_dsp_samples.sort_by(f64::total_cmp);
    let t_dsp_med = t_dsp_samples[t_dsp_samples.len() / 2];

    let _ = cpu_work(2);
    let tc0 = Instant::now();
    let _ = cpu_work(4);
    let cal_us = tc0.elapsed().as_secs_f64() * 1e6;
    let iters = ((t_dsp_med / (cal_us / 4.0)).round() as usize).clamp(1, 200);

    // Measure standalone CPU, standalone DSP (warm), and concurrent DSP+CPU!
    let mut t_cpu_s = Vec::with_capacity(15);
    let mut t_dsp_s = Vec::with_capacity(15);
    let mut t_conc_s = Vec::with_capacity(15);
    let mut submit_ov_ns = Vec::with_capacity(15);
    for _ in 0..15 {
        let c0 = Instant::now();
        let _ = cpu_work(iters);
        t_cpu_s.push(c0.elapsed().as_secs_f64() * 1e6);

        let d0 = Instant::now();
        d.stream_submit_gemm(0, &args).unwrap();
        let _ = d.stream_wait_stats(0).unwrap();
        t_dsp_s.push(d0.elapsed().as_secs_f64() * 1e6);

        let o0 = Instant::now();
        d.stream_submit_gemm(0, &args).unwrap();
        submit_ov_ns.push(o0.elapsed().as_nanos());
        let _ = cpu_work(iters);
        let _ = d.stream_wait_stats(0).unwrap();
        t_conc_s.push(o0.elapsed().as_secs_f64() * 1e6);
    }
    t_cpu_s.sort_by(f64::total_cmp);
    t_dsp_s.sort_by(f64::total_cmp);
    t_conc_s.sort_by(f64::total_cmp);
    submit_ov_ns.sort_unstable();
    let t_cpu = t_cpu_s[7];
    let t_dsp = t_dsp_s[7];
    let t_conc = t_conc_s[7];
    let eff = ((t_dsp + t_cpu - t_conc) / t_dsp.min(t_cpu)) * 100.0;
    println!(
        "OVERLAP (6c Oryon + Hexagon v73 GEMM {t}x{k}x{o}, iters={iters}): \
         submit_med={}ns T_dsp={t_dsp:.1}us T_cpu={t_cpu:.1}us T_seq={:.1}us T_conc={t_conc:.1}us overlap_eff={eff:.1}%",
        submit_ov_ns[7],
        t_dsp + t_cpu,
    );
    let y_ov = unsafe { std::slice::from_raw_parts(y.ptr, y_bytes) };
    assert_eq!(
        y_ov,
        y_ref.as_slice(),
        "overlapped GEMM must be 0-ULP bit-identical"
    );
    assert!(eff > 80.0, "overlap efficiency {eff:.1}% <= 80%");

    d.prefill_stream(false);
    d.close().unwrap();
}

#[test]
#[ignore = "attended live CDSP v73 OXN_OP_VTCM_DRAFT stream vs FastRPC benchmark"]
fn vtcm_draft_stream_and_preserve() {
    use crate::vdraft::{
        pack_matrix_f32, OxvdPack, VDRAFT_D, VDRAFT_MATRICES, VDRAFT_NORMS, VDRAFT_PAYLOAD_BYTES,
        VDRAFT_TARGET_H_BYTES, VDRAFT_VOCAB,
    };
    let mut payload = vec![0u8; VDRAFT_PAYLOAD_BYTES];
    let mut state: u32 = 0x9e37_79b9;
    let mut next_f32 = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    for m in &VDRAFT_MATRICES {
        let inv = 1.0 / (m.cols as f32).sqrt();
        let mut w = vec![0.0f32; m.rows * m.cols];
        for v in &mut w {
            *v = next_f32() * inv;
        }
        let packed = pack_matrix_f32(&w, m.rows, m.cols).unwrap();
        payload[m.weights_off..m.weights_off + packed.len()].copy_from_slice(&packed);
    }
    for n in 0..VDRAFT_NORMS {
        let base = crate::vdraft::VDRAFT_PACKED_BYTES + n * VDRAFT_D * 4;
        for i in 0..VDRAFT_D {
            payload[base + i * 4..base + (i + 1) * 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
    }
    let mut vocab = [0u32; VDRAFT_VOCAB];
    for (i, v) in vocab.iter_mut().enumerate() {
        *v = i as u32;
    }
    let pack = OxvdPack::from_payload_and_vocab(&payload, vocab).unwrap();

    let mut d = open();
    assert!(d.has_vtcm_draft(), "skeleton lacks OXN_CAP_VTCM_DRAFT");
    assert!(d.supports_stream(), "skeleton lacks OXN_CAP_STREAM");
    let wbuf = d
        .alloc(0, VDRAFT_PAYLOAD_BYTES.next_multiple_of(4096))
        .unwrap();
    let hbuf = d.alloc(0, 4096 * 2).unwrap();
    let cbuf = d.alloc(0, 4096).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(pack.payload.as_ptr(), wbuf.ptr, VDRAFT_PAYLOAD_BYTES);
        let hp = std::slice::from_raw_parts_mut(hbuf.ptr.cast::<u16>(), VDRAFT_TARGET_H_BYTES / 2);
        for (i, v) in hp.iter_mut().enumerate() {
            *v = f32_to_f16_bits(((i % 53) as f32 - 26.0) * 0.03125);
        }
        // Single ECHO command in cbuf for ECHO-only batch preservation test.
        let mut echo = [0u8; 64];
        put(&mut echo, 0, 1);
        put(&mut echo, 4, 3);
        put(&mut echo, 8, 42);
        std::ptr::copy_nonoverlapping(echo.as_ptr(), cbuf.ptr, 64);
    }

    let load = d
        .vtcm_draft_load(
            0,
            wbuf.slot,
            0,
            VDRAFT_PAYLOAD_BYTES as u32,
            Some(pack.checksum),
        )
        .unwrap();
    println!(
        "vdraft load: crc=0x{:08x} dsp_us={} wall={:.3}ms",
        load.crc,
        load.dsp_us,
        load.wall_s * 1e3
    );

    // 1. ECHO-only batch must preserve the resident VTCM draft bank!
    let echo_rsp = command(&mut d, 17, &[cbuf.slot, 0, 1, 0]);
    assert_eq!(echo_rsp[7], 42);
    let crc = d.vtcm_draft_crc(0).unwrap();
    assert!(
        crc.ok,
        "ECHO-only batch must preserve resident VTCM draft bank!"
    );
    assert_eq!(crc.live_crc, pack.checksum);
    println!(
        "vdraft preserve after ECHO-only batch: OK (crc=0x{:08x})",
        crc.live_crc
    );

    // 2. Benchmark 4-step draft via blocking FastRPC (prefill_stream=false).
    d.prefill_stream(false);
    let _ = d.vtcm_draft_reset_kv(0).unwrap();
    let ref_step = d
        .vtcm_draft_step(0, hbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 4, 7)
        .unwrap();
    let mut rpc_us = Vec::with_capacity(64);
    let mut rpc_dsp = Vec::with_capacity(64);
    for _ in 0..64 {
        let _ = d.vtcm_draft_reset_kv(0).unwrap();
        let t0 = Instant::now();
        let st = d
            .vtcm_draft_step(0, hbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 4, 7)
            .unwrap();
        rpc_us.push(t0.elapsed().as_nanos());
        rpc_dsp.push(st.dsp_us as u128);
        assert_eq!(st.tokens, ref_step.tokens);
        assert_eq!(
            st.logits.map(f32::to_bits),
            ref_step.logits.map(f32::to_bits)
        );
    }

    // 3. Benchmark 4-step draft via OXN_OP_STREAM doorbell (prefill_stream=true).
    d.prefill_stream(true);
    let _ = d.vtcm_draft_reset_kv(0).unwrap();
    let warm = d
        .vtcm_draft_step(0, hbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 4, 7)
        .unwrap();
    assert_eq!(warm.tokens, ref_step.tokens);
    assert_eq!(
        warm.logits.map(f32::to_bits),
        ref_step.logits.map(f32::to_bits)
    );
    let mut stm_us = Vec::with_capacity(64);
    let mut stm_dsp = Vec::with_capacity(64);
    for _ in 0..64 {
        let _ = d.vtcm_draft_reset_kv(0).unwrap();
        let t0 = Instant::now();
        let st = d
            .vtcm_draft_step(0, hbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 4, 7)
            .unwrap();
        stm_us.push(t0.elapsed().as_nanos());
        stm_dsp.push(st.dsp_us as u128);
        assert_eq!(st.tokens, ref_step.tokens);
        assert_eq!(
            st.logits.map(f32::to_bits),
            ref_step.logits.map(f32::to_bits)
        );
    }
    report("vdraft_4step_fastrpc_ns", rpc_us, 1);
    report("vdraft_4step_fastrpc_dsp_us", rpc_dsp, 1);
    report("vdraft_4step_stream_ns", stm_us, 1);
    report("vdraft_4step_stream_dsp_us", stm_dsp, 1);

    // 4. Also test async submit/wait on OXN_VDRAFT_STEP with 0-ULP parity!
    let _ = d.vtcm_draft_reset_kv(0).unwrap();
    d.stream_submit_vtcm_draft_step(0, hbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 4, 7)
        .unwrap();
    let ast = d.stream_wait_vtcm_draft_step(0, 4).unwrap();
    assert_eq!(ast.tokens, ref_step.tokens);
    assert_eq!(
        ast.logits.map(f32::to_bits),
        ref_step.logits.map(f32::to_bits)
    );
    println!(
        "vdraft async stream_submit/wait 4-step parity: EXACT (toks={:?})",
        ast.tokens
    );

    d.prefill_stream(false);
    d.close().unwrap();
}

#[test]
#[ignore = "attended VAE HMX and HVX parity"]
fn vae_readout() {
    use crate::linear::{NpuConfig, NpuCtx, VaeBand};
    const OUT_BYTES: usize = 8 << 20;
    let mut ctx = NpuCtx::new(
        Box::new(open()),
        NpuConfig {
            budget_bytes: 1 << 26,
            kc_max: 0,
            ycol: true,
            pack_threads: 1,
            cpu_rows_pct: 0,
            weights: crate::wfmt::WFmt::W8,
            max_blob_bytes: 0,
            audit: false,
            act_bytes: 10 << 20,
            out_bytes: OUT_BYTES,
        },
    )
    .unwrap();
    for (k, width) in [(128, 64), (256, 128), (128, 1024), (512, 256)] {
        let mut weights = vec![0u8; (9 * k + 24) * k];
        for c in 0..k {
            let i = 4 * k + c;
            weights[(c / 32 * 9 * k + i) / 4 * 128 + c % 32 * 4 + i % 4] = 1;
            for pass in 0..3 {
                let pos = 9 * k * k + c / 32 * 768 + pass * 256 + c % 32 * 4;
                weights[pos..pos + 4]
                    .copy_from_slice(&(((24 - 8 * pass) as u32) << 10).to_le_bytes());
                weights[pos + 128..pos + 132].copy_from_slice(&(-128i32).to_le_bytes());
            }
        }
        let pitch = width * k;
        let (.., count) = ctx
            .vae_band(
                (width, 3, true),
                k,
                VaeBand::Same,
                Some(&weights),
                |input| {
                    for (b, buf) in input.chunks_exact_mut(10 * pitch + 8 * k).enumerate() {
                        for i in 0..10 * width {
                            for c in 0..k {
                                let off = (i / 64 * k / 32 + c / 32) * 2048
                                    + i % 64 / 4 * 128
                                    + c % 32 * 4
                                    + i % 4;
                                buf[off] = (i % 64 + 64 + b * 4) as u8;
                            }
                        }
                        for c in 0..k {
                            let base = 10 * pitch + c * 4;
                            buf[base..base + 4].copy_from_slice(&2f32.to_le_bytes());
                            buf[base + 4 * k..base + 4 * k + 4]
                                .copy_from_slice(&(c as f32).to_le_bytes());
                        }
                    }
                    Ok(())
                },
                |output| {
                    for (i, bytes) in output.as_chunks::<2>().0.iter().enumerate() {
                        let value = tiles::half_to_f32(u16::from_le_bytes(*bytes));
                        let expected = 2. * ((i / k % 64 + 4 * (i / (8 * pitch))) as f32 - 64.)
                            + (i % k) as f32;
                        assert!(
                            (value - expected).abs() <= 0.0001,
                            "k={k} width={width} index={i} value={value} expected={expected}"
                        );
                    }
                },
            )
            .unwrap();
        assert!(count >= 2);
        // Identity filter with alternating channels and pixel lanes. Check
        // the complete fused wire layout, including both DMA destinations.
        for kind in [
            VaeBand::Norm,
            VaeBand::NormResidual,
            VaeBand::NormStats,
            VaeBand::ResAct,
        ] {
            let graph = matches!(kind, VaeBand::NormStats | VaeBand::ResAct);
            let row_bytes = 2 * pitch + usize::from(graph) * 8 * k;
            let stride = kind.input_bytes(pitch, k, true);
            let value = |i: usize| ((i / k % 11) as f32 - 5.) * 0.25;
            let coeff = |c: usize| if c.is_multiple_of(2) { 1.0f32 } else { -0.5 };
            let add = |i: usize| {
                if matches!(kind, VaeBand::NormResidual | VaeBand::ResAct) {
                    (i % 7) as f32 * 0.125
                } else {
                    0.
                }
            };
            let prepare = |input: &mut [u8]| {
                for band in input.chunks_exact_mut(stride) {
                    band.fill(0);
                    let (raw, rest) = band.split_at_mut(20 * pitch);
                    let (params, res) = rest.split_at_mut((if graph { 16 } else { 12 }) * k + 128);
                    for (i, dst) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        *dst = tiles::f32_to_half(value(i)).to_le_bytes();
                    }
                    for c in 0..k {
                        params[4 * c..][..4].copy_from_slice(&1f32.to_le_bytes());
                        if graph {
                            let j = c / 64 * 64 + c % 2 * 32 + c % 64 / 2;
                            params[8 * k + 4 * j..][..4].copy_from_slice(&coeff(c).to_le_bytes());
                            params[12 * k + 4 * j..][..4].copy_from_slice(&0.25f32.to_le_bytes());
                            continue;
                        }
                        params[8 * k + 2 * c..][..2]
                            .copy_from_slice(&tiles::f32_to_half(coeff(c)).to_le_bytes());
                        params[10 * k + 2 * c..][..2]
                            .copy_from_slice(&tiles::f32_to_half(0.25).to_le_bytes());
                    }
                    for (i, dst) in res.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        *dst = tiles::f32_to_half(add(i)).to_le_bytes();
                    }
                }
                Ok(())
            };
            let consume = |output: &[u8]| {
                for (r, row) in output.chunks_exact(row_bytes).enumerate() {
                    let (data, stats) = row.split_at(2 * pitch);
                    let mut sums = vec![0f32; 2 * k];
                    for (j, dst) in data.as_chunks::<2>().0.iter().enumerate() {
                        let i = r % 8 * pitch + j;
                        let got = tiles::half_to_f32(u16::from_le_bytes(*dst));
                        sums[i % k] += got;
                        sums[k + i % k] += got * got;
                        let v = value(i + pitch) * coeff(i % k) + 0.25;
                        let expected = v / (1. + (-v).exp()) + add(i);
                        assert!(
                            (got - expected).abs() < 0.009,
                            "{kind:?} k={k} width={width} i={i} got={got} expected={expected}"
                        );
                    }
                    for (word, expected) in stats.as_chunks::<4>().0.iter().zip(sums) {
                        let actual = f32::from_le_bytes(*word);
                        assert!(
                            (actual - expected).abs() < 0.001 * expected.abs().max(1.),
                            "{kind:?} row={r} expected={expected} got={actual}"
                        );
                    }
                }
            };
            let (_, count) = ctx
                .vae_band((width, 2, true), k, kind, Some(&weights), prepare, consume)
                .unwrap();
            assert_eq!(count, 2.min(OUT_BYTES / (8 * row_bytes)));
        }
    }
    // Each folded phase selects the same source pixel and adds its own bias.
    // Two bands exercise simultaneous input prefetch and ping-pong output
    // at K=128 and K=256, and the single output slot at K=512.
    for (k, width) in [(128, 1024), (256, 512), (512, 256)] {
        let kind = VaeBand::Up2xPhase;
        let pitch = width * k;
        let rows = kind.rows(pitch);
        let weight_bytes = 16 * k * k;
        let mut weights = vec![0u8; weight_bytes + 96 * k];
        for phase in 0..4 {
            for c in 0..k {
                let oc = phase * k + c;
                let i = (3 - phase) * k + c;
                weights[(oc / 32 * 4 * k + i) / 4 * 128 + c % 32 * 4 + i % 4] = 1;
                for pass in 0..3 {
                    let pos = weight_bytes + oc / 32 * 768 + pass * 256 + c % 32 * 4;
                    weights[pos..][..4]
                        .copy_from_slice(&(((24 - 8 * pass) as u32) << 10).to_le_bytes());
                    weights[pos + 128..][..4].copy_from_slice(&(-128i32).to_le_bytes());
                }
            }
        }
        let value = |band, y, x| band * 31 + y * 3 + x % 17;
        let prepare = |input: &mut [u8]| {
            for (band, buf) in input
                .chunks_exact_mut(kind.input_bytes(pitch, k, true))
                .enumerate()
            {
                let (packed, params) = buf.split_at_mut((rows + 2) * pitch);
                for px in 0..(rows + 2) * width {
                    for c in 0..k {
                        let off = (px / 64 * k / 32 + c / 32) * 2048
                            + px % 64 / 4 * 128
                            + c % 32 * 4
                            + px % 4;
                        packed[off] = 128 + value(band, px / width, px % width) as u8;
                    }
                }
                for oc in 0..4 * k {
                    params[4 * oc..][..4].copy_from_slice(&1f32.to_le_bytes());
                    let bias = (oc / k * 64 + oc % k % 23) as f32;
                    params[16 * k + 4 * oc..][..4].copy_from_slice(&bias.to_le_bytes());
                }
            }
            Ok(())
        };
        let consume = |output: &[u8]| {
            for (r, row) in output.chunks_exact(4 * pitch).enumerate() {
                let band = r / (2 * rows);
                let y = r % (2 * rows);
                for (i, bytes) in row.as_chunks::<2>().0.iter().enumerate() {
                    let x = i / k;
                    let phase = (y % 2) * 2 + x % 2;
                    let expected = (value(band, y / 2 + 1, x / 2) + phase * 64 + i % k % 23) as f32;
                    let got = tiles::half_to_f32(u16::from_le_bytes(*bytes));
                    assert_eq!(got, expected, "{kind:?} k={k} width={width} row={r} i={i}");
                }
            }
        };
        let (_, count) = ctx
            .vae_band((width, 2, true), k, kind, Some(&weights), prepare, consume)
            .unwrap();
        assert_eq!(count, 2);
    }
}
