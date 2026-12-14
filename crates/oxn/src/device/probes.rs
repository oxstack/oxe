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
