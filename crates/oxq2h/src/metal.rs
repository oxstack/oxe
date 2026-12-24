//! Resident macOS backend for prompt-free expert records.
use super::{stride, Coding, Expert, Profile, Projection, Rank, Result, Weights, HEADER};
use std::{ffi::c_void, ptr::NonNull};

#[repr(C)]
#[derive(Clone, Copy)]
struct Shape {
    k: u32,
    hi: u32,
    lo: u32,
    gated: u32,
    coding: u32,
}

unsafe extern "C" {
    fn oxq_create(source: *const u8) -> *mut c_void;
    fn oxq_destroy(c: *mut c_void);
    fn oxq_pack(
        c: *mut c_void,
        w: *const f32,
        ids: *const u32,
        k: u32,
        n: u32,
        down: bool,
        q4: bool,
        gains: *const f32,
        out: *mut u8,
    ) -> bool;
    fn oxq_load(c: *mut c_void, s: Shape, src: *const *const u8, count: u32) -> *mut c_void;
    fn oxq_unload(w: *mut c_void);
    fn oxq_run(
        c: *mut c_void,
        w: *mut c_void,
        x: *const f32,
        m: u32,
        exact: bool,
        out: *mut f32,
    ) -> f64;
}

/// Owns the queue, specialized pipelines and reusable activation scratch.
pub struct Metal(NonNull<c_void>);
/// Independent aligned copy of a validated expert on the default device.
pub struct Resident {
    ptr: NonNull<c_void>,
    k: usize,
    count: usize,
}

impl Drop for Metal {
    fn drop(&mut self) {
        // SAFETY: unique ownership of a successful oxq_create.
        unsafe { oxq_destroy(self.0.as_ptr()) }
    }
}
impl Drop for Resident {
    fn drop(&mut self) {
        // SAFETY: unique ownership of a successful oxq_load.
        unsafe { oxq_unload(self.ptr.as_ptr()) }
    }
}

fn supported(k: usize, n: usize) -> Result<()> {
    if k > 4096 || !k.is_multiple_of(32) || n > 4096 {
        return Err("Metal requires K divisible by 32 and both dimensions <=4096");
    }
    Ok(())
}

impl Metal {
    pub fn new() -> Result<Self> {
        use crate::trellis::{block_signs, BOOK};
        use std::fmt::Write;
        let mut book = String::new();
        for [a, b, c, d] in BOOK {
            write!(book, "char4({a},{b},{c},{d}),").unwrap();
        }
        let mut signs = [0u32; 8];
        for (i, flip) in block_signs().take(256).enumerate() {
            signs[i / 32] |= u32::from(flip) << (i % 32);
        }
        let mut norms = String::new();
        for level in 0..=8 {
            let scale = 1. / ((16 << level) as f32).sqrt();
            write!(norms, "{scale:?}f,").unwrap();
        }
        let source = concat!(include_str!("../csrc/oxq2h.metal"), "\0")
            .replace("/*BOOK*/", &book)
            .replace("/*SIGNS*/", &signs.map(|s| format!("{s}u")).join(","))
            .replace("/*NORMS*/", &norms);
        // SAFETY: compilation consumes the NUL-terminated source synchronously.
        NonNull::new(unsafe { oxq_create(source.as_ptr()) })
            .map(Self)
            .ok_or("Metal unavailable or shader compilation failed")
    }

    /// Identity metric only. Ranking and ordered initial RMS stay on CPU.
    pub fn pack(
        &mut self,
        w: &Weights<'_>,
        profile: Profile,
        rank: Rank,
        fingerprint: [u8; 32],
    ) -> Result<Vec<u8>> {
        self.pack_coded(w, profile, rank, fingerprint, Coding::Legacy)
    }

    /// Identity metric. VQ uses the CPU for the eight signed Q4 trials.
    pub fn pack_coded(
        &mut self,
        w: &Weights<'_>,
        profile: Profile,
        rank: Rank,
        fingerprint: [u8; 32],
        coding: Coding,
    ) -> Result<Vec<u8>> {
        if coding == Coding::Trellis {
            return Err("Metal packing does not support the Trellis beam");
        }
        let k = w.k;
        supported(k, w.up.len().checked_div(k).ok_or("zero K")?)?;
        w.pack_impl(
            profile,
            rank,
            fingerprint,
            coding,
            |_, _, _, _| None,
            |ids, gains, q4, out| {
                let vq = coding == Coding::Vq;
                if vq && q4 {
                    return Ok(false);
                }
                let group: Vec<_> = ids.iter().map(|&i| i as u32).collect();
                let n = group.len();
                for (matrix, kind) in [
                    (w.gate, Projection::Gate),
                    (Some(w.up), Projection::Up),
                    (Some(w.down), Projection::Down),
                ] {
                    let down = matches!(kind, Projection::Down);
                    let Some(data) = matrix else { continue };
                    let at = out.len();
                    let (rows, width) = if down { (k, n) } else { (n, k) };
                    out.resize(at + rows * stride(width, q4), 0);
                    // SAFETY: rank validated all matrix extents and indices. Both
                    // dimensions <=4096 bound native offsets. There is
                    // one gain per id. The bridge copies
                    // rows to owned slots and writes exactly rows*stride bytes.
                    if !unsafe {
                        oxq_pack(
                            self.0.as_ptr(),
                            data.as_ptr(),
                            group.as_ptr(),
                            k as u32,
                            n as u32,
                            down,
                            q4,
                            if vq { gains.as_ptr() } else { std::ptr::null() },
                            out[at..].as_mut_ptr(),
                        )
                    } {
                        return Err("Metal packing failed");
                    }
                    if vq && matches!(kind, Projection::Up) {
                        for (row, gain) in out[at..].chunks_exact_mut(stride(k, false)).zip(gains) {
                            super::balance_up(row, *gain, w.gate.is_some())?;
                        }
                    }
                }
                Ok(true)
            },
        )
    }

    /// Requires both rate groups, K divisible by 32 and K,N <= 4096.
    pub fn load(&self, e: &Expert<'_>) -> Result<Resident> {
        self.load_batch(&[e])
    }

    /// Load up to 256 experts sharing the same coding and live layout, with at most
    /// 128 MiB of records and 256 MiB of resident buffers. All experts receive the same tokens.
    pub fn load_batch(&self, experts: &[&Expert<'_>]) -> Result<Resident> {
        let e = *experts.first().ok_or("empty batch")?;
        if experts.len() > 256
            || experts.len() * e.bytes.len() > 128 << 20
            || experts.iter().any(|v| {
                v.coding != e.coding || (v.k, v.live, v.hi, v.gate) != (e.k, e.live, e.hi, e.gate)
            })
        {
            return Err("incompatible or oversized Metal batch");
        }
        supported(e.k, e.live)?;
        let sources: Vec<_> = experts.iter().map(|v| v.bytes[HEADER..].as_ptr()).collect();
        if e.hi == 0 || e.live == e.hi {
            return Err("Metal requires both rate groups");
        }
        let s = Shape {
            k: e.k as u32,
            hi: e.hi as u32,
            lo: (e.live - e.hi) as u32,
            gated: e.gate as u32,
            coding: match e.coding {
                Coding::Legacy => 0,
                Coding::Vq => 1,
                Coding::Trellis => 2,
            },
        };
        // SAFETY: Expert::open validated the complete payload for s. Native
        // allocations copy its rows and retain no pointer into the record.
        let ptr = NonNull::new(unsafe {
            oxq_load(self.0.as_ptr(), s, sources.as_ptr(), sources.len() as u32)
        })
        .ok_or("Metal upload failed")?;
        Ok(Resident {
            ptr,
            k: e.k,
            count: sources.len(),
        })
    }

    /// Parallel reductions can differ from the CPU by rounding.
    /// Token-major M x K input, M in 1..=8. Output is [experts,M,K].
    pub fn forward(&mut self, e: &Resident, input: &[f32]) -> Result<Vec<f32>> {
        self.run(e, input, false).map(|p| p.0)
    }

    /// Preserve CPU FMA and reduction order. SwiGLU evaluates the pointwise
    /// activation on the host to use the same expf as Expert::forward_fp32.
    pub fn forward_exact(&mut self, e: &Resident, input: &[f32]) -> Result<Vec<f32>> {
        self.run(e, input, true).map(|p| p.0)
    }

    fn run(&mut self, e: &Resident, input: &[f32], exact: bool) -> Result<(Vec<f32>, f64)> {
        let k = e.k;
        let m = input.len() / k;
        if !(1..=8).contains(&m) || input.len() != m * k {
            return Err("invalid Metal batch");
        }
        let mut out = vec![0.; input.len() * e.count];
        // SAFETY: live resident handles share K, input holds M*K floats,
        // output holds count*M*K floats. The call waits for completion before returning.
        let seconds = unsafe {
            oxq_run(
                self.0.as_ptr(),
                e.ptr.as_ptr(),
                input.as_ptr(),
                m as u32,
                exact,
                out.as_mut_ptr(),
            )
        };
        if seconds < 0. {
            return Err("Metal dispatch failed");
        }
        Ok((out, seconds))
    }
}

#[test]
fn full_experts() {
    use std::time::Instant;
    let mut gpu = Metal::new().unwrap();
    let mut seed = 123u32;
    let mut random = |n: usize, scale: f32| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648. * scale
            })
            .collect::<Vec<_>>()
    };
    for (k, n, gate) in [(4096, 768, false), (2048, 512, true)] {
        let scale = 1. / (k as f32).sqrt();
        let gate_data = gate.then(|| random(n * k, scale));
        let w = Weights {
            k,
            up: &random(n * k, scale),
            down: &random(n * k, 1. / (n as f32).sqrt()),
            gate: gate_data.as_deref(),
        };
        let x = random(8 * k, 1.);
        for profile in [Profile::Titan32, Profile::Titan48] {
            for coding in [Coding::Legacy, Coding::Vq, Coding::Trellis] {
                println!("{k}x{n} {profile:?} {coding:?}");
                let pack = || {
                    w.pack_coded(profile, Rank::Sum, [3; 32], coding, |_, _, _, _| None)
                        .unwrap()
                };
                let start = Instant::now();
                let reference = pack();
                let elapsed = start.elapsed().as_secs_f64();
                let cpu = Expert::open(&reference, [3; 32]).unwrap();
                let pack_gpu =
                    |gpu: &mut Metal| gpu.pack_coded(&w, profile, Rank::Sum, [3; 32], coding);
                let record = if coding == Coding::Trellis {
                    assert!(pack_gpu(&mut gpu).is_err());
                    reference.clone()
                } else {
                    let record = pack_gpu(&mut gpu).unwrap();
                    assert_eq!(record.len(), reference.len());
                    assert_eq!(
                        record.iter().zip(&reference).position(|(a, b)| a != b),
                        None,
                        "first different byte"
                    );
                    let mut cpu_times = [elapsed, 0., 0.];
                    for time in &mut cpu_times[1..] {
                        let start = Instant::now();
                        drop(pack());
                        *time = start.elapsed().as_secs_f64();
                    }
                    cpu_times.sort_by(f64::total_cmp);
                    let elapsed = cpu_times[1];
                    let mut tiles = 0;
                    cpu.visit(|_, _, rows, _, _| tiles += rows);
                    let mut times = std::array::from_fn::<_, 7, _>(|_| {
                        let start = Instant::now();
                        drop(pack_gpu(&mut gpu).unwrap());
                        start.elapsed().as_secs_f64()
                    });
                    times.sort_by(f64::total_cmp);
                    println!(
                        "pack {:.2} ms {:.0} row tiles/s CPU {:.2} ms {:.0} row tiles/s",
                        times[3] * 1000.,
                        tiles as f64 / times[3],
                        elapsed * 1000.,
                        tiles as f64 / elapsed
                    );
                    record
                };
                let e = Expert::open(&record, [3; 32]).unwrap();
                // Stream distinct resident allocations within a single dispatch
                // grid. Count payload bytes once, regardless of padding or M.
                let copies = (96 << 20) / record.len();
                println!(
                    "{copies} resident copies, {} payload bytes each",
                    record.len() - HEADER - 4
                );
                let stream = gpu.load_batch(&vec![&cpu; copies]).unwrap();
                let packed = gpu.load(&e).unwrap();
                for m in 1..=8 {
                    let input = &x[..m * k];
                    let expected = cpu.forward_fp32(input).unwrap();
                    let ordered = gpu.forward_exact(&packed, input).unwrap();
                    for (i, (&a, &b)) in ordered.iter().zip(&expected).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{coding:?} M={m} i={i} {a} {b}");
                    }
                    let actual = gpu.forward(&packed, input).unwrap();
                    let mut max = 0f32;
                    let (mut aa, mut ab, mut bb) = (0., 0., 0.);
                    for (&a, &b) in actual.iter().zip(&expected) {
                        assert!(a.is_finite());
                        max = max.max((a - b).abs());
                        let (a, b) = (a as f64, b as f64);
                        aa += a * a;
                        ab += a * b;
                        bb += b * b;
                    }
                    let cos = ab / (aa * bb).sqrt();
                    assert!(max <= 1e-5 && cos >= 0.999999, "{m} max {max} cos {cos}");
                    if !matches!(m, 1 | 4 | 8) {
                        continue;
                    }
                    let single = |gpu: &mut Metal, exact| {
                        gpu.run(&packed, input, exact).unwrap();
                        let mut runs = std::array::from_fn::<_, 9, _>(|_| {
                            let start = Instant::now();
                            drop(gpu.run(&packed, input, exact).unwrap());
                            start.elapsed().as_secs_f64() * 1e6
                        });
                        runs.sort_by(f64::total_cmp);
                        runs[4]
                    };
                    let ordered_us = single(&mut gpu, true);
                    let single_us = single(&mut gpu, false);
                    for _ in 0..30 {
                        gpu.run(&stream, input, false).unwrap();
                    }
                    let mut times = std::array::from_fn::<_, 9, _>(|_| {
                        let start = Instant::now();
                        let (last, seconds) = gpu.run(&stream, input, false).unwrap();
                        let wall = start.elapsed().as_secs_f64();
                        for row in last.chunks_exact(actual.len()) {
                            assert_eq!(row, actual);
                        }
                        (seconds, wall)
                    });
                    let mut wall = times.map(|v| v.1);
                    wall.sort_by(f64::total_cmp);
                    times.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let seconds = times[4].0;
                    assert!(seconds > 0.);
                    println!(
                    "M={m} max {max:e} cos {cos:.12} {:.2} GB/s {:.1} GPU us {:.1} wall us single {single_us:.1} us ordered {ordered_us:.1} us",
                    ((record.len() - HEADER - 4) * copies) as f64 / seconds / 1e9,
                    seconds * 1e6,
                    wall[4] * 1e6
                );
                }
            }
        }
    }
}

#[test]
fn mixed_batch_and_tails() {
    let mut gpu = Metal::new().unwrap();
    let k = 1280;
    let mut up: Vec<_> = (0..k * 21)
        .map(|i| ((i * 73 % 233) as f32 - 116.) / 4096.)
        .collect();
    up[..k].fill(0.);
    let down: Vec<_> = up.iter().map(|v| -v).collect();
    let first = Weights {
        k,
        gate: Some(&up),
        up: &up,
        down: &down,
    };
    let second = Weights {
        k,
        gate: Some(&up),
        up: &up,
        down: &up,
    };
    let records = [first, second].map(|w| {
        gpu.pack(&w, Profile::Titan48, Rank::Product, [0; 32])
            .unwrap()
    });
    let experts = records
        .each_ref()
        .map(|b| Expert::open(b, [0; 32]).unwrap());
    assert_eq!(experts[0].live_neurons(), 20);
    let batch = gpu.load_batch(&[&experts[0], &experts[1]]).unwrap();
    assert!(gpu.forward(&batch, &vec![0.; 9 * k]).is_err());
    for m in [8, 1, 4] {
        let x: Vec<_> = (0..m * k)
            .map(|i| ((i * 19 % 29) as f32 - 14.) / 17.)
            .collect();
        let y = gpu.forward(&batch, &x).unwrap();
        assert!(y.iter().any(|v| v.abs() > 1e-6));
        for (got, e) in y.chunks_exact(m * k).zip(&experts) {
            assert!(got
                .iter()
                .zip(e.forward(&x).unwrap())
                .all(|(a, b)| (a - b).abs() < 1e-5));
        }
    }
}

#[test]
fn all_profiles_and_codings() {
    let mut gpu = Metal::new().unwrap();
    // Non-power-of-two FWHT chunks, partial down blocks and a final 32-row stripe.
    let k = 224;
    for profile in super::PROFILES {
        // CPM profiles reserve up to 160 high-rate rows. Keep both
        // groups live so the Metal path also exercises the low-rate tail.
        let n = match profile {
            Profile::Titan32 | Profile::Titan48 => 83,
            _ => 179,
        };
        let data: Vec<_> = (0..n * k)
            .map(|i| ((i * 157 % 521) as f32 - 260.) / 4096.)
            .collect();
        let other: Vec<_> = data.iter().rev().copied().collect();
        let x: Vec<_> = (0..8 * k)
            .map(|i| ((i * 221 % 397) as f32 - 198.) / 256.)
            .collect();

        for gate in [None, Some(data.as_slice())] {
            let weights = Weights {
                k,
                gate,
                up: &data,
                down: &other,
            };
            let legacy = weights.pack(profile, Rank::Product, [0; 32]).unwrap();
            let first = Expert::open(&legacy, [0; 32]).unwrap();
            for coding in [Coding::Legacy, Coding::Vq, Coding::Trellis] {
                let records = [&data, &other].map(|up| {
                    let w = Weights {
                        k,
                        gate,
                        up,
                        down: &other,
                    };
                    let bytes = w
                        .pack_coded(profile, Rank::Product, [0; 32], coding, |_, _, _, _| None)
                        .unwrap();
                    if coding != Coding::Trellis {
                        assert!(
                            gpu.pack_coded(&w, profile, Rank::Product, [0; 32], coding)
                                .unwrap()
                                == bytes
                        );
                    }
                    bytes
                });
                let experts = records
                    .each_ref()
                    .map(|b| Expert::open(b, [0; 32]).unwrap());
                if coding != Coding::Legacy {
                    assert!(gpu.load_batch(&[&first, &experts[0]]).is_err());
                }
                let resident = gpu.load_batch(&[&experts[0], &experts[1]]).unwrap();
                for m in (1..=8).rev() {
                    let input = &x[..m * k];
                    let expected: Vec<_> = experts
                        .iter()
                        .flat_map(|e| e.forward_fp32(input).unwrap())
                        .collect();
                    let exact = gpu.forward_exact(&resident, input).unwrap();
                    let parallel = gpu.forward(&resident, input).unwrap();
                    assert_eq!(exact.len(), expected.len());
                    assert_eq!(parallel.len(), expected.len());
                    for (i, ((&a, &b), &c)) in
                        exact.iter().zip(&expected).zip(&parallel).enumerate()
                    {
                        assert!(b.is_finite());
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{profile:?} {coding:?} M={m} i={i} {a} {b}"
                        );
                        assert!(
                            (c - b).abs() < 1e-5,
                            "{profile:?} {coding:?} M={m} i={i} {c} {b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn legacy_centroid_near_ties_match_cpu() {
    let mut gpu = Metal::new().unwrap();
    // The constant rows take all high-rate slots. The last row has a
    // near tie where contracting the error or squared distance changes
    // the selected low-rate code on Apple M4 Pro.
    for mut state in [1_457_666_049u32, 3_504_617_729] {
        let mut up = vec![32.; 128 * 256];
        up.extend((0..256).map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 27) as i32 - 16) as f32
        }));
        let w = Weights {
            k: 256,
            up: &up,
            gate: None,
            down: &vec![0.25; up.len()],
        };
        let cpu = w.pack(Profile::Cpm25, Rank::Sum, [0; 32]).unwrap();
        let metal = gpu.pack(&w, Profile::Cpm25, Rank::Sum, [0; 32]).unwrap();
        assert!(metal == cpu);
    }
}
