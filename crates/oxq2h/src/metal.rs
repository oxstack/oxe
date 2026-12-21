//! Resident macOS backend for prompt-free OXQ2H2 records.
use super::{high, size, stride, Coding, Expert, Profile, Rank, Result, Weights, HEADER};
use std::{ffi::c_void, ptr::NonNull};

#[repr(C)]
#[derive(Clone, Copy)]
struct Shape {
    k: u32,
    hi: u32,
    lo: u32,
    gated: u32,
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
        out: *mut u8,
    ) -> bool;
    fn oxq_load(c: *mut c_void, s: Shape, src: *const *const u8, count: u32) -> *mut c_void;
    fn oxq_unload(w: *mut c_void);
    fn oxq_run(c: *mut c_void, w: *mut c_void, x: *const f32, lg: u32, out: *mut f32) -> f64;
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
        const SOURCE: &str = concat!(include_str!("../csrc/oxq2h.metal"), "\0");
        // SAFETY: static NUL-terminated UTF-8 shader source.
        NonNull::new(unsafe { oxq_create(SOURCE.as_ptr()) })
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
        let k = w.k;
        supported(k, w.up.len().checked_div(k).ok_or("zero K")?)?;
        let ids: Vec<u32> = w.rank(rank)?.into_iter().map(|i| i as u32).collect();
        let hi = high(profile, ids.len());
        let mut out = Vec::with_capacity(size(k, ids.len(), hi, w.gate.is_some()));
        out.extend(b"OXQ2H2");
        out.push(w.gate.is_some() as u8);
        out.push((profile == Profile::Titan48) as u8);
        for v in [k, w.up.len() / k, ids.len(), hi] {
            out.extend((v as u32).to_le_bytes())
        }
        out.extend(fingerprint);
        for (group, q4) in [(&ids[..hi], true), (&ids[hi..], false)] {
            let n = group.len();
            if n == 0 {
                continue;
            }
            for (matrix, down) in [(w.gate, false), (Some(w.up), false), (Some(w.down), true)] {
                let Some(data) = matrix else { continue };
                let at = out.len();
                let (rows, width) = if down { (k, n) } else { (n, k) };
                out.resize(at + rows * stride(width, q4), 0);
                // SAFETY: rank validated all matrix extents and indices. Both
                // dimensions <=4096 bound native offsets. The bridge copies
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
                        out[at..].as_mut_ptr(),
                    )
                } {
                    return Err("Metal packing failed");
                }
            }
        }
        out.extend(crc32fast::hash(&out).to_le_bytes());
        Ok(out)
    }

    /// Requires both rate groups, K divisible by 32 and K,N <= 4096.
    pub fn load(&self, e: &Expert<'_>) -> Result<Resident> {
        self.load_batch(&[e])
    }

    /// Load up to 256 experts sharing the same live layout, with at most
    /// 128 MiB of records and 256 MiB of resident buffers. All experts receive the same tokens.
    pub fn load_batch(&self, experts: &[&Expert<'_>]) -> Result<Resident> {
        let e = *experts.first().ok_or("empty batch")?;
        if experts.iter().any(|v| v.coding != Coding::Legacy) {
            return Err("Metal supports OXQ2H2 legacy records only");
        }
        if experts.len() > 256
            || experts.len() * e.bytes.len() > 128 << 20
            || experts
                .iter()
                .any(|v| (v.k, v.live, v.hi, v.gate) != (e.k, e.live, e.hi, e.gate))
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

    /// Token-major M x K input, M in 1, 2, 4, 8. Output is [experts,M,K].
    pub fn forward(&mut self, e: &Resident, input: &[f32]) -> Result<Vec<f32>> {
        self.run(e, input).map(|p| p.0)
    }

    fn run(&mut self, e: &Resident, input: &[f32]) -> Result<(Vec<f32>, f64)> {
        let k = e.k;
        let m = input.len() / k;
        if !matches!(m, 1 | 2 | 4 | 8) || input.len() != m * k {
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
                m.trailing_zeros(),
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
    for (k, n, gate, count) in [(4096, 768, false, 14848), (2048, 512, true, 10240)] {
        let scale = 1. / (k as f32).sqrt();
        let gate_data = gate.then(|| random(n * k, scale));
        let w = Weights {
            k,
            up: &random(n * k, scale),
            down: &random(n * k, 1. / (n as f32).sqrt()),
            gate: gate_data.as_deref(),
        };
        let pack = |gpu: &mut Metal| gpu.pack(&w, Profile::Titan32, Rank::Sum, [3; 32]).unwrap();
        let reference = w.pack(Profile::Titan32, Rank::Sum, [3; 32]).unwrap();
        let cpu = Expert::open(&reference, [3; 32]).unwrap();

        let record = pack(&mut gpu);
        let e = Expert::open(&record, [3; 32]).unwrap();
        assert!(record == reference, "GPU record differs from CPU encoding");
        let mut tiles = 0;
        e.visit(|_, _, rows, _, _| tiles += rows);
        let mut times = std::array::from_fn::<_, 7, _>(|_| {
            let start = Instant::now();
            drop(pack(&mut gpu));
            start.elapsed().as_secs_f64()
        });
        times.sort_by(f64::total_cmp);
        println!(
            "{k}x{n} {:.2} ms {:.0} row tiles/s {:.1} s projected",
            times[3] * 1000.,
            tiles as f64 / times[3],
            times[3] * count as f64
        );
        // Stream distinct resident allocations within a single dispatch
        // grid. Count payload bytes once, regardless of padding or M.
        let copies = (96 << 20) / record.len();
        println!(
            "{copies} resident copies, {} payload bytes each",
            record.len() - HEADER - 4
        );
        let stream = gpu.load_batch(&vec![&cpu; copies]).unwrap();
        let packed = gpu.load(&e).unwrap();
        let x = random(8 * k, 1.);
        for m in [1, 2, 4, 8] {
            let input = &x[..m * k];
            let expected = cpu.forward(input).unwrap();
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
            for _ in 0..30 {
                gpu.run(&stream, input).unwrap();
            }
            let mut times = std::array::from_fn::<_, 9, _>(|_| {
                let (last, seconds) = gpu.run(&stream, input).unwrap();
                for row in last.chunks_exact(actual.len()) {
                    assert_eq!(row, actual);
                }
                seconds
            });
            times.sort_by(f64::total_cmp);
            assert!(times[4] > 0.);
            println!(
                "M={m} max {max:e} cos {cos:.12} {:.2} GB/s",
                ((record.len() - HEADER - 4) * copies) as f64 / times[4] / 1e9
            );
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
    assert!(gpu.forward(&batch, &vec![0.; 3 * k]).is_err());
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
