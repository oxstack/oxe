//! Read-only qualification of Qwen4 routed experts. Pass the first GGUF shard.
//! Build with --features device for physical Hexagon measurements.
use kernels_sys::{dequantize_row, repack, QType};
use oxn::tiles::{f32_to_half, half_to_f32};
use oxn::{Backend, MoeDesc, MoeFfnArgs, MOE_KIND_W4A8, MOE_KIND_W4A8_GROUPED};
use std::time::Instant;

const K: usize = 2048;
const FF: usize = 512;
const ROWS: usize = 8;

fn tile(r: usize, i: usize) -> usize {
    (i / 32) * 1024 + (r / 2) * 64 + 2 * (i % 32) + (r & 1)
}

fn project(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn compare(reference: &[f32], out: &[f32]) -> (f64, f32) {
    assert_eq!(reference.len(), out.len());
    let (mut xx, mut xy, mut yy, mut max) = (0., 0., 0., 0f32);
    for (&a, &b) in reference.iter().zip(out) {
        assert!(a.is_finite() && b.is_finite());
        max = max.max((a - b).abs());
        let (a, b) = (f64::from(a), f64::from(b));
        xx += a * a;
        xy += a * b;
        yy += b * b;
    }
    (xy / (xx * yy).sqrt(), max)
}

fn kl(a: &[f32], b: &[f32]) -> f64 {
    let log_z = |v: &[f32]| {
        let m = f64::from(v.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        m + v
            .iter()
            .map(|&x| (f64::from(x) - m).exp())
            .sum::<f64>()
            .ln()
    };
    let (za, zb) = (log_z(a), log_z(b));
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let p = f64::from(x) - za;
            p.exp() * (p - (f64::from(y) - zb))
        })
        .sum()
}

fn main() {
    let path = std::env::args_os().nth(1).expect("first Qwen4 GGUF shard");
    let model = gguf::qwen4::Weights::open(std::path::Path::new(&path)).unwrap();
    #[cfg(feature = "device")]
    let mut dev = oxn::device::Device::open(1).unwrap();
    #[cfg(not(feature = "device"))]
    let mut dev = oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL);
    assert!(dev.supports_moe_w4a8_grouped());
    let xb = dev.alloc(0, 32 * K * 2).unwrap();
    let wb = dev.alloc(0, 3 << 20).unwrap();
    let yb = dev.alloc(0, 32 * K * 2).unwrap();
    let db = dev.alloc(0, 4096).unwrap();
    let mut seed = 0x711032u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216. - 0.5
    };
    let x: Vec<_> = (0..ROWS * K)
        .map(|_| f32_to_half((0..12).map(|_| rand()).sum()))
        .collect();
    // SAFETY: fresh writable 32 x K half tile and one page of descriptors.
    // All calls are synchronous and slot storage is owned by dev until drop.
    unsafe {
        let xt = std::slice::from_raw_parts_mut(xb.ptr.cast::<u16>(), 32 * K);
        xt.fill(0);
        for (i, &v) in x.iter().enumerate() {
            xt[tile(i / K, i % K)] = v;
        }
        db.ptr
            .cast::<MoeDesc>()
            .write(MoeDesc::with_wslot(0, wb.slot, 0, 0, 1));
    }
    let mut passed = true;
    for (layer, expert) in [
        (8, 0),
        (16, 85),
        (24, 170),
        (39, 255),
        (11, 42),
        (19, 127),
        (30, 201),
        (36, 15),
    ] {
        let mut weights = Vec::new();
        let mut packed = [Vec::new(), Vec::new(), Vec::new()];
        let mut sources = Vec::new();
        for (name, o, k) in [("gate", FF, K), ("up", FF, K), ("down", K, FF)] {
            let key = format!("blk.{layer}.ffn_{name}_exps.weight");
            let (shard, t) = model.tensors.iter().find(|(_, t)| t.name == key).unwrap();
            assert_eq!(t.shape, [k as u64, o as u64, 256]);
            let q5 = t.ty == gguf::GgmlType::Q5_K;
            assert_eq!(q5, name == "down");
            let ty = if q5 {
                QType::Q5K
            } else {
                assert_eq!(t.ty, gguf::GgmlType::Q4_K);
                QType::Q4K
            };
            let len = ty.row_bytes(k) * o;
            let raw = &model.files[*shard].tensor_data(t)[expert * len..(expert + 1) * len];
            let mut matrix = vec![0.; o * k];
            for (r, row) in matrix.chunks_exact_mut(k).enumerate() {
                dequantize_row(ty, &raw[r * ty.row_bytes(k)..], row);
            }
            weights.push(matrix);
            let mut native = vec![0; len];
            repack(ty, raw, &mut native, o, k);
            sources.push((native, o, k, q5));
        }
        let kinds = [MOE_KIND_W4A8, MOE_KIND_W4A8_GROUPED, MOE_KIND_W4A8_GROUPED];
        for (idx, ((dst, kind), pack)) in packed
            .iter_mut()
            .zip(kinds)
            .zip([
                oxn::wfmt::pack_moe_w4a8_from_q45k_8x8,
                oxn::wfmt::pack_moe_grouped_from_q45k_8x8,
                oxn::wfmt::pack_moe_grouped_direct,
            ])
            .enumerate()
        {
            let mut times = Vec::new();
            dst.resize(
                2 * oxn::moe_matrix_bytes(kind, FF as u32, K as u32)
                    + oxn::moe_matrix_bytes(kind, K as u32, FF as u32),
                0,
            );
            for _ in 0..8 {
                let start = Instant::now();
                let mut offset = 0;
                for (src, o, k, q5) in &sources {
                    let end = offset + oxn::moe_matrix_bytes(kind, *o as u32, *k as u32);
                    pack(&mut dst[offset..end], src, *o, *k, *q5);
                    offset = end;
                }
                std::hint::black_box(&dst);
                times.push(start.elapsed().as_nanos());
            }
            times.remove(0);
            times.sort_unstable();
            let method = ["coarse", "fit", "direct"][idx];
            println!(
                "pack method={method} layer={layer} kind={kind} median_us={:.3}",
                times[3] as f64 / 1000.
            );
        }
        let mut gate = Vec::new();
        let mut full = Vec::new();
        for row in x.as_chunks::<K>().0 {
            let input: Vec<_> = row.iter().copied().map(half_to_f32).collect();
            let g = project(&weights[0], &input);
            let mut u = project(&weights[1], &input);
            for (v, &a) in u.iter_mut().zip(&g) {
                *v *= a / (1. + (-a).exp());
            }
            gate.extend(g);
            full.extend(project(&weights[2], &u));
        }
        let mut fitted = Vec::new();
        for (idx, (data, kind)) in packed.iter().zip(kinds).enumerate() {
            assert!(data.len() <= wb.len);
            // SAFETY: bounded disjoint copy before launch with no outstanding work.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), wb.ptr, data.len());
            }
            for (width, reference) in [(FF, &gate), (K, &full)] {
                let args = MoeFfnArgs {
                    x_slot: xb.slot,
                    w_slot: wb.slot,
                    y_slot: yb.slot,
                    d_slot: db.slot,
                    k: K as u32,
                    ff: FF as u32,
                    experts: 1,
                    gate_kind: kind,
                    down_kind: kind,
                    flags: oxn::MOE_F_PER_EXPERT_WSLOT
                        | if width == FF { oxn::MOE_F_GATE_ONLY } else { 0 },
                    ..Default::default()
                };
                dev.moe_ffn(0, &args).unwrap();
                let mut times = Vec::new();
                for _ in 0..if cfg!(feature = "device") { 21 } else { 1 } {
                    let start = Instant::now();
                    dev.moe_ffn(0, &args).unwrap();
                    times.push(start.elapsed().as_nanos());
                }
                times.sort_unstable();
                // SAFETY: the completed RPC wrote one padded 32 x width FP16 tile row.
                let yt = unsafe { std::slice::from_raw_parts(yb.ptr.cast::<u16>(), 32 * width) };
                let out: Vec<_> = (0..ROWS * width)
                    .map(|i| half_to_f32(yt[tile(i / width, i % width)]))
                    .collect();
                if width == K && idx == 1 {
                    fitted = out.clone();
                }
                if width == K && idx == 2 {
                    let mean_kl = fitted
                        .as_chunks::<K>()
                        .0
                        .iter()
                        .zip(out.as_chunks::<K>().0.iter())
                        .map(|(a, b)| kl(a, b))
                        .sum::<f64>()
                        / ROWS as f64;
                    println!(
                        "direct vs fit layer={layer} cos={:.9} mean_row_kl={mean_kl:.9}",
                        compare(&fitted, &out).0
                    );
                }
                let (cos, max) = compare(reference, &out);
                let peak = reference.iter().fold(0f32, |p, v| p.max(v.abs()));
                let peak_error = max / peak;
                let worst = reference
                    .chunks_exact(width)
                    .zip(out.chunks_exact(width))
                    .map(|(a, b)| {
                        let cos = compare(a, b).0;
                        assert!(cos.is_finite());
                        cos
                    })
                    .fold(1., f64::min);
                println!("{} path={idx} layer={layer} expert={expert} kind={kind} width={width} cos={cos:.9} worst_row={worst:.9} max_abs={max:.9} peak_error={peak_error:.9} median_us={:.2}", dev.name(), times[times.len()/2] as f64/1000.);
                if kind == MOE_KIND_W4A8_GROUPED {
                    passed &= cos >= 0.997 && worst >= 0.997 && peak_error <= 0.10;
                }
            }
        }
    }
    drop(dev);
    assert!(passed, "Grouped W4A8 numerical gate failed");
}
