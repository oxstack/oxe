use oxw::{oxf3::*, packer::*};
use std::{
    fs::{self, File},
    io::{Read, Seek, Write},
};
use tempfile::{tempdir, tempfile};

#[test]
fn reversible_planes_and_maxima() {
    let q = Layout::GpuVec4Aligned;
    let src: Vec<u8> = (0..144 * 6).map(|i| i as u8).collect();
    let data = pack(q, 3, 512, &src).unwrap();
    assert_eq!(&data[..128], &src[16..144]);
    assert_eq!(&data[768..784], &src[..16]);
    assert_eq!(&data[784..800], &src[144..160]);
    assert_eq!(unpack(q, 3, 512, &data).unwrap(), src);

    let m = Layout::Mxfp4PlusEmax;
    let mut src = vec![41; 17 * 66];
    src[0] = 255;
    src[17] = 242;
    src[17 * 64] = 181;
    let mut data = pack(m, 33, 64, &src).unwrap();
    let side = data.len() - 128;
    assert_eq!(side % 128, 0);
    assert_eq!(&data[16 * 66..][..2], &[255, 242]);
    assert_eq!(&data[side..][..3], &[242, 181, 0]);
    assert_eq!(unpack(m, 33, 64, &data).unwrap(), src);
    assert!(unpack(m, 33, 64, &data[..side]).is_err());
    data[side] ^= 1;
    assert!(unpack(m, 33, 64, &data).is_err());
    assert!(pack(m, usize::MAX, 64, &[]).is_err());
    assert!(pack(q, 1, 255, &[]).is_err());
}

#[test]
fn break_even_is_strict() {
    assert!(should_pack(11, 1., 10., 42, 42));
    assert!(!should_pack(10, 1., 10., 42, 42));
    assert!(!should_pack(11, 1., 10., 42, 41));
    assert!(!should_pack(11, f64::NAN, 10., 42, 42));
    assert!(!should_pack(11, 1., -1., 42, 42));
}

const COST: Forecast = Forecast {
    expected_reuse: 10,
    saved_ms_per_run: 1.,
    pack_ms: 2.,
};

fn fixture() -> (Source, Oxf3Root) {
    let mut f = tempfile().unwrap();
    f.write_all(&[9; 576]).unwrap();
    let source = Source::bind(f).unwrap();
    let root = Oxf3Root {
        magic: MAGIC,
        version: VERSION,
        endian: ENDIAN,
        source: SourceKind::Gguf,
        source_digest: source.digest(),
        source_bytes: 576,
        graph_id: [1; 32],
        tokenizer_id: [2; 32],
        tensors: vec![Tensor {
            name: "gate".into(),
            offset: 0,
            bytes: 576,
            shape: [2, 2, 256],
            dtype: Dtype::Q4K,
        }],
        companions: vec![],
        variant: Oxf3Variant {
            layout: Layout::GpuVec4Aligned,
            isa_flags: 0,
            kernel_abi: 1,
            provenance: Provenance::Reversible,
            working_set_bytes: 4096,
        },
        extent: Oxf3Extent::rows(0, 1, 1, 1, 4096),
    };
    (source, root)
}

#[test]
fn immutable_publication_quota_and_corruption() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    let (mut src, mut root) = fixture();
    let quota = 4096 + 144;
    assert!(publish(d, &mut src, root.clone(), COST, quota - 1)
        .unwrap()
        .is_none());
    assert_eq!(fs::read_dir(d).unwrap().count(), 0);
    let path = publish(d, &mut src, root.clone(), COST, quota)
        .unwrap()
        .unwrap();
    let mut reader = File::open(&path).unwrap();
    let (manifest, start) = verify(&mut reader, src.digest()).unwrap();
    assert_eq!(manifest.extent.source_offset, 432);
    let bytes = fs::read(&path).unwrap();
    let mut storage = memmap2::MmapMut::map_anon(bytes.len() + 16).unwrap();
    storage[16..].copy_from_slice(&bytes);
    assert!(verified_panel(&storage[16..], src.digest()).is_err());
    let mapped = &mut storage[..bytes.len()];
    mapped.copy_from_slice(&bytes);
    let (_, panel) = verified_panel(mapped, src.digest()).unwrap();
    assert_eq!(panel.as_ptr(), mapped[start as usize..].as_ptr());
    assert_eq!(panel.len(), 144);
    mapped[0] ^= 1;
    assert!(verified_panel(mapped, src.digest()).is_err());
    mapped[0] ^= 1;
    mapped[start as usize] ^= 1;
    assert!(verified_panel(mapped, src.digest()).is_err());
    assert_eq!(start, 4096);
    assert!(verify(&mut reader, [0; 32]).is_err());
    assert!(publish(d, &mut src, root.clone(), COST, quota * 2).is_err());
    root.extent.first_row = 0;
    assert!(publish(d, &mut src, root.clone(), COST, quota)
        .unwrap()
        .is_none());
    publish(d, &mut src, root.clone(), COST, quota * 2)
        .unwrap()
        .unwrap();
    assert_eq!(verify(&mut reader, src.digest()).unwrap().0, manifest);
    assert_eq!(fs::read_dir(d).unwrap().count(), 2);
    root.extent.first_row = u64::MAX;
    assert!(root.describe().is_err());
    root.extent.first_row = 0;
    root.tensors[0].shape[1] = u64::MAX;
    assert!(root.describe().is_err());

    reader.rewind().unwrap();
    let mut bytes = vec![];
    reader.read_to_end(&mut bytes).unwrap();
    let invalid = |data: &[u8]| {
        let mut bad = tempfile().unwrap();
        bad.write_all(data).unwrap();
        assert!(verify(&mut bad, src.digest()).is_err());
    };
    for end in [0, 39, 40, 4096, bytes.len() - 1] {
        invalid(&bytes[..end]);
    }
    for index in [0, 7, 8, 45, 4095, 4096] {
        bytes[index] ^= 1;
        invalid(&bytes);
        bytes[index] ^= 1;
    }
    // Rebuild the manifest digest so each case reaches the extent checks.
    let rewrite = |bytes: &mut [u8], root: &Oxf3Root| {
        let json = serde_json::to_vec(root).unwrap();
        bytes[4..8].copy_from_slice(&(json.len() as u32).to_le_bytes());
        bytes[8..40].copy_from_slice(blake3::hash(&json).as_bytes());
        bytes[40..start as usize].fill(0);
        bytes[40..40 + json.len()].copy_from_slice(&json);
    };
    let mut changed = manifest.clone();
    changed.extent.strides[0][0] += 1;
    rewrite(&mut bytes, &changed);
    invalid(&bytes);

    let mut legacy = manifest;
    let crc = legacy.extent.crc32.take().unwrap();
    assert_eq!(crc, crc32fast::hash(&bytes[start as usize..]));
    rewrite(&mut bytes, &legacy);
    mapped.copy_from_slice(&bytes);
    assert_eq!(verified_panel(mapped, src.digest()).unwrap().0, legacy);
    legacy.extent.crc32 = Some(crc ^ 1);
    rewrite(&mut bytes, &legacy);
    invalid(&bytes);
}

#[test]
fn concurrent_writers_respect_existing_and_interrupted_bytes() {
    let dir = tempdir().unwrap();
    let path = dir.path();
    let interrupted = path.join(".partial");
    fs::write(&interrupted, b"OXF3").unwrap();
    let start = &std::sync::Barrier::new(2);
    let published = std::thread::scope(|scope| {
        let writers = [0, 1].map(|first| {
            scope.spawn(move || {
                let (mut src, mut root) = fixture();
                root.extent.first_row = first;
                start.wait();
                publish(path, &mut src, root, COST, 4 + 4096 + 144)
                    .unwrap()
                    .is_some()
            })
        });
        writers
            .into_iter()
            .map(|w| usize::from(w.join().unwrap()))
            .sum::<usize>()
    });
    assert_eq!(published, 1);
    assert_eq!(fs::read(interrupted).unwrap(), b"OXF3");
    assert_eq!(fs::read_dir(path).unwrap().count(), 2);
}

#[test]
fn mxfp4_file_round_trip_and_stale_source() {
    let dir = tempdir().unwrap();
    let (_, mut root) = fixture();
    let bytes: Vec<_> = (0..34 * 17).map(|i| i as u8).collect();
    let mut f = tempfile().unwrap();
    f.write_all(&bytes).unwrap();
    let mut src = Source::bind(f).unwrap();
    root.source_bytes = bytes.len() as u64;
    root.variant.layout = Layout::Mxfp4PlusEmax;
    root.extent = Oxf3Extent::rows(0, 0, 0, 34, 128);
    root.tensors[0].dtype = Dtype::Mxfp4;
    root.tensors[0].shape = [1, 34, 32];
    root.tensors[0].bytes = root.source_bytes;
    assert!(publish(dir.path(), &mut src, root.clone(), COST, 8192).is_err());
    root.source_digest = src.digest();
    let path = publish(dir.path(), &mut src, root, COST, 8192)
        .unwrap()
        .unwrap();
    let mut reader = File::open(path).unwrap();
    let (manifest, start) = verify(&mut reader, src.digest()).unwrap();
    assert_eq!(start % 128, 0);
    reader.seek(std::io::SeekFrom::Start(start)).unwrap();
    let mut data = vec![];
    reader.read_to_end(&mut data).unwrap();
    assert_eq!(
        unpack(manifest.variant.layout, 34, 32, &data).unwrap(),
        bytes
    );
}

#[test]
fn reject_inconsistent_inventory_before_packing() {
    let (_, root) = fixture();
    let mut bad = root.clone();
    bad.tensors[0].bytes -= 1;
    assert!(bad.validate_inventory().is_err());
    let mut bad = root.clone();
    bad.tensors.push(bad.tensors[0].clone());
    bad.tensors[1].name = "up".into();
    assert!(bad.validate_inventory().is_err());
    let mut bad = root.clone();
    bad.endian = ENDIAN.swap_bytes();
    assert!(bad.validate_inventory().is_err());
    let mut bad = root;
    bad.extent.alignment = 16;
    assert!(bad.describe().is_err());
    bad.extent.alignment = 128;
    bad.variant.kernel_abi = 2;
    assert!(bad.describe().is_err());
}

#[test]
fn native_hmx_q4k_strips_match_kernel_bytes() {
    let layout = Layout::HmxV73Tile;
    let src: Vec<_> = (0..64 * 3 * 144)
        .map(|i: u32| i.wrapping_mul(0x9e3779b9).rotate_left(i % 19) as u8)
        .collect();
    let packed = pack(layout, 64, 768, &src).unwrap();
    let mut reference = vec![0; src.len()];
    kernels_sys::repack(kernels_sys::QType::Q4K, &src, &mut reference, 64, 768);
    assert_eq!(packed, reference);
    assert_eq!(unpack(layout, 64, 768, &packed).unwrap(), src);
    assert!(pack(layout, 8, 768, &src[..8 * 3 * 144]).is_err());
    assert!(unpack(layout, 64, 768, &packed[1..]).is_err());
    assert!(pack(layout, 32, usize::MAX, &[]).is_err());
}

#[test]
fn native_panel_cache_preserves_expert_and_strip_offsets() {
    let dir = tempdir().unwrap();
    let (_, mut root) = fixture();
    let bytes: Vec<_> = (0..2 * 64 * 288).map(|i| (i ^ (i >> 8)) as u8).collect();
    let mut f = tempfile().unwrap();
    f.write_all(&bytes).unwrap();
    let mut src = Source::bind(f).unwrap();
    root.source_digest = src.digest();
    root.source_bytes = bytes.len() as u64;
    root.tensors[0].bytes = root.source_bytes;
    root.tensors[0].shape = [2, 64, 512];
    root.extent = Oxf3Extent::rows(0, 1, 32, 32, 4096);
    root.variant.layout = Layout::HmxV73Tile;
    root.variant.working_set_bytes = 1 << 16;
    let path = publish(dir.path(), &mut src, root, COST, 1 << 16)
        .unwrap()
        .unwrap();
    let mut file = File::open(path).unwrap();
    let (manifest, offset) = verify(&mut file, src.digest()).unwrap();
    assert_eq!(manifest.extent.strides, [[2304, 1152]; 2]);
    file.seek(std::io::SeekFrom::Start(offset)).unwrap();
    let mut panel = Vec::new();
    file.read_to_end(&mut panel).unwrap();
    assert_eq!(manifest.extent.crc32, Some(crc32fast::hash(&panel)));
    assert_eq!(
        unpack(Layout::HmxV73Tile, 32, 512, &panel).unwrap(),
        bytes[96 * 288..]
    );
}

#[test]
fn smmla_pair_order_and_panel_header() {
    let layout = Layout::OryonSmmla;
    let bytes: Vec<_> = (0..576).map(|i| i as u8).collect();
    let packed = pack(layout, 4, 144, &bytes).unwrap();
    assert_eq!(&packed[..8], &bytes[..8]);
    assert_eq!(&packed[8..16], &bytes[144..152]);
    assert_eq!(&packed[16..24], &bytes[8..16]);
    assert_eq!(unpack(layout, 4, 144, &packed).unwrap(), bytes);
    assert!(pack(layout, 3, 192, &bytes).is_err());
    assert!(pack(layout, 4, 143, &bytes).is_err());
    let dir = tempdir().unwrap();
    let (_, mut root) = fixture();
    let mut f = tempfile().unwrap();
    f.write_all(&bytes).unwrap();
    let mut source = Source::bind(f).unwrap();
    root.source_digest = source.digest();
    root.tensors[0].shape = [1, 4, 144];
    root.tensors[0].dtype = Dtype::I8;
    root.variant.layout = layout;
    root.extent = Oxf3Extent::rows(0, 0, 0, 4, 128);
    let path = publish(dir.path(), &mut source, root, COST, 8192)
        .unwrap()
        .unwrap();
    let bytes = fs::read(&path).unwrap();
    let mut mapped = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
    mapped.copy_from_slice(&bytes);
    assert_eq!(verified_panel(&mapped, source.digest()).unwrap().1, packed);
    let mut reader = File::open(path).unwrap();
    let (manifest, start) = verify(&mut reader, source.digest()).unwrap();
    assert_eq!(start % 16, 0);
    assert_eq!(manifest.extent.strides, [[288, 16], [0, 0]]);
    assert_eq!(manifest.extent.crc32, Some(crc32fast::hash(&packed)));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Apple GPU"]
fn metal_verified_planes() {
    check_metal_planes(35, 512);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Apple GPU"]
fn metal_mxfp4_unaligned_nibble_plane() {
    check_metal_planes(33, 64);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn check_metal_planes(rows: usize, k: usize) {
    let x: Vec<_> = (0..k).map(|j| ((j * 47 % 83) as f32 - 41.) / 37.).collect();
    for (layout, dtype, width, bytes) in [
        (Layout::GpuVec4Aligned, Dtype::Q4K, 256, 144),
        (Layout::Mxfp4PlusEmax, Dtype::Mxfp4, 32, 17),
    ] {
        if k < width || (rows > 1024 && width != 32) {
            continue;
        }
        let mut w: Vec<u8> = (0..rows * k / width * bytes)
            .map(|i| (i * 73 + i / 3) as u8)
            .collect();
        for (i, b) in w.chunks_exact_mut(bytes).enumerate() {
            if width == 256 {
                b[..4].copy_from_slice(&[0, 0x28, 0, 0x24]);
            } else {
                b[0] = 122 + (i % 9) as u8;
            }
        }
        let mut file = tempfile().unwrap();
        file.write_all(&w).unwrap();
        let mut src = Source::bind(file).unwrap();
        let (_, mut root) = fixture();
        root.source_digest = src.digest();
        root.source_bytes = w.len() as u64;
        root.tensors[0].bytes = root.source_bytes;
        root.tensors[0].shape = [1, rows as u64, k as u64];
        root.tensors[0].dtype = dtype;
        root.variant.layout = layout;
        root.variant.working_set_bytes = 128 << 20;
        root.extent = Oxf3Extent::rows(0, 0, 0, rows as u64, 4096);
        let dir = tempdir().unwrap();
        let path = publish(dir.path(), &mut src, root, COST, 128 << 20)
            .unwrap()
            .unwrap();
        let mut f = File::open(path).unwrap();
        let len = f.metadata().unwrap().len() as usize;
        let mut map = memmap2::MmapMut::map_anon(len.next_multiple_of(16384)).unwrap();
        f.read_exact(&mut map[..len]).unwrap();
        let got = oxw::metal::project(&map, len, src.digest(), layout, &x).unwrap();
        for (r, y) in got.iter().enumerate() {
            let mut acc = [0f32; 4];
            for (j, &v) in x.iter().enumerate() {
                let b = &w[(r * k + j) / width * bytes..];
                let weight = if width == 32 {
                    let code = (b[1 + j % 16] >> (4 * (j / 16 % 2))) & 15;
                    let lut = [
                        0., 1., 2., 3., 4., 6., 8., 12., -0., -1., -2., -3., -4., -6., -8., -12.,
                    ];
                    lut[code as usize] * 2f32.powi(i32::from(b[0]) - 128)
                } else {
                    let g = j / 32 % 8;
                    let s = &b[4..16];
                    let (sc, mn) = if g < 4 {
                        (s[g] & 63, s[g + 4] & 63)
                    } else {
                        (
                            (s[g + 4] & 15) | (s[g - 4] >> 6) << 4,
                            (s[g + 4] >> 4) | (s[g] >> 6) << 4,
                        )
                    };
                    let q = (b[16 + g / 2 * 32 + j % 32] >> (4 * (g % 2))) & 15;
                    f32::from(sc) * f32::from(q) / 32. - f32::from(mn) / 64.
                };
                acc[j % 4] += weight * v;
            }
            assert_eq!(
                y.to_bits(),
                ((acc[0] + acc[1]) + (acc[2] + acc[3])).to_bits()
            );
        }
        if width == 32 {
            let panel = oxw::metal::Panel::bind(&map, len, src.digest(), layout).unwrap();
            for m in [1, 2, 3, 4, 8, 13, 16, 64] {
                let batch: Vec<_> = (0..m)
                    .flat_map(|t| x.iter().map(move |v| if t % 2 == 0 { *v } else { -*v }))
                    .collect();
                let ys =
                    oxw::metal::project_rows(&map, len, src.digest(), layout, &batch, m).unwrap();
                let mut noise = 0f64;
                let mut peak = 0f64;
                for (t, row) in ys.chunks_exact(rows).enumerate() {
                    for (&y, &reference) in row.iter().zip(&got) {
                        let target = if t % 2 == 0 { reference } else { -reference };
                        if m <= 4 {
                            assert_eq!(target, y);
                        }
                        peak = peak.max(f64::from(target.abs()));
                        noise += f64::from(y - target).powi(2);
                    }
                }
                let psnr = 10. * (peak * peak * ys.len() as f64 / noise).log10();
                eprintln!("MXFP4 {rows}x{k} M={m} PSNR={psnr:.2}");
                assert!(psnr >= 48.);
                if rows > 1024 && matches!(m, 1 | 16 | 64) {
                    for batched in [false, true] {
                        let start = std::time::Instant::now();
                        let reps = if batched { 10 } else { 2 };
                        for _ in 0..reps {
                            if batched {
                                std::hint::black_box(panel.project_rows(&batch, m).unwrap());
                            } else {
                                for v in batch.chunks_exact(k) {
                                    std::hint::black_box(panel.project(v).unwrap());
                                }
                            }
                        }
                        let sec = start.elapsed().as_secs_f64() / f64::from(reps);
                        eprintln!(
                            "MXFP4 batch={batched} M={m} ms={:.3} GB/s={:.2} TFLOP/s={:.3}",
                            sec * 1e3,
                            w.len() as f64 / sec / 1e9,
                            (2 * rows * k * m) as f64 / sec / 1e12
                        );
                    }
                }
            }
        }
        map[len - 1] ^= 1;
        assert!(oxw::metal::project(&map, len, src.digest(), layout, &x).is_err());
    }
}

#[test]
fn mxfp6_planes_and_integrity() {
    let bytes: Vec<_> = (0..75).map(|i| i as u8).collect();
    let layout = Layout::Mxfp6Vec4;
    let mut data = pack(layout, 1, 96, &bytes).unwrap();
    assert_eq!(&data[80..], &[0, 25, 50]);
    assert_eq!(unpack(layout, 1, 96, &data).unwrap(), bytes);
    data[72] = 1;
    assert!(unpack(layout, 1, 96, &data).is_err());
    let dir = tempdir().unwrap();
    let (_, mut root) = fixture();
    let mut f = tempfile().unwrap();
    f.write_all(&bytes).unwrap();
    let mut src = Source::bind(f).unwrap();
    root.source_bytes = 75;
    root.source_digest = src.digest();
    root.variant.layout = layout;
    root.extent = Oxf3Extent::rows(0, 0, 0, 1, 128);
    root.tensors[0].dtype = Dtype::Mxfp6;
    root.tensors[0].shape = [1, 1, 96];
    root.tensors[0].bytes = 75;
    let path = publish(dir.path(), &mut src, root, COST, 8192)
        .unwrap()
        .unwrap();
    let (manifest, start) = verify(&mut File::open(&path).unwrap(), src.digest()).unwrap();
    assert!(manifest.extent.crc32.is_some());
    let mut file = fs::read(path).unwrap();
    file[start as usize] ^= 1;
    let mut bad = tempfile().unwrap();
    bad.write_all(&file).unwrap();
    assert!(verify(&mut bad, src.digest()).is_err());
}

#[test]
fn mxfp6_codes() {
    use mxfp6::*;
    let x = std::array::from_fn(|i| {
        if i < 16 {
            i as f32 / 8.
        } else if i < 24 {
            (i - 8) as f32 / 4.
        } else {
            (i - 16) as f32 / 2.
        }
    });
    for v in [x, x.map(|a| -a)] {
        let q = quantize(&v).unwrap();
        assert_eq!(q[0], 127);
        assert_eq!(dequantize(&q).unwrap(), v);
        assert_eq!(
            dot_scalar(&q, &x).unwrap(),
            v.iter().zip(x).map(|(a, b)| a * b).sum::<f32>()
        );
        #[cfg(target_arch = "aarch64")]
        assert_eq!(dot_neon(&q, &x).unwrap(), dot_scalar(&q, &x).unwrap());
    }
    assert!(quantize(&[f32::NAN; 32]).is_err());
    assert!(dequantize(&[255; 25]).is_err());
}

#[test]
#[ignore = "physical decode shadow quality gate"]
fn mxfp6_quality() {
    let mut seed = 42u32;
    let mut uniform = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as f64 + 0.5) / 4294967296.
    };
    let mut passed = true;
    for heavy in [false, true] {
        let (mut xx, mut yy, mut xy, mut err, mut kl) = (0., 0., 0., 0., 0.);
        for _ in 0..4096 {
            let x = std::array::from_fn(|_| {
                let z = (-2. * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos();
                (z * if heavy && uniform() < 0.03 { 5. } else { 1. }) as f32
            });
            let y = mxfp6::dequantize(&mxfp6::quantize(&x).unwrap()).unwrap();
            let sum = |v: [f32; 32]| v.iter().map(|&a| f64::from(a).exp()).sum::<f64>();
            let (p, q) = (sum(x), sum(y));
            for (a, b) in x.into_iter().zip(y) {
                let (a, b) = (a as f64, b as f64);
                xx += a * a;
                yy += b * b;
                xy += a * b;
                err += (a - b).powi(2);
                kl += a.exp() / p * (a - b + (q / p).ln());
            }
        }
        let cosine = xy / (xx * yy).sqrt();
        let snr = 10. * (xx / err).log10();
        eprintln!(
            "heavy={heavy} cosine={cosine} SNR={snr} block softmax KL={}",
            kl / 4096.
        );
        passed &= cosine >= 0.9995 && snr >= 34.;
    }
    assert!(passed);
}

#[test]
#[ignore = "live single-core sequential panel reads"]
fn mxfp6_bandwidth() {
    use std::hint::black_box;
    use std::time::Instant;
    let blocks = 1 << 20;
    let panels = [
        vec![7u8; 34 * blocks],
        pack(
            Layout::Mxfp6Vec4,
            blocks / 128,
            4096,
            &vec![7u8; 25 * blocks],
        )
        .unwrap(),
    ];
    let mut times = [vec![], vec![]];
    for round in 0..12 {
        for i in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            let sum = black_box(&panels[i])
                .as_chunks::<8>()
                .0
                .iter()
                .fold(0u64, |acc, &v| acc.wrapping_add(u64::from_ne_bytes(v)));
            black_box(sum);
            if round >= 2 {
                times[i].push(start.elapsed().as_secs_f64());
            }
        }
    }
    for (mut t, p) in times.into_iter().zip(panels) {
        t.sort_by(f64::total_cmp);
        let mid = (t[4] + t[5]) / 2.;
        eprintln!(
            "bytes={} ms={} logical GB/s={}",
            p.len(),
            mid * 1e3,
            p.len() as f64 / mid / 1e9
        );
    }
}

#[test]
fn idle_recovery_and_atomic_commit() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    let lost = d.join(".panel-lost.oxf3.tmp");
    let other = d.join("user.tmp");
    fs::write(&lost, b"damaged").unwrap();
    fs::write(&other, b"keep").unwrap();
    recover(d).unwrap();
    assert!(!lost.exists());
    assert!(other.exists());
    let (mut source, root) = fixture();
    let path = publish_idle(d, &mut source, root.clone(), COST, 16384, || Ok(()))
        .unwrap()
        .unwrap();
    assert!(verify(&mut File::open(&path).unwrap(), source.digest())
        .unwrap()
        .0
        .extent
        .crc32
        .is_some());
    assert_eq!(
        publish_idle(d, &mut source, root, COST, 16384, || Ok(())).unwrap(),
        Some(path)
    );
    assert_eq!(fs::read_dir(d).unwrap().count(), 2);
}
#[test]
fn cancelled_partial_panel_never_published() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    let (mut source, root) = fixture();
    let mut saw_temp = false;
    let result = publish_idle(d, &mut source, root, COST, 16384, || {
        if fs::read_dir(d)?.next().is_some() {
            saw_temp = true;
            return Err(std::io::ErrorKind::Interrupted.into());
        }
        Ok(())
    });
    assert!(saw_temp && result.is_err());
    assert_eq!(fs::read_dir(d).unwrap().count(), 0);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Metal and a large verified panel"]
fn metal_mxfp4_wall() {
    check_metal_planes(4096, 16384);
}
