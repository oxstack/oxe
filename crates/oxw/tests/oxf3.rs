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
