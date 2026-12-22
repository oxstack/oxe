// SPDX-License-Identifier: MIT
use crate::{code::CodeId, container_v1::Container, container_v2::Folder, validate::*};
use serde_json::{json, Value};
use std::fs;
fn names() -> Value {
    json!({"head":"h","embedding":"e","experts":"x","layers":"l"})
}
fn signed(mut root: Value) -> String {
    root["meta"]["weights_sha256"] = json!(identity(&root, root["version"] == 2).unwrap());
    root["meta"]["signature"] = json!("0".repeat(64));
    root["meta"]["signature"] = json!(sha(canon(&root).as_bytes()));
    canon(&root)
}
fn v1_bytes(root: Value, data: &[u8]) -> Vec<u8> {
    let hdr = signed(root);
    let h = (16 + hdr.len()).next_multiple_of(64) - 16;
    let mut result = b"FITQ\x01\0\0\0".to_vec();
    result.extend((h as u64).to_le_bytes());
    result.extend(hdr.bytes());
    result.resize(16 + h, 32);
    result.extend(data);
    result
}
#[test]
fn v1_all_storage() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.fitq");
    let mut body = vec![];
    let mut root = json!({"format":"FITQ","version":1,"tensors":{},"meta":{"snapshot":"1.0","names":names(),"tensor_sha256":{}}});
    let f16 = 0x3c00u16.to_le_bytes();
    let mut add = |name: &str, mut record: Value, parts: Vec<(&str, Vec<u8>)>| {
        let mut raw = vec![];
        for (key, bytes) in parts {
            body.resize(body.len().next_multiple_of(64), 0);
            record["parts"][key] = json!([body.len(), bytes.len()]);
            body.extend(&bytes);
            raw.extend(bytes);
        }
        record["role"] = json!("core");
        record["layer"] = json!(0);
        root["tensors"][name] = record;
        root["meta"]["tensor_sha256"][name] = json!(sha(&raw));
    };
    add(
        "a",
        json!({"kind":"exact","dtype":"BOOL","shape":[]}),
        vec![("data", vec![1])],
    );
    add(
        "b",
        json!({"kind":"int8row","shape":[1,3]}),
        vec![("scale", f16.to_vec()), ("u8", vec![1, 2, 3])],
    );
    add(
        "c",
        json!({"kind":"packedrow","shape":[1,32],"unit":0.25,"code":"t3p5","centre":21.0,"effort":"1","L":24,"V":4,"kS":14}),
        vec![("scale", f16.to_vec()), ("streams", vec![0; 16])],
    );
    add(
        "d",
        json!({"kind":"packed","shape":[16,16],"unit":0.25,"code":"t6","centre":112.5,"effort":"1","L":32,"V":4,"kS":24,"rot_in":16,"rot_out":16,"sign_in":"f"}),
        vec![
            ("out_signs", vec![1, 2, 0, 0]),
            ("s_row", f16.repeat(16)),
            ("streams", vec![1; 192]),
        ],
    );
    add(
        "e",
        json!({"kind":"plain8","shape":[16,128],"rot_in":1,"rot_out":1,"sign_in":null}),
        vec![("s_row", f16.repeat(16)), ("u8", vec![1; 2048])],
    );
    add(
        "f",
        json!({"kind":"signs","shape":[16],"n":16,"block":16}),
        vec![("bits", vec![0; 4])],
    );
    add(
        "g",
        json!({"kind":"packed","shape":[16,128],"unit":0.25,"code":"t1p5","centre":126.35546875,"effort":"1","L":24,"V":4,"kS":6,"rot_in":1,"rot_out":1,"sign_in":null}),
        vec![("s_row", f16.repeat(16)), ("streams", vec![42; 384])],
    );
    let valid = v1_bytes(root.clone(), &body);
    fs::write(&path, &valid).unwrap();
    {
        let c = Container::open(&path).unwrap();
        assert_eq!(
            c.projection("g", &mut [0.; 16]).unwrap().weights,
            &[42; 384]
        );
        assert_eq!(c.plan("d").unwrap().unit, 0.25);
        assert_eq!(c.descriptor("d").unwrap().rot_in, 16);
        assert!(c.projection("d", &mut [0.; 16]).is_err());
        assert_eq!(c.projection("e", &mut [0.; 16]).unwrap().scales, &[1.; 16]);
        assert_eq!(c.part("b", "u8").unwrap(), [1, 2, 3]);
    }
    for pos in [0, 4, 8, 16, valid.len() - body.len() + 1, valid.len() - 1] {
        let mut data = valid.clone();
        data[pos] ^= 1;
        fs::write(&path, data).unwrap();
        assert!(Container::open(&path).is_err());
    }
    for len in [0, 7, 15, valid.len() - 1] {
        fs::write(&path, &valid[..len]).unwrap();
        assert!(Container::open(&path).is_err());
    }
    root["tensors"]["d"]["centre"] = json!(120.0);
    fs::write(&path, v1_bytes(root, &body)).unwrap();
    assert!(Container::open(&path).is_err());
}
fn v2_fixture(scale: f32) -> (Value, Vec<u8>) {
    let hdr = json!({"__metadata__":{"format":"fitq","version":"2.0-dev","tile_order":"input_major","manifest":"fitq_manifest.json"},"w.streams":{"dtype":"U32","shape":[8,1,20],"data_offsets":[0,640]},"__fitq_pad_0":{"dtype":"U8","shape":[128],"data_offsets":[640,768]},"w.s_row":{"dtype":"F32","shape":[16],"data_offsets":[768,832]},"__fitq_shard_pad":{"dtype":"U8","shape":[14528],"data_offsets":[832,15360]}});
    let mut shard = 1016u64.to_le_bytes().to_vec();
    shard.extend(canon(&hdr).bytes());
    shard.resize(1024, 32);
    shard.extend([42; 640]);
    shard.resize(1792, 0);
    let scales = scale.to_le_bytes().repeat(16);
    shard.extend(&scales);
    shard.resize(16384, 0);
    let mut payload = scales;
    payload.extend([42; 640]);
    let root = json!({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"snapshot":"2.0-dev","names":names(),"tensor_sha256":{"w":sha(&payload),"vision":sha(&[1])},"shards":[{"file":"core.safetensors","bytes":16384,"data_offset":1024,"sha256":sha(&shard),"group":"core"},{"file":"vision.safetensors","bytes":16384,"data_offset":1024,"sha256":"0".repeat(64),"group":"vision"}]},"tensors":{"w":{"shard":0,"kind":"packed","shape":[16,128],"role":"expert","layer":0,"unit":0.0625,"code":"fq2p5","effort":"1","rot_in":1,"rot_out":1,"sign_in":null,"tile_order":"input_major","parts":{"streams":"w.streams","s_row":"w.s_row"}},"vision":{"shard":1,"kind":"exact","dtype":"U8","shape":[1],"role":"vision","layer":-1,"parts":{"data":"vision"}}}});
    (root, shard)
}
#[test]
fn selective_shards_and_integrity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let manifest = path.join("fitq_manifest.json");
    let core = path.join("core.safetensors");
    let (root, data) = v2_fixture(f32::MIN_POSITIVE);
    fs::write(&manifest, signed(root.clone())).unwrap();
    fs::write(&core, &data).unwrap();
    let index = path.join("model.safetensors.index.json");
    fs::write(&index,canon(&json!({"weight_map":{"w.streams":"core.safetensors","w.s_row":"core.safetensors","vision":"vision.safetensors"}}))).unwrap();
    let f = Folder::open(path).unwrap();
    assert_eq!(f.plan("w").unwrap().unit, 0.0625);
    assert_eq!(f.load(0).unwrap().descriptor("w").unwrap().weights, 1024);
    assert_eq!(f.a8_block_size(), Some(128));
    assert_eq!(f.load(0).unwrap().part("w", "streams").unwrap(), [42; 640]);
    assert_eq!(
        f.load(0).unwrap().projection("w").unwrap().scales,
        &[f32::MIN_POSITIVE; 16]
    );
    assert!(f.load(1).is_err());
    fs::write(&core, &data[..16383]).unwrap();
    assert!(f.load(0).is_err());
    let mut dirty = data;
    dirty[1024] ^= 1;
    fs::write(&core, dirty).unwrap();
    assert!(f.load(0).is_err());
    fs::write(&index, "{\"weight_map\":{}}").unwrap();
    assert!(Folder::open(path).is_err());
    fs::remove_file(index).unwrap();
    let side = path.join("cuteafd.json");
    fs::write(&side, r#"{"tile_order":"output_major"}"#).unwrap();
    assert!(Folder::open(path).is_err());
    fs::remove_file(side).unwrap();
    for (field, bad) in [
        ("code", json!("fq1p75")),
        ("code", json!("t2")),
        ("shape", json!([u64::MAX - 15, 128])),
        ("shard", json!(99)),
        ("rot_in", json!(8)),
        ("tile_order", json!("output_major")),
    ] {
        let mut doc = root.clone();
        doc["tensors"]["w"][field] = bad;
        fs::write(&manifest, signed(doc)).unwrap();
        assert!(Folder::open(path).is_err(), "{field}");
    }
    // Even a freshly signed manifest and matching shard hash may not bless an
    // overlapping safetensors range or wrong stream width.
    for (before, after) in [("[640,768]", "[639,768]"), ("[8,1,20]", "[8,1,21]")] {
        let (mut doc, mut shard) = v2_fixture(1.);
        let pos = shard
            .windows(before.len())
            .position(|w| w == before.as_bytes())
            .unwrap();
        shard[pos..pos + before.len()].copy_from_slice(after.as_bytes());
        doc["meta"]["shards"][0]["sha256"] = json!(sha(&shard));
        fs::write(&manifest, signed(doc)).unwrap();
        fs::write(&core, shard).unwrap();
        assert!(Folder::open(path).unwrap().load(0).is_err());
    }
    let mut doc = root.clone();
    doc["meta"]["required_features"] = json!(["unknown"]);
    fs::write(&manifest, signed(doc)).unwrap();
    assert!(Folder::open(path).is_err());
    let mut doc = root.clone();
    doc["meta"]["a8_block_size"] = Value::Null;
    fs::write(&manifest, signed(doc)).unwrap();
    assert_eq!(Folder::open(path).unwrap().a8_block_size(), None);
    fs::write(&manifest, signed(root).replace("0.0625", "0.125")).unwrap();
    assert!(Folder::open(path).is_err());
    for scale in [0., -1., f32::NAN, f32::INFINITY, f32::from_bits(1)] {
        let (root, data) = v2_fixture(scale);
        fs::write(&manifest, signed(root)).unwrap();
        fs::write(&core, data).unwrap();
        assert!(Folder::open(path).unwrap().load(0).is_err());
    }
}
#[test]
fn padding_and_duplicates() {
    assert!(parse(br#"{"k":1,"\u006b":2}"#).is_err());
    for k in ["bits", "out_signs"] {
        assert!(payload(&json!({"shape":[17]}), k, &[0, 0, 2, 0], true).is_err());
    }
    for id in [CodeId::T2p5, CodeId::T3p5] {
        let mut data = vec![0; id.spec().tile_bytes.div_ceil(32) * 4];
        data[(id.spec().b * 8).div_ceil(32) * 4 - 4] = 1;
        assert!(payload(
            &json!({"kind":"packedrow","code":id.name(),"shape":[1,32]}),
            "streams",
            &data,
            false
        )
        .is_err());
    }
}

#[test]
fn eager_group_selection_and_preverified_payloads() {
    use crate::container_v2::OpenOptions;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let manifest = path.join("fitq_manifest.json");
    let core = path.join("core.safetensors");
    let vision = path.join("vision.safetensors");
    let (root, data) = v2_fixture(1.);
    fs::write(&manifest, signed(root.clone())).unwrap();
    fs::write(&core, &data).unwrap();
    // A sparse, invalid shard: selected open must not even parse its header.
    let skipped = fs::File::create(&vision).unwrap();
    skipped.set_len(16384).unwrap();
    let opts = OpenOptions {
        groups: Some(&["core", "experts"]),
        preverified: false,
    };
    let open = |opts| Folder::open_with_options(path, opts);
    assert!(open(OpenOptions::default()).is_err());
    // Stat still succeeds but an attempted read-only open fails for non-root.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&vision, fs::Permissions::from_mode(0o000)).unwrap();
    }
    {
        let f = open(opts).unwrap();
        assert!(f.mapped(1).is_none());
        assert_eq!(
            f.mapped(0).unwrap().part("w", "streams").unwrap(),
            [42; 640]
        );
    }
    skipped.set_len(16383).unwrap();
    assert!(open(opts).is_err());
    skipped.set_len(16384).unwrap();
    let fast = OpenOptions {
        preverified: true,
        ..opts
    };
    let mut dirty = data.clone();
    dirty[1024] ^= 1;
    fs::write(&core, dirty).unwrap();
    assert!(open(opts).is_err());
    assert!(open(fast).unwrap().load(0).is_err()); // explicit load stays strict
    fs::write(&core, &data[..16383]).unwrap();
    assert!(open(fast).is_err());
    let mut invalid = data.clone();
    invalid[1792..1796].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&core, invalid).unwrap();
    assert!(open(fast).is_err());
    let mut invalid = data.clone();
    invalid[..8].fill(0);
    fs::write(&core, invalid).unwrap();
    assert!(open(fast).is_err());
    fs::write(&core, data).unwrap();
    let text = signed(root.clone());
    for bad in [
        text[..text.len() - 1].to_owned(),
        text.replace("\"group\":\"vision\"", "\"group\":\"other\""),
        "{}".into(),
    ] {
        fs::write(&manifest, bad).unwrap();
        assert!(open(fast).is_err());
    }
    let mut bad = root;
    bad["meta"]["shards"][1]["data_offset"] = json!(1025);
    fs::write(&manifest, signed(bad)).unwrap();
    assert!(open(fast).is_err());
}

#[cfg(unix)]
#[test]
fn links_cannot_supply_manifest_sidecars_or_shards() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let (root, data) = v2_fixture(1.);
    let manifest = path.join("fitq_manifest.json");
    let source = path.join("source");
    fs::write(&source, signed(root)).unwrap();
    symlink(&source, &manifest).unwrap();
    assert!(Folder::open(path).is_err());
    fs::remove_file(&manifest).unwrap();
    fs::rename(&source, &manifest).unwrap();
    let side = path.join("cuteafd.json");
    symlink(&source, &side).unwrap();
    assert!(Folder::open(path).is_err());
    fs::write(&source, "{}").unwrap();
    assert!(Folder::open(path).is_err());
    fs::remove_file(side).unwrap();
    fs::write(&source, data).unwrap();
    symlink(&source, path.join("core.safetensors")).unwrap();
    assert!(Folder::open(path).unwrap().load(0).is_err());
}

#[test]
fn t1p5_container() {
    assert_eq!(CodeId::T1p5.code_id(), Some(7));
    let dir = tempfile::tempdir().unwrap();
    let (mut root, mut data) = v2_fixture(1.);
    let mut hdr = parse(&data[8..1024]).unwrap();
    hdr["w.streams"]["shape"] = json!([8, 1, 12]);
    hdr["w.streams"]["data_offsets"] = json!([0, 384]);
    hdr["__fitq_pad_0"]["shape"] = json!([384]);
    hdr["__fitq_pad_0"]["data_offsets"] = json!([384, 768]);
    let text = canon(&hdr);
    data[8..1024].fill(32);
    data[8..8 + text.len()].copy_from_slice(text.as_bytes());
    data[1408..1792].fill(0);
    root["tensors"]["w"]["code"] = json!("t1p5");
    root["tensors"]["w"].as_object_mut().unwrap().remove("unit");
    root["meta"]["shards"][0]["sha256"] = json!(sha(&data));
    root["meta"]["tensor_sha256"]["w"] =
        json!(sha(&[&data[1792..1856], &data[1024..1408]].concat()));
    fs::write(dir.path().join("fitq_manifest.json"), signed(root)).unwrap();
    fs::write(dir.path().join("core.safetensors"), data).unwrap();
    let folder = Folder::open(dir.path()).unwrap();
    let shard = folder.load(0).unwrap();
    let p = shard.projection("w").unwrap();
    assert_eq!(p.plan.unit.to_bits(), 0x3c99e99b);
    assert_eq!(p.weights, &[42; 384]);
    assert_eq!(p.plan.code, CodeId::T1p5);
}

fn safe_file(header: Value, body: &[u8]) -> Vec<u8> {
    let text = canon(&header);
    let len = text.len().next_multiple_of(8);
    let mut data = (len as u64).to_le_bytes().to_vec();
    data.extend(text.bytes());
    data.resize(len + 8, 32);
    data.extend(body);
    data
}
#[test]
fn mapped_ple() {
    use crate::mmap_vq::MmapVq;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ple.safetensors");
    for (count, d, stride) in [(32, 4, 20), (256, 8, 16)] {
        let mut body = vec![0; stride];
        let ids: Vec<_> = (0..128 / d).map(|i| (i * 19 + 7) % count).collect();
        if d == 4 {
            for group in ids.as_chunks::<8>().0 {
                let bits = group.iter().rev().fold(0u64, |v, &i| (v << 5) | i as u64);
                body.extend(&bits.to_le_bytes()[..5]);
            }
        } else {
            body.extend(ids.iter().map(|&x| x as u8));
        }
        for i in 0..count * d {
            body.extend((i as f32).to_le_bytes());
        }
        let n = body.len();
        let mut h = json!({"x.vq_codes":{"dtype":"U8","shape":[2,stride],"data_offsets":[0,2*stride]},
        "x.vq_codebook":{"dtype":"F32","shape":[count,d],"data_offsets":[2*stride,n]}});
        if d == 4 {
            body.extend([0, 60, 0, 64]);
            h["x.vq_scales"] = json!({"dtype":"F16","shape":[2,1],"data_offsets":[n,n+4]});
        }
        let data = safe_file(h.clone(), &body);
        fs::write(&path, &data).unwrap();
        let digest = sha(&data);
        assert!(MmapVq::open(&path, "x", &"0".repeat(64)).is_err());
        #[cfg(unix)]
        {
            let link = dir.path().join(format!("link{d}"));
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert!(MmapVq::open(link, "x", &digest).is_err());
        }
        let table = MmapVq::open(&path, "x", &digest).unwrap();
        assert_eq!((table.rows(), table.dim()), (2, 128));
        let mut out = [0.; 128];
        table.lookup(1, &mut out).unwrap();
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(
                v,
                (ids[i / d] * d + i % d) as f32 * if d == 4 { 2. } else { 1. }
            );
        }
        assert!(table.lookup(2, &mut out).is_err());
        assert!(table.lookup(1, &mut out[..127]).is_err());
        drop(table);
        for offsets in [json!([0, n - 2 * stride]), json!([2 * stride, u64::MAX])] {
            h["x.vq_codebook"]["data_offsets"] = offsets;
            let data = safe_file(h.clone(), &body);
            fs::write(&path, &data).unwrap();
            assert!(MmapVq::open(&path, "x", &sha(&data)).is_err());
        }
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn grouped_experts() {
    use crate::{
        activation::Activation128,
        cpu::{Backend, Projection},
        descriptor::{MatrixPlan, TileOrder},
        mmap_vq::UltraShard,
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("weights.safetensors");
    let n = 128;
    let k = 768;
    for code in [CodeId::T1p5, CodeId::T2, CodeId::T2p5] {
        let size = code.spec().tile_bytes;
        let w = k * size / 1024;
        let plan = MatrixPlan {
            n,
            k,
            unit: 1.,
            order: TileOrder::OutputMajor,
            code,
        };
        let raw: Vec<_> = (0..plan.bytes().unwrap())
            .map(|i| ((i * 17 + i / 101) % 251) as u8)
            .collect();
        let stacked = code != CodeId::T2;
        let mut body = if stacked { vec![0; raw.len()] } else { vec![] };
        for row in raw.chunks_exact(k / 16 * size) {
            for group in row.chunks(32 * size) {
                for plane in 0..size / 16 {
                    for tile in group.chunks_exact(size) {
                        if code == CodeId::T2p5 && plane == 4 {
                            for bank in tile.as_chunks::<20>().0 {
                                body.extend(&bank[16..]);
                            }
                        } else {
                            let start = plane * if code == CodeId::T2p5 { 20 } else { 16 };
                            body.extend(&tile[start..start + 16]);
                        }
                    }
                }
            }
        }
        let mut h = json!({});
        let mut add = |name: &str, dt: &str, mut dims: Vec<usize>, lo: usize, hi: usize| {
            if stacked && name != "isign" {
                dims.insert(0, 2);
            }
            h[format!("x.tq_{name}")] = json!({"dtype":dt,"shape":dims,"data_offsets":[lo,hi]});
        };
        let e = 1 + usize::from(stacked);
        let a = body.len();
        add("words", "U32", vec![n, w], 0, a);
        body.extend(1f32.to_le_bytes().repeat(n * e));
        let b = body.len();
        add("rscale", "F32", vec![n], a, b);
        body.extend([0; 96]);
        add("isign", "U32", vec![3, 8], b, b + 96);
        body.resize(body.len() + e * 16, 0);
        add("osign", "U32", vec![1, 4], b + 96, body.len());
        let data = safe_file(h, &body);
        fs::write(&path, &data).unwrap();
        let shard = UltraShard::open(&path, &sha(&data)).unwrap();
        assert!(shard.expert("x", e).is_err());
        let ex = shard.expert("x", e - 1).unwrap();
        assert_eq!(ex.projection.plan.code, code);
        let reference = Projection {
            plan,
            weights: &raw,
            scales: &[1.; 128],
            out_signs: Some(&[0; 16]),
        };
        // A signed impulse spreads equally across each 256-wide transform.
        let mut impulse = vec![0.; k];
        impulse[0] = 16.;
        let mut check = [Activation128::prepare(&[0.; 128], None).unwrap(); 6];
        ex.prepare_rows(&impulse, &mut [0.; 256], &mut check)
            .unwrap();
        for block in &check[..2] {
            assert_eq!(block.q, [127; 128]);
            assert!((block.scale - 1. / 127.).abs() < 1e-8);
        }
        assert_eq!(check[2].q, [0; 128]);
        for t in 1..=16 {
            let x: Vec<_> = (0..t * k).map(|i| (i % 73) as f32 - 31.).collect();
            let mut acts = vec![Activation128::prepare(&[0.; 128], None).unwrap(); t * k / 128];
            ex.prepare_rows(&x, &mut [0.; 256], &mut acts).unwrap();
            let mut expected = vec![0.; n * t];
            reference
                .project(&acts, &mut expected, Backend::Sdot)
                .unwrap();
            for backend in [Backend::Sdot, Backend::I8mm] {
                if matches!(backend, Backend::I8mm)
                    && !std::arch::is_aarch64_feature_detected!("i8mm")
                {
                    continue;
                }
                let mut out = vec![0.; n * t];
                ex.projection
                    .project_range(0, n, &acts, &mut out, backend)
                    .unwrap();
                assert_eq!(out, expected, "{code:?} T={t}");
            }
        }
    }
}
