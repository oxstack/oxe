use image_resolver::{resolve, resolve_with, Http, Readiness, RemoteReader};
use image_spec::{families, Variant};
use serde_json::json;
use std::{
    cell::Cell,
    fs,
    io::{self, Read, Write},
    net::TcpListener,
};

fn prefix(value: serde_json::Value) -> Vec<u8> {
    let raw = value.to_string();
    let mut bytes = (raw.len() as u64).to_le_bytes().to_vec();
    bytes.extend(raw.as_bytes());
    bytes
}
#[test]
fn local_pipelines_cover_every_profile_without_promoting_miniatures() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("transformer");
    fs::create_dir(&dir).unwrap();
    for v in Variant::ALL {
        let fixture = families::synthetic(v).unwrap();
        fs::write(
            root.path().join("model_index.json"),
            fixture.config.to_string(),
        )
        .unwrap();
        let mut header = json!({});
        let mut offset = 0;
        for (name, t) in fixture.tensors {
            header[name] =
                json!({"shape":t.shape,"dtype":"BF16","data_offsets":[offset,offset+t.bytes]});
            offset += t.bytes;
        }
        let bytes = prefix(header);
        let mut file = fs::File::create(dir.join("model.safetensors")).unwrap();
        file.write_all(&bytes).unwrap();
        file.set_len(bytes.len() as u64 + offset).unwrap();
        let r = resolve(root.path().to_str().unwrap()).unwrap();
        assert_eq!(r.family, format!("{:?}", v.family()));
        assert_eq!(r.variant, Some(format!("{v:?}")));
        assert_eq!(r.weight_bytes, offset);
        assert_eq!(
            r.readiness,
            if matches!(v, Variant::Klein4B | Variant::Ideogram46) {
                Readiness::NeedsSetup
            } else {
                Readiness::RecognizedPending
            }
        );
        assert!(r.manifest.is_none());
    }
}
struct Mock {
    bytes: Cell<usize>,
    bad: Option<u64>,
}
impl RemoteReader for Mock {
    fn read(
        &self,
        url: &str,
        start: u64,
        count: usize,
        metadata: bool,
    ) -> io::Result<(Vec<u8>, u64)> {
        let (data, total) = if metadata {
            let data = if url.contains("/api/") {
                json!({"siblings":[{"rfilename":"model_index.json"},{"rfilename":"transformer/config.json"},{"rfilename":"transformer/model.safetensors.index.json"}]})
            } else if url.ends_with("model_index.json") {
                json!({"_class_name":"ZImageTurboPipeline"})
            } else if url.ends_with("config.json") {
                json!({})
            } else {
                json!({"weight_map":{"noise_refiner.a":"a.safetensors","b":"b.safetensors"}})
            };
            let raw = data.to_string().into_bytes();
            let len = raw.len() as u64;
            (raw, len)
        } else {
            let name = if url.ends_with("/a.safetensors") {
                "noise_refiner.a"
            } else {
                "b"
            };
            let data = prefix(
                json!({name:{"shape":[2147483648u64],"dtype":"BF16","data_offsets":[0,4294967296u64]}}),
            );
            let total = data.len() as u64 + (1u64 << 32);
            if let Some(n) = self.bad {
                assert_eq!((start, count), (0, 8));
                (n.to_le_bytes().to_vec(), total)
            } else {
                assert!(matches!((start, count), (0, 8) | (8, _)));
                let start = start as usize;
                (data[start..start + count].to_vec(), total)
            }
        };
        self.bytes.set(self.bytes.get() + data.len());
        assert!(self.bytes.get() < 256 * 1024);
        Ok((data, total))
    }
}
#[test]
fn ranged_shards_stop_before_payload() {
    for input in ["test/model", "https://huggingface.co/test/model"] {
        let reader = Mock {
            bytes: Cell::new(0),
            bad: None,
        };
        let report = resolve_with(input, &reader).unwrap();
        assert_eq!(report.weight_bytes, 8 << 30);
        assert_eq!(report.variant.as_deref(), Some("ZImageTurbo"));
        assert_eq!(report.readiness, Readiness::RecognizedPending);
        assert!(!report.local);
    }
}
#[test]
fn invalid_lengths_stop_at_prefix() {
    for n in [0, 9 << 20, u64::MAX] {
        let reader = Mock {
            bytes: Cell::new(0),
            bad: Some(n),
        };
        assert!(resolve_with(
            "https://huggingface.co/test/model/blob/main/a.safetensors",
            &reader
        )
        .is_err());
        assert_eq!(reader.bytes.get(), 8);
    }
}
#[test]
fn http_requires_exact_range() {
    for (status, range, ok) in [
        ("200 OK", "", false),
        (
            "206 Partial Content",
            "Content-Range: bytes 0-3/100\r\n",
            false,
        ),
        (
            "206 Partial Content",
            "Content-Range: bytes 8-11/100\r\n",
            true,
        ),
    ] {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/weights", server.local_addr().unwrap());
        let task = std::thread::spawn(move || {
            let (mut sock, _) = server.accept().unwrap();
            let mut req = Vec::new();
            while !req.ends_with(b"\r\n\r\n") {
                let mut b = [0];
                sock.read_exact(&mut b).unwrap();
                req.push(b[0]);
            }
            assert!(String::from_utf8(req)
                .unwrap()
                .to_lowercase()
                .contains("range: bytes=8-11"));
            write!(
                sock,
                "HTTP/1.1 {status}\r\n{range}Content-Length: 4\r\n\r\ntest"
            )
            .unwrap();
        });
        assert_eq!(Http.read(&url, 8, 4, false).is_ok(), ok);
        task.join().unwrap();
    }
}

#[test]
fn pending_extensions_cannot_enable_klein() {
    let d = tempfile::tempdir().unwrap();
    for (class, name, variant) in [
        (
            "Flux2Pipeline",
            "double_stream_modulation_img.lin.weight",
            "FLUX.2 Dev",
        ),
        (
            "ChromaPipeline",
            "distilled_guidance_layer.0.weight",
            "Chroma1-HD",
        ),
    ] {
        fs::write(
            d.path().join("model_index.json"),
            json!({"_class_name":class}).to_string(),
        )
        .unwrap();
        let mut bytes = prefix(json!({name:{"shape":[1],"dtype":"F32","data_offsets":[0,4]}}));
        bytes.extend([0; 4]);
        fs::write(d.path().join("model.safetensors"), bytes).unwrap();
        let r = resolve(d.path().to_str().unwrap()).unwrap();
        assert_eq!(r.variant.as_deref(), Some(variant));
        assert_eq!(r.readiness, Readiness::RecognizedPending);
        assert!(r.manifest.is_none());
    }
}

#[test]
fn gguf_prefix_is_bounded_and_uses_remote_length() {
    struct Gguf(Cell<usize>);
    impl RemoteReader for Gguf {
        fn read(
            &self,
            _url: &str,
            start: u64,
            count: usize,
            metadata: bool,
        ) -> io::Result<(Vec<u8>, u64)> {
            assert!(!metadata);
            assert_eq!(start as usize, self.0.get());
            self.0.set(self.0.get() + count);
            assert!(self.0.get() <= 65536);
            let mut bytes = b"GGUF".to_vec();
            bytes.extend(3u32.to_le_bytes());
            let name = b"noise_refiner.test";
            for n in [1, 0, name.len() as u64] {
                bytes.extend(n.to_le_bytes());
            }
            bytes.extend(name);
            bytes.extend(1u32.to_le_bytes());
            bytes.extend((1u64 << 30).to_le_bytes());
            bytes.extend(0u32.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            bytes.resize(65536, 0);
            Ok((bytes[start as usize..][..count].to_vec(), (1u64 << 32) + 96))
        }
    }
    let r = resolve_with(
        "https://huggingface.co/test/model/resolve/main/model.gguf",
        &Gguf(Cell::new(0)),
    )
    .unwrap();
    assert_eq!(r.weight_bytes, 1 << 32);
    assert!(!r.local);
}

#[test]
fn pointing_to_a_shard_checks_the_other_shards_too() {
    let dir = tempfile::tempdir().unwrap();
    let a = "model-00001-of-00002.safetensors";
    let b = "model-00002-of-00002.safetensors";
    fs::write(
        dir.path().join("model.safetensors.index.json"),
        json!({"weight_map":{"noise_refiner.x":a,"other":b}}).to_string(),
    )
    .unwrap();
    for (name, key) in [(a, "noise_refiner.x"), (b, "other")] {
        let mut data = prefix(json!({key:{"shape":[1],"dtype":"F32","data_offsets":[0,4]}}));
        data.extend([0; 4]);
        fs::write(dir.path().join(name), data).unwrap();
    }
    let pointer = dir.path().join(b);
    assert_eq!(resolve(pointer.to_str().unwrap()).unwrap().weight_bytes, 8);
    fs::write(dir.path().join(a), [0xff; 8]).unwrap();
    assert!(resolve(pointer.to_str().unwrap()).is_err());
}

#[test]
fn local_declarative_manifest_needs_real_companions() {
    for (variant, arch) in [
        (Variant::ZImageTurbo, "z-image-turbo"),
        (Variant::Schnell, "flux1-schnell"),
        (Variant::Dev, "flux1-dev"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let transformer = dir.path().join("dit.safetensors");
        let mut header = json!({});
        let mut offset = 0;
        for t in families::spec(variant).tensors {
            let end = offset + 2 * t.primary.shape.iter().product::<u64>();
            header[t.primary.name] =
                json!({"shape":t.primary.shape,"dtype":"BF16","data_offsets":[offset,end]});
            offset = end;
        }
        let data = prefix(header);
        let mut file = fs::File::create(&transformer).unwrap();
        file.write_all(&data).unwrap();
        file.set_len(data.len() as u64 + offset).unwrap();
        let manifest = dir.path().join("manifest.json");
        let bad = dir.path().join("bad");
        let mut config = json!({"architecture":arch,"transformer":transformer,"vae":bad});
        config[if variant == Variant::ZImageTurbo {
            "text_encoder"
        } else {
            "conditioning"
        }] = json!(bad);
        fs::write(&manifest, config.to_string()).unwrap();
        for missing in [true, false] {
            if !missing {
                fs::write(&bad, b"invalid").unwrap()
            }
            let report = resolve(manifest.to_str().unwrap()).unwrap();
            assert!(report.manifest.is_none());
            if variant == Variant::ZImageTurbo {
                assert!(report.inventory_verified);
                assert_eq!(report.readiness, Readiness::NeedsSetup);
            } else {
                assert_eq!(report.readiness, Readiness::RecognizedPending);
                assert!(report.next_step.contains("T5"));
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn hub_blob_preserves_snapshot_filename() {
    let root = tempfile::tempdir().unwrap();
    let snapshot = root.path().join("snapshots/revision");
    fs::create_dir_all(&snapshot).unwrap();
    fs::create_dir(root.path().join("blobs")).unwrap();
    let blob = format!("blobs/{}", "a".repeat(64));
    let mut bytes = prefix(
        json!({"distilled_guidance_layer.weight":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]}}),
    );
    bytes.push(0);
    fs::write(root.path().join(&blob), bytes).unwrap();
    let model = snapshot.join("model.safetensors");
    std::os::unix::fs::symlink(format!("../../{blob}"), &model).unwrap();
    let report = resolve(model.to_str().unwrap()).unwrap();
    assert_eq!(report.family, "Chroma");
    assert_eq!(report.weight_bytes, 1);
}
