use image_spec::{families::*, *};
use serde_json::json;
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "image-spec-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn safe(path: &Path, header: &str, payload: u64) {
    let mut f = File::create(path).unwrap();
    let len = u64::try_from(header.len()).unwrap();
    f.write_all(&len.to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.set_len(len.checked_add(8).unwrap().checked_add(payload).unwrap())
        .unwrap();
}

#[test]
fn sparse_files_round_trip_all_families() {
    let dir = Temp::new();
    let p = dir.0.join("diffusion_pytorch_model.safetensors");
    for v in Variant::ALL {
        let inv = synthetic(v).unwrap();
        let mut header = json!({});
        let mut offset = 0u64;
        for (name, t) in &inv.tensors {
            let end = offset.checked_add(t.bytes).unwrap();
            header[name] = json!({"shape":t.shape,"dtype":"BF16","data_offsets":[offset,end]});
            offset = end;
        }
        safe(&p, &header.to_string(), offset);
        let loaded = Inventory::open(&p).unwrap();
        assert_eq!(loaded.tensors, inv.tensors);
        validate(&miniature(v), &loaded).unwrap();
    }
}

#[test]
fn diffusers_directory_checks_every_index_mapping() {
    let dir = Temp::new();
    let root = &dir.0;
    let sub = root.join("transformer");
    fs::create_dir(&sub).unwrap();
    fs::write(
        root.join("model_index.json"),
        r#"{"_class_name":"QwenImageEditPipeline"}"#,
    )
    .unwrap();
    fs::write(sub.join("config.json"), r#"{"num_layers":60}"#).unwrap();
    let index = sub.join("diffusion_pytorch_model.safetensors.index.json");
    for (file, key) in [
        ("1.safetensors", "txt_norm.weight"),
        ("2.safetensors", "img_in.weight"),
    ] {
        safe(
            &sub.join(file),
            &json!({key:{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}).to_string(),
            4,
        );
    }
    let write = |map| {
        fs::write(
            &index,
            json!({"weight_map":map,"metadata":{"total_size":8}}).to_string(),
        )
        .unwrap()
    };
    write(json!({"txt_norm.weight":"1.safetensors","img_in.weight":"2.safetensors"}));
    let inv = Inventory::open(root).unwrap();
    assert_eq!(inv.config["num_layers"], 60);
    assert_eq!(detect(&inv).unwrap().variant, Some(Variant::QwenImageEdit));
    assert_eq!(inv.weight_bytes().unwrap(), 8);
    for bad in [
        json!({"txt_norm.weight":"../1.safetensors"}),
        json!({"txt_norm.weight":"2.safetensors","img_in.weight":"1.safetensors"}),
        json!({"txt_norm.weight":"1.safetensors","missing":"1.safetensors"}),
        json!({}),
    ] {
        write(bad);
        assert!(Inventory::open(&index).is_err());
    }
}

#[test]
fn reject_bad_headers_and_ranges() {
    let dir = Temp::new();
    let file = dir.0.join("test.safetensors");
    for header in [
        r#"{"w":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,4]}}"#,
        r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[18446744073709551615,3]}}"#,
        r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
    ] {
        safe(&file, header, 4);
        assert!(Inventory::open(&file).is_err());
    }
    fs::write(&file, u64::MAX.to_le_bytes()).unwrap();
    assert!(Inventory::open(&file).is_err());
}

#[test]
fn gguf_normalizes_axes_and_checks_quantized_bounds() {
    let dir = Temp::new();
    let file = dir.0.join("test.gguf");
    for offset in [0u64, 32, u64::MAX] {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        for n in [1u64, 0, 1] {
            bytes.extend(n.to_le_bytes());
        }
        bytes.push(b'w');
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(32u64.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32).checked_add(68).unwrap(), 0);
        fs::write(&file, bytes).unwrap();
        let result = Inventory::open(&file);
        if offset == 0 {
            let inv = result.unwrap();
            assert_eq!(
                inv.tensors["w"],
                Tensor {
                    shape: vec![2, 32],
                    dtype: Dtype::Ggml(8),
                    bytes: 68
                }
            );
        } else {
            assert!(result.is_err())
        }
    }
}

#[test]
fn duplicate_index_keys_are_never_overwritten() {
    let dir = Temp::new();
    let index = dir.0.join("model.safetensors.index.json");
    fs::write(
        &index,
        r#"{"weight_map":{"w":"other.safetensors","w":"actual.safetensors"}}"#,
    )
    .unwrap();
    safe(
        &dir.0.join("actual.safetensors"),
        r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        4,
    );
    assert!(Inventory::open(index)
        .unwrap_err()
        .message
        .contains("duplicate"));
}

#[test]
fn gguf_rejects_excessive_counts_before_parsing_tables() {
    let dir = Temp::new();
    let path = dir.0.join("oversize.gguf");
    for (tensors, metadata) in [(100_001u64, 0u64), (1, 16_385)] {
        let mut f = File::create(&path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&tensors.to_le_bytes()).unwrap();
        f.write_all(&metadata.to_le_bytes()).unwrap();
        f.set_len(1 << 32).unwrap();
        assert!(Inventory::open(&path)
            .unwrap_err()
            .message
            .contains("count exceeds"));
    }
}

#[cfg(unix)]
#[test]
fn snapshot_shards_and_scalar_metadata() {
    use std::os::unix::fs::symlink;
    let dir = Temp::new();
    let snapshot = dir.0.join("snapshots/revision/transformer");
    fs::create_dir_all(&snapshot).unwrap();
    let blobs = dir.0.join("blobs");
    fs::create_dir(&blobs).unwrap();
    let index = snapshot.join("model.safetensors.index.json");
    let mut map = json!({});
    for (name, dtype, size) in [("scaled_fp8", "F32", 4), ("ema.num_updates", "I64", 8)] {
        let shard = format!("{name}.safetensors");
        safe(
            &blobs.join(name),
            &json!({name:{"dtype":dtype,"shape":[],"data_offsets":[0,size]}}).to_string(),
            size,
        );
        symlink(format!("../../../blobs/{name}"), snapshot.join(&shard)).unwrap();
        map[name] = json!(shard);
    }
    fs::write(&index, json!({"weight_map":map}).to_string()).unwrap();
    let inv = Inventory::open(&index).unwrap();
    assert!(inv.tensors["scaled_fp8"].shape.is_empty());
    assert_eq!(inv.tensors["scaled_fp8"].bytes, 4);
    assert_eq!(inv.weight_bytes().unwrap(), 12);
    let shard = snapshot.join("scaled_fp8.safetensors");
    let outside = dir.0.join("outside");
    fs::copy(blobs.join("scaled_fp8"), &outside).unwrap();
    for target in [&outside, &blobs] {
        fs::remove_file(&shard).unwrap();
        symlink(target, &shard).unwrap();
        assert!(Inventory::open(&index).is_err());
    }
}
