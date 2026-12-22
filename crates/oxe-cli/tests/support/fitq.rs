//! Tiny signed containers with a single exact tensor.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn canonical(mut value: Value) -> Vec<u8> {
    value.sort_all_objects();
    serde_json::to_vec(&value).unwrap()
}
fn header(kind: &str, group: &str, shard: Option<&[u8]>) -> Vec<u8> {
    let tensor = json!({"kind":"exact","dtype":"U8","shape":[1],"role":group,"layer":0});
    let mut doc = json!({"format":"FITQ","version":1,"tensors":{"w":tensor},"meta":{"snapshot":"1.0","architecture":"qwen4_moe","kind":kind,"config_sha256":sha(b"{}"),"names":{"head":"h","embedding":"e","experts":"x","layers":"l"},"tensor_sha256":{"w":sha(&[42])},"signature":"0".repeat(64)}});
    let mut records = doc["tensors"].clone();
    if let Some(data) = shard {
        doc["version"] = json!(2);
        doc["tile_order"] = json!("input_major");
        doc["meta"]["snapshot"] = json!("2.0-dev");
        doc["meta"]["shards"] = json!([{"file":"core.safetensors","group":group,"data_offset":1024,"bytes":data.len(),"sha256":sha(data)}]);
        doc["tensors"]["w"]["shard"] = json!(0);
        doc["tensors"]["w"]["parts"] = json!({"data":"w"});
    } else {
        doc["tensors"]["w"]["parts"] = json!({"data":[0,1]});
        records = doc["tensors"].clone();
    }
    doc["meta"]["weights_sha256"] = json!(sha(&canonical(
        json!({"tensor_sha256":doc["meta"]["tensor_sha256"],"tensors":records})
    )));
    doc["meta"]["signature"] = json!(sha(&canonical(doc.clone())));
    canonical(doc)
}
pub fn v1() -> Vec<u8> {
    let data = header("target", "core", None);
    let len = (16 + data.len()).next_multiple_of(64);
    let mut out = b"FITQ\x01\0\0\0".to_vec();
    out.extend(((len - 16) as u64).to_le_bytes());
    out.extend(data);
    out.resize(len, 32);
    out.push(42);
    out
}
pub fn v2(kind: &str) -> (Vec<u8>, Vec<u8>) {
    grouped(kind, "core")
}
pub fn grouped(kind: &str, group: &str) -> (Vec<u8>, Vec<u8>) {
    let mut shard = 1016u64.to_le_bytes().to_vec();
    shard.extend(canonical(json!({"__metadata__":{"format":"fitq","version":"2.0-dev","tile_order":"input_major","manifest":"fitq_manifest.json"},"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"__fitq_shard_pad":{"dtype":"U8","shape":[15359],"data_offsets":[1,15360]}})));
    shard.resize(1024, 32);
    shard.push(42);
    shard.resize(16384, 0);
    (header(kind, group, Some(&shard)), shard)
}
