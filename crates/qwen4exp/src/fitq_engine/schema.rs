//! Text tensor contract of the published 35B FP8 snapshot. `@` enumerates
//! trunk layers, `#` routed experts, `%` table parts and `*` vision blocks.
use super::*;
use serde_json::Value;

fn visit(mut check: impl FnMut(&str, &Value) -> Result<()>) -> Result<()> {
    let spec: Value = serde_json::from_str(include_str!("schema_35b.json"))?;
    for (key, record) in spec.as_object().ok_or_else(invalid)? {
        let layers = if key.contains('@') { 40 } else { 1 };
        for layer in 0..layers {
            if layers == 40
                && (if layer % 4 == 3 {
                    key.contains(".linear_attn.")
                } else {
                    key.contains(".self_attn.")
                })
            {
                continue;
            }
            let name = key.replace('@', &layer.to_string());
            if let Some((mark, count)) = [('#', 256), ('%', 128), ('*', 27)]
                .into_iter()
                .find(|(mark, _)| name.contains(*mark))
            {
                for i in 0..count {
                    check(&name.replace(mark, &i.to_string()), record)?;
                }
            } else {
                check(&name, record)?;
            }
        }
    }
    Ok(())
}

pub(super) fn validate(tensors: &Value, mtp: bool) -> Result<()> {
    visit(|name, spec| {
        if name.starts_with("model.visual.")
            || (!mtp && (name.starts_with("mtp.") || name.starts_with("L40.")))
        {
            return Ok(());
        }
        let r = &tensors[name];
        if r.is_null() && name.ends_with("ngram_embedding.weight_scale") {
            return Ok(());
        }
        let valid = match spec[1].as_str() {
            Some("bits") => r["kind"] == "signs" && r["block"] == 128,
            Some("mixed" | "fq6") => {
                r["kind"] == "packed"
                    && r["rot_in"] == 128
                    && r["rot_out"] == 128
                    && if spec[1] == "mixed" {
                        matches!(
                            r["code"].as_str(),
                            Some("t1p5" | "fq2" | "fq2p5" | "fq3" | "fq3p5" | "fq4" | "fq6")
                        )
                    } else {
                        r["code"] == "fq6"
                    }
            }
            _ => r["kind"] == "exact" && r["dtype"] == spec[1],
        };
        if !valid || r["role"] != spec[0] || r["shape"] != spec[2] {
            return Err(Error::other(format!("invalid FITQ tensor: {name}")));
        }
        Ok(())
    })
}

#[test]
fn published_35b_contract() {
    use serde_json::json;
    let mut c: Value = serde_json::from_str(include_str!("text_35b.json")).unwrap();
    validate_config(&c).unwrap();
    c["rope_parameters"]["rope_theta"] = json!(10000);
    assert!(validate_config(&c).is_err());
    let mut tensors = json!({});
    let mut counts = std::collections::BTreeMap::new();
    let mut mixed = 0;
    visit(|name, spec| {
        let mut r = json!({"shape":spec[2],"role":spec[0]});
        let dtype = match spec[1].as_str().unwrap() {
            "mixed" => {
                mixed += 1;
                if mixed % 2 == 0 {
                    "fq2p5"
                } else {
                    "fq3p5"
                }
            }
            other => other,
        };
        *counts.entry(dtype.to_owned()).or_insert(0) += 1;
        if dtype == "bits" {
            r["kind"] = json!("signs");
            r["block"] = json!(128);
        } else if dtype.starts_with("fq") {
            r["kind"] = json!("packed");
            r["rot_in"] = json!(128);
            r["rot_out"] = json!(128);
            r["code"] = json!(dtype);
        } else {
            r["kind"] = json!("exact");
            r["dtype"] = json!(dtype);
        }
        tensors[name] = r;
        Ok(())
    })
    .unwrap();
    assert_eq!(tensors.as_object().unwrap().len(), 33076);
    assert_eq!(
        json!(counts),
        json!({"bits":203,"BF16":993,"I64":3,"F8_E4M3":128,"fq2p5":15744,"fq3p5":15744,"fq6":261})
    );
    validate(&tensors, true).unwrap();
    tensors["mtp.layers.0.mlp.experts.255.down_proj.weight"]["shape"] = json!([512, 2048]);
    assert!(validate(&tensors, true).is_err());
    validate(&tensors, false).unwrap();
    tensors["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight"]
        ["dtype"] = json!("F8_E5M2");
    assert!(validate(&tensors, false).is_err());
}
