//! Fixed profiles. All dimensions and loop bounds come from this module,
//! never from the checkpoint. Miniatures share the production mapping code.
use crate::*;
use Role::*;
mod flux1;
mod flux2;
mod ideogram46;
mod qwen_image;
mod z_image;

pub fn spec(variant: Variant) -> ImageSpec {
    build(variant, false)
}
pub fn miniature(variant: Variant) -> ImageSpec {
    build(variant, true)
}
pub fn synthetic(variant: Variant) -> Result<Inventory> {
    let model = miniature(variant);
    let mut inv = Inventory {
        config: serde_json::json!({"image_variant": variant}),
        ..Default::default()
    };
    for t in model.tensors {
        inv.insert(
            t.primary.name,
            Tensor::new(t.primary.shape, Dtype::Safe(SafeDtype::BF16))?,
        )?;
    }
    Ok(inv)
}
fn build(variant: Variant, tiny: bool) -> ImageSpec {
    use Family::*;
    let family = variant.family();
    let (
        topology,
        encoder,
        vae,
        packed_width,
        hidden,
        head_dim,
        intermediate,
        context_width,
        blocks,
        single_blocks,
    ) = match family {
        Flux2Klein => (
            Topology::DoubleSingleStream,
            TextEncoder::Qwen3_4B,
            Vae::Flux2,
            128,
            3072,
            128,
            9216,
            7680,
            5,
            20,
        ),
        Ideogram46 => (
            Topology::UnifiedDit,
            TextEncoder::IdeogramQwen,
            Vae::Ideogram46,
            128,
            4608,
            256,
            12288,
            53248,
            34,
            0,
        ),
        ZImage => (
            Topology::RefinerJointStream,
            TextEncoder::Qwen3_4B,
            Vae::Flux1,
            64,
            3840,
            128,
            10240,
            2560,
            30,
            0,
        ),
        Flux1 => (
            Topology::DoubleSingleStream,
            TextEncoder::ClipAndT5,
            Vae::Flux1,
            64,
            3072,
            128,
            12288,
            4096,
            19,
            38,
        ),
        QwenImage => (
            Topology::JointMmDit,
            TextEncoder::Qwen25Vl,
            Vae::QwenImage,
            64,
            3072,
            128,
            12288,
            3584,
            60,
            0,
        ),
    };
    let mut s = ImageSpec {
        family,
        variant,
        topology,
        execution: family.execution(),
        certification: Certification::Recognized,
        capabilities: Capabilities {
            generate: true,
            edit: matches!(
                variant,
                Variant::Ideogram46 | Variant::Kontext | Variant::QwenImageEdit
            ),
            lora: false,
        },
        text: TextContract {
            encoder,
            context_width: if tiny { 256 } else { context_width },
            pooled_width: (family == Flux1).then_some(if tiny { 128 } else { 768 }),
        },
        vae: VaeContract {
            model: vae,
            packed_width,
            reference_width: (family == Ideogram46).then_some(512),
        },
        hidden: if tiny { 128 } else { hidden },
        head_dim: if tiny { 32 } else { head_dim },
        intermediate: if tiny { 256 } else { intermediate },
        blocks: if tiny { 2 } else { blocks },
        single_blocks: if tiny {
            single_blocks.min(2)
        } else {
            single_blocks
        },
        tensors: Vec::new(),
    };
    match family {
        Flux2Klein => flux2::declare(&mut s),
        Flux1 => flux1::declare(&mut s),
        Ideogram46 => ideogram46::declare(&mut s),
        ZImage => z_image::declare(&mut s),
        QwenImage => qwen_image::declare(&mut s),
    }
    s
}

impl ImageSpec {
    fn add(
        &mut self,
        role: Role,
        name: impl Into<String>,
        shape: impl Into<Vec<u64>>,
    ) -> &mut TensorSpec {
        self.tensors.push(TensorSpec {
            role,
            primary: Mapping {
                name: name.into(),
                shape: shape.into(),
            },
            aliases: vec![],
            split: vec![],
        });
        self.tensors.last_mut().unwrap()
    }
    fn linear(
        &mut self,
        role: Role,
        path: &str,
        out: u64,
        input: u64,
        bias: bool,
    ) -> &mut TensorSpec {
        if bias {
            self.add(Bias, format!("{path}.bias"), [out]);
        }
        self.add(role, format!("{path}.weight"), [out, input])
    }
    fn projection(&mut self, path: &str, split: [String; 3], bias: bool) {
        let h = self.hidden;
        if bias {
            self.add(Bias, format!("{path}.bias"), [3 * h])
                .pieces(split.clone().map(|p| format!("{p}.bias")), h);
        }
        self.linear(Qkv, path, 3 * h, h, false)
            .pieces(split.map(|p| format!("{p}.weight")), h);
    }
}
