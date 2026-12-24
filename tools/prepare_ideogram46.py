"""Prepare a licensed local BF16 snapshot for oxe. No model downloads."""
import argparse
import json
from pathlib import Path
import re
import runpy
import subprocess

import gguf
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def text_name(key):
    if key.endswith("embed_tokens.weight") and "visual" not in key:
        return "token_embd.weight"
    match = re.fullmatch(r"(?:(?:model|language_model)\.)*layers\.(\d+)\.(.+)\.weight", key)
    if not match:
        return None
    suffix = {
        "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
        "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
        "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
        "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
    }.get(match[2])
    return f"blk.{match[1]}.{suffix}.weight" if suffix else None


def language_stack(root, output):
    cfg = json.loads((root / "text_encoder/config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    for key, value in dict(hidden_size=4096, num_attention_heads=32,
                           num_key_value_heads=8, intermediate_size=12288,
                           num_hidden_layers=36, vocab_size=151936).items():
        if cfg.get(key) != value:
            raise ValueError(f"Unexpected Qwen3-VL {key}")
    writer = gguf.GGUFWriter(output, "qwen3")
    writer.add_embedding_length(4096)
    writer.add_block_count(36)
    writer.add_head_count(32)
    writer.add_head_count_kv(8)
    writer.add_key_length(128)
    writer.add_feed_forward_length(12288)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_rope_freq_base(5_000_000.)
    tokenizer = json.loads((root / "tokenizer/tokenizer.json").read_text())
    tokens = [f"[UNUSED_{i}]" for i in range(151936)]
    types = [5] * len(tokens)
    for token, index in tokenizer["model"]["vocab"].items():
        tokens[index], types[index] = token, 1
    for item in tokenizer["added_tokens"]:
        index = item["id"]
        tokens[index], types[index] = item["content"], 3 if item["special"] else 4
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen2")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    writer.add_eos_token_id(tokens.index("<|im_end|>"))
    writer.add_token_merges([m if isinstance(m, str) else " ".join(m)
                             for m in tokenizer["model"]["merges"]])
    sources = []
    for shard in sorted((root / "text_encoder").glob("*.safetensors")):
        with safe_open(shard, framework="pt") as tensors:
            for key in tensors.keys():
                name = text_name(key)
                if not name:
                    continue
                tensor = tensors.get_tensor(key)
                fmt = {torch.bfloat16: gguf.GGMLQuantizationType.BF16,
                       torch.float16: gguf.GGMLQuantizationType.F16,
                       torch.float32: gguf.GGMLQuantizationType.F32}[tensor.dtype]
                writer.add_tensor_info(name, tensor.shape, tensor.view(torch.int16).numpy().dtype,
                                       tensor.nbytes, raw_dtype=fmt)
                sources.append((shard, key))
    if len(sources) != 397:
        raise ValueError(f"Expected 397 Qwen tensors, found {len(sources)}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for shard, key in sources:
        with safe_open(shard, framework="pt") as tensors:
            writer.write_tensor_data(tensors.get_tensor(key).view(torch.int16).numpy())
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter-inventory", action="store_true",
                        help="report local Magic Prompt LoRA file presence without loading it")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.oracle).decode()
    if not revision.startswith("8d4685de"):
        parser.error("expected ideogram-oss/ideogram4.6 at 8d4685de")
    src = args.oracle / "src/ideogram4"
    stats = runpy.run_path(str(src / "latent_norm.py"))
    convert = runpy.run_path(str(src / "autoencoder.py"))["convert_diffusers_state_dict"]
    root, out = args.snapshot.resolve(), args.output.resolve()
    if args.adapter_inventory:
        adapter = root / "magic_prompt_lora"
        expected = ("adapter_config.json", "adapter_model.safetensors",
                    "lm_head.safetensors", "system_prompts.json")
        missing = [name for name in expected if not (adapter / name).is_file()]
        print(json.dumps({"magic_prompt_lora": {"missing": missing,
                          "files_complete": not missing, "native_loading": False}}))
    vae, = (root / "vae").glob("*.safetensors")
    out.mkdir(parents=True, exist_ok=False)
    save_file(convert(load_file(vae)), out / "vae.safetensors")
    language_stack(root, out / "text.gguf")
    manifest = dict(architecture="ideogram-4.6", transformer=str(root / "transformer"),
                    text_encoder=str(out / "text.gguf"), vae=str(out / "vae.safetensors"),
                    stats=dict(shift=stats["LATENT_SHIFT"], scale=stats["LATENT_SCALE"]))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
