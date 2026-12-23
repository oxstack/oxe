# SPDX-License-Identifier: MIT
"""Check the linked image. Worker functions and lock-owning kernels may use HVX."""
from collections import Counter
import re
import sys

drivers = re.compile(
    r"oxn_rms_quant|oxn_vae_band|oxn_vae_conv|oxn_hmx_fitq_dot|oxn_bf16_run|oxn_moe_fitq_run|oxn_fitq_run|oxn_native_batch|oxn_skel_handle_invoke|op_.*|probe_copy|exec_.*_locked|session_stop|power_(vote|release)|"
    r"oxn_gemm_hmx[23]?|oxn_hmx_.*dot_block.*|oxn_gemm_w8a8_hmx|"
    r"oxn_(attn|dsa|hc_chain|moe_ffn|moe_w4a8|k1|nemo_mxfp4)_run|oxn_dsa_run_stream|oxn_dmatest|"
    r"nemo_mxfp4_(dot_block|validate_descs|wait_seq|push_1d)|"
    r"oxn_vdraft_.*|vdraft_(?:bar_reset|sincos_f64|rope_row|kt_offset|transfer_slot)|"
    r"oxn_nemo_gdp_run|gdp_(?:push_.*|cycles|align128|ranges_overlap|layout_for_ct)|"
    r"hc_run_.*|moe_.*run_proj|moe_w4a8_dot_block.*|(?:attn|dsa)_hmx_dot_strided|"
    r"oxn_hvx_(pool_.*|t0_lock|worker_main)|oxn_.*_check|oxn_.*_vtcm_.*|"
    r"(attn_|dsa_|hc_|moe_|w8a8_)?(wait.*|push_.*)|moe_w4a8_push_obuf|"
    r"oxn_ffn_edge_bytes|oxn_attn_choose_plan|oxn_native_bytes|oxn_moe_strip32_bytes|"
    r"w4a8_plan_view|hc_pick_.*|oxn_moe_init_lut_vtcm|"
    r"dma_queue_.*|dma_ring_.*|push|w4a8_run_prequant_pass"
)
# Reject vector instructions outside the known pool jobs, their vector
# helpers and the K1 thread that acquires its own HVX unit. A new driver
# cannot silently bypass the audit just because its name is unfamiliar.
workers = re.compile(
    r"execute|vae_shift_worker|vae_norm_worker|vae_pack_worker|vae_stats_worker|vae_readout_worker|roof_worker|native_dequant_worker|oxn_q4k_worker|"
    r"gemm_(deq_worker|swiglu_worker)|(?:gemm|moe)_deq_(lut4|q[456]k)_loop|"
    r"oxn_hvx_w8a8_.*|w8a8_(prep|combine|rms)_worker|dense_unpack_worker|"
    r"moe_(repack|swiglu_rect|deq)_work(?:er)?|moe_swiglu_tile_hvx|"
    r"moe_w4a8_.*(?:_work|_worker|_hvx|_quad|_ub)|"
    r"hc_(silu|w8_deq|pregated_step)_worker|oxn_hc_pre_gated_tile|"
    r"attn_(?:.*_worker|sm_.*|merge_body|epilogue_.*)|"
    r"dsa_(?:.*_worker|sm_.*|topk_.*|pack_.*|merge_body)|"
    r"vdraft_(?:.*_worker|hvx_.*)|vd2_(?:worker|mv|norm|attention)|"
    r"nemo_(?:mxfp4_.*_worker|hvx_.*|relu2_pair_sf|gdp_.*)"
)
required = {"op_fitq2", "op_cap_info", "op_profile", "op_ring_drain", "oxn_bf16_run", "oxn_moe_fitq_run", "oxn_fitq_run", "oxn_native_batch", "op_stream", "oxn_skel_handle_invoke", "oxn_gemm_hmx3", "oxn_gemm_w8a8_hmx",
            "oxn_attn_run", "oxn_dsa_run", "oxn_hc_chain_run", "oxn_moe_ffn_run", "oxn_rms_quant",
            "oxn_vdraft_load", "oxn_vdraft_step", "oxn_vdraft_reset_kv", "oxn_vdraft_rewind_kv", "oxn_vdraft_crc",
            "oxn_nemo_mxfp4_run", "oxn_nemo_gdp_run"}
vector = re.compile(r"\b(?:v\d+|q[0-3]|vmem\w*|vgather|vscatter)\b")
# llvm-objdump cannot name all HMX forms yet. Validate parse bits and opcode
# independently of the lowering pass, ignoring only Rs and Rt.
packets = {0xa6e0e004: "hf", 0x920040e0: "activation", 0x9200e0e0: "weight", 0xa6e0c006: "ub",
           0xa6e0c00e: "retain", 0xa6e0e00b: "uh", 0xa6e0c011: "clear"}
# Explicit direct worker calls in lock-owning or serial fallback paths.
# Do not stop at arbitrary worker-looking callees, including clones.
worker_calls = {
    "hc_run_w8_pregated_stage3": {'hc_pregated_step_worker'},
    "hc_run_w8_proj": {'hc_w8_deq_worker'},
    "moe_run_proj": {'moe_deq_worker'},
    "moe_w4a8_run_proj": {'moe_w4a8_pipe_work'},
    "oxn_attn_run": {'attn_epilogue_worker', 'attn_merge_worker', 'attn_pack_kv_worker', 'attn_prep_q_worker', 'attn_softmax_worker'},
    "oxn_dsa_run": {'dsa_epilogue_worker', 'dsa_merge_worker', 'dsa_pack_kv_worker', 'dsa_softmax_worker'},
    "oxn_dsa_run_stream": {'dsa_epilogue_worker', 'dsa_merge_worker', 'dsa_pack_idxk_worker', 'dsa_pack_kv_batch_worker', 'dsa_prep_q_worker', 'dsa_softmax_worker', 'dsa_topk_stream_mask_worker', 'dsa_topk_stream_worker'},
    "oxn_gemm_hmx3": {'gemm_deq_worker', 'gemm_swiglu_worker'},
    "oxn_gemm_w8a8_hmx": {'dense_unpack_worker', 'oxn_hvx_w8a8_build_bias_worker', 'w8a8_combine_worker', 'w8a8_prep_worker'},
    "oxn_hc_chain_run": {'hc_silu_worker'},
    "oxn_hmx_w8a8_dot_block_fp16": {'oxn_hvx_w8a8_hf_aux_worker'},
    "oxn_moe_ffn_run": {'moe_repack_work', 'moe_swiglu_rect_work', 'moe_w4a8_quant_work', 'moe_w4a8_up_quant_work'},
    "oxn_native_batch": {'native_dequant_worker'},
    "w4a8_run_prequant_pass": {'moe_w4a8_prequant_work'},
}

header = re.compile(r"\s*([\da-f]+) <([^>]+)>:\s*$")
instruction = re.compile(r"\s*([\da-f]+):\s+(?:[\da-f]{2}\s+){4}([\da-f]{8})\s+(.*)")
branch = re.compile(r"\b(?:call|jump)(?::[nt])?\s+0x([\da-f]+)\b")


def audit(lines, complete=True):
    # Address identity keeps local symbols and optimized clones distinct.
    names, owners, edges, hazards, symbols = {}, {}, {}, {}, {}
    counts = Counter()
    pending = symbol = None
    for line in lines:
        label = header.fullmatch(line)
        if label:
            symbol = int(label[1], 16)
            symbols[symbol] = label[2]
            names[symbol] = label[2].split(".")[0]
            edges[symbol] = set()
            continue
        if symbol is None:
            continue
        name = names[symbol]
        insn = instruction.match(line)
        if not insn:
            if re.match(r"\s*[0-9a-f]+:", line):
                sys.exit(f"unparsed instruction in {name}: {line}")
            continue
        addr, raw, asm = insn.groups()
        address = int(addr, 16)
        owners[address] = symbol
        # Semicolon separates duplex instructions. '#' denotes immediates.
        asm = re.split(r"//|/\*", asm)[0]
        code = re.sub(r"<[^>]*>", "", asm)
        edges[symbol].update(int(dst, 16) for dst in branch.findall(code))
        if name == "w8a8_prep_worker" and "<memcpy@plt>" in asm:
            sys.exit("out-of-line bit copy in W8A8 preparation: " + line)
        word = int(raw, 16)
        op = packets.get(word & 0xffe0e0ff)
        if op == "clear" and word != 0xa6e0c011:
            sys.exit("invalid clear encoding: " + line)
        if pending is not None and (op != "weight" or pending != address):
            sys.exit("unterminated HMX packet: " + line)
        if op == "weight" and pending is None:
            sys.exit("orphan HMX weight: " + line)
        pending = address + 4 if op == "activation" else None
        if op:
            counts[op] += 1
        if vector.search(code) or ("<unknown>" in asm and word and not op):
            hvx = bool(vector.search(code))
            if hvx or symbol not in hazards:
                hazards[symbol] = (line, hvx)

    todo = [addr for addr, name in names.items() if drivers.fullmatch(name)]
    reached = set()
    while todo:
        addr = todo.pop()
        if addr in reached:
            continue
        reached.add(addr)
        if addr in hazards:
            sys.exit(f"unsafe T0 instruction in {names[addr]}: {hazards[addr][0]}")
        for t in edges[addr]:
            if t not in owners:
                continue
            target = owners[t]
            if t == target and symbols[target] in worker_calls.get(symbols[addr], ()):
                continue
            todo.append(target)
    for addr, (line, hvx) in hazards.items():
        if hvx and not workers.fullmatch(names[addr]):
            sys.exit(f"unclassified HVX in {names[addr]}: {line}")
    seen = {names[a] for a in reached if a in owners}
    if pending or (complete and (required - seen or set(packets.values()) - counts.keys())):
        sys.exit(f"incomplete disassembly: missing {required - seen}, HMX {counts}")
    return f"Checked {len(reached)} T0 symbols, zero HVX. HMX words: {dict(counts)}"


if __name__ == "__main__":
    print(audit(sys.stdin))
