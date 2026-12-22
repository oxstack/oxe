# SPDX-License-Identifier: MIT
"""Check the linked image. Worker functions and lock-owning kernels may use HVX."""
from collections import Counter
import re
import sys

drivers = re.compile(
    r"oxn_hmx_fitq_dot|oxn_bf16_run|oxn_moe_fitq_run|oxn_fitq_run|oxn_native_batch|oxn_skel_handle_invoke|op_.*|probe_copy|exec_.*_locked|session_stop|power_(vote|release)|"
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
    r"execute|roof_worker|native_dequant_worker|oxn_q4k_worker|"
    r"gemm_(deq_worker|swiglu_worker)|(?:gemm|moe)_deq_(lut4|q[456]k)_loop|"
    r"oxn_hvx_w8a8_.*|w8a8_(prep|combine)_worker|dense_unpack_worker|"
    r"moe_(repack|swiglu_rect|deq)_work(?:er)?|moe_swiglu_tile_hvx|"
    r"moe_w4a8_.*(?:_work|_worker|_hvx|_quad|_ub)|"
    r"hc_(silu|w8_deq|pregated_step)_worker|oxn_hc_pre_gated_tile|"
    r"attn_(?:.*_worker|sm_.*|merge_body|epilogue_.*)|"
    r"dsa_(?:.*_worker|sm_.*|topk_.*|pack_.*|merge_body)|"
    r"vdraft_(?:.*_worker|hvx_.*)|vd2_(?:worker|mv|norm|attention)|"
    r"nemo_(?:mxfp4_.*_worker|hvx_.*|relu2_pair_sf|gdp_.*)"
)
required = {"oxn_native_batch", "op_stream", "oxn_skel_handle_invoke", "oxn_gemm_hmx3", "oxn_gemm_w8a8_hmx",
            "oxn_attn_run", "oxn_dsa_run", "oxn_hc_chain_run", "oxn_moe_ffn_run",
            "oxn_vdraft_load", "oxn_vdraft_step", "oxn_vdraft_reset_kv", "oxn_vdraft_rewind_kv", "oxn_vdraft_crc",
            "oxn_nemo_mxfp4_run", "oxn_nemo_gdp_run"}
vector = re.compile(r"\b(?:v\d+|q[0-3]|vmem\w*|vgather|vscatter)\b")
# llvm-objdump cannot name all HMX forms yet. Validate parse bits and opcode
# independently of the lowering pass, ignoring only Rs and Rt.
packets = {0xa6e0e004: "hf", 0x920040e0: "activation", 0x9200e0e0: "weight", 0xa6e0c006: "ub",
           0xa6e0c00e: "retain", 0xa6e0e00b: "uh", 0xa6e0c011: "clear"}
seen = set()
counts = Counter()
pending = None
driver = name = None
for line in sys.stdin:
    label = re.match(r"[\da-f]+ <([^>]+)>:", line)
    if label:
        name = label[1].split(".")[0]
        driver = name if drivers.fullmatch(name) else None
        if driver:
            seen.add(driver)
        continue
    insn = re.match(r"\s*([\da-f]+):\s+(?:[\da-f]{2}\s+){4}([\da-f]{8})\s+(.*)", line)
    if not insn:
        if driver and re.match(r"\s*[0-9a-f]+:", line):
            sys.exit(f"unparsed T0 instruction in {driver}: {line}")
        continue
    address, raw, text = insn.groups()
    if name == "w8a8_prep_worker" and "<memcpy@plt>" in text:
        sys.exit("out-of-line bit copy in W8A8 preparation: " + line)
    word = int(raw, 16)
    op = packets.get(word & 0xffe0e0ff)
    if op == "clear" and word != 0xa6e0c011:
        sys.exit("invalid clear encoding: " + line)
    if pending is not None and (op != "weight" or pending != int(address, 16)):
        sys.exit("unterminated HMX packet: " + line)
    if op == "weight" and pending is None:
        sys.exit("orphan HMX weight: " + line)
    pending = int(address, 16) + 4 if op == "activation" else None
    if op:
        counts[op] += 1
    if not driver and vector.search(text) and not workers.fullmatch(name or ""):
        sys.exit(f"unclassified HVX in {name}: {line}")
    if driver and (vector.search(text) or ("<unknown>" in text and word and not op)):
        sys.exit(f"unsafe T0 instruction in {driver}: {line}")
if pending or required - seen or set(packets.values()) - counts.keys():
    sys.exit(f"incomplete disassembly: missing {required - seen}, HMX {counts}")
print(f"Checked {len(seen)} T0 symbols, zero HVX. HMX words: {dict(counts)}")
