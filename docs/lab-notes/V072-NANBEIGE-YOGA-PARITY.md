# Nanbeige strict parity on Snapdragon X Elite

Yoga ran the original server from `8f3a8b62027a07cf38b3f7e1625b935b73117cbd` with a rebuilt v73 skeleton. The only production change is in the DSP. The installed v0.7.1 skeleton does not contain it. The [receipts](V072-NANBEIGE-YOGA-PARITY.json) include binary and weight digests, request and output hashes, timings, cache counts, high-water RSS and swap. This is a correctness investigation on one machine.

## How the failure was isolated

The initial two-prompt test passed five fresh speculative runs on the original binary. Replaying the full six-prompt sequence exposed intermittent nonfinite NPU output and subsequent CPU fallback in two of three runs. The [original benchmark](https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md) had no recorded NPU errors in its three speculative runs. Finite errors can pass the NPU output check.

* Re-tokenizing the 64-token summary with the model tokenizer put the first difference at token 52 (one-based). The reference `f9231079cc` chose ` embedded` (13470) after “comments/goals”. The reproduced `a9c952c34d` chose ` stated` (8491). With CPU fallback and Vulkan enabled, both edits returned `41f3303cc8`. At token 63, “continuation boundary” (6935) became “continuation so” (625). The old receipts only saved hashes. We did not recover the text for `864152f6de` or `4e107089f5`.
* With identical settings within each pair, plain and speculative decoding agreed once on each of the installed DSP, Vulkan off, NPU attention off, and CPU-only controls. Vulkan off changed the edit hash to `e49c6aa185` in both modes. NPU attention off gave `a9c952c34d` in both modes. The hash alone cannot identify the failing operator.
* A separate instrumented server recorded successful Vulkan waits. After the 21-token anchor, the 6,319-token prompt used three 2,048-row chunks starting at 21, 2,069 and 4,117, followed by 145 and 9 rows. The first large chunk used Vulkan and CPU attention. The other two used hybrid Vulkan, CPU and HMX attention. The edit used a 1,036-row chunk split into 512 and 524 rows with Vulkan and CPU attention, then 9 rows.
* In 32 uncached one-token edit requests with the original DSP, one diverged at zero-based layer 30. The packed input CRC32C of the 524-row feed-forward operation was `b39bcc05` in both executions. Its output changed from `b31c068d` to `1b98cf5f`. The first greedy token changed from 11070 (logit 39.997322) to 58900 (19.911148). The divergence was already present before speculative verification.
* Repeating an identical six-command Q6_K feed-forward batch in place produced a byte-identical SwiGLU intermediate and 4,192 changed down-projection FP16 values across 17 consecutive tiles. A separate replay on the installed v0.7.1 DSP changed 4,140 intermediate values. These are large, structured errors. A shared cold/warm output alone cannot localize them.
* The standalone test reproduced finite corruption without a model, GPU, tokenizer or draft. The original DSP changed word 835616 on replay 1,396. Waiting for DMA, statically assigning work to HVX workers, and reacquiring HVX per projection each failed further testing.

## Change and checks

The Q6_K pipeline submitted the next packed weight block for HVX expansion while HMX multiplied the current block. Both row-major and column-major loop orders now join the expansion workers before starting the HMX dot loop. DMA prefetch remains active. This isolates the failure to the concurrent native Q6_K pipeline at the level tested. The experiment cannot establish which hardware or firmware event caused a particular corrupt value.

The candidate passed five fresh runs of 2,048 identical batches each. The original took about 33 seconds per successful run and the candidate took about 41 seconds. The added synchronization costs prefill throughput. Other formats retain their original schedule.

Build the candidate with `npu/oxn/dsp/build-open-llvm.sh --out /tmp/oxe-candidate`. On an attended Yoga with the service stopped gracefully and the open FastRPC headers installed, use the following command in a scope with swap disabled.

```sh
FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so OXN_ATTENDED=1 \
DSP_LIBRARY_PATH='/tmp/oxe-candidate;/usr/share/qcom/hexagon/v73' \
cargo test --release --locked -p oxn --features device --lib nanbeige_q6k_replay_is_bit_exact -- --ignored
```

For end-to-end parity, use the six prompts and order from the linked benchmark, `tools/lab/macos/tiers.py` request bodies, and a fresh server per pass. The first five cases are uncached. Only the final edit uses the preceding edit session with caching enabled. Each extra pair runs just the 6,319-token summary and the uncached 1,066-token edit. Compare full text and message SHA-256, finish reason, token counts, and cache usage to the plain server. Reject any NPU error or nonzero swap.

## Clean receipts

The plain pass matched the six original hashes. Three fresh DFlash2 servers matched all 18 cases. Five additional fresh servers matched both prompts 5/5 each. All comparisons included the complete message hash. The six-case runs each completed 1,879 NPU calls and the extra pairs each completed 1,311. None reported NPU verification calls or a fallback. Peak speculative VmHWM was 7,821,252 KiB. Swap stayed at zero. The resident service returned HTTP 200 after restoration with both swap counters at zero.

| Case | Output SHA-256 prefix | Three full passes | Extra pairs |
| --- | --- | --- | --- |
| prefill2k | `64b897708b` | 3/3 | |
| prefill6k | `f9231079cc` | 3/3 | 5/5 |
| prose | `a29abb89fb` | 3/3 | |
| code | `58bf3ddad4` | 3/3 | |
| edit_cold | `35549a093d` | 3/3 | 5/5 |
| edit_warm | `35549a093d` | 3/3 | |

Median whole-prompt prefill across the three full speculative passes was 240.7 tok/s for prefill6k and 339.9 tok/s for edit_cold. The previous benchmark recorded 269.6 and 406.3 tok/s respectively. Those earlier runs included incorrect outputs. These separate sessions do not control for clocks or thermal conditions.
