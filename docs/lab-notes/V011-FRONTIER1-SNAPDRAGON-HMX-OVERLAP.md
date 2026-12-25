# Frontier 1 Snapdragon HMX verify overlap

Base `3216b535`. The device targets are Snapdragon X Elite and Snapdragon X Plus with 32 GiB of shared RAM and Hexagon v73. Host-side and emulated checks do not establish throughput, DMA coherency on silicon, or the resident slot count for either device.

## Dispatch and arithmetic

| Path | Admission and schedule |
| --- | --- |
| MiniCPM5 copy verification | Four rows through the configured verifier capacity, a request that enables NPU verify, `OXE_NPU_MOE_VERIFY=1`, and a fully resident W4A8 mirror. The verify team reuses or grows its bounded MoE scratch and clears only the work counters used by the preceding pass. After CPU routing, one fused HMX wave runs gate/up, SwiGLU and down for its routed share. Oryon runs the remaining routed experts and shared expert before joining and adding the residual. |
| Qwen4 speculative verification | Four active rows to the existing graph width limit, a relaxed request that enables NPU verify, and the async expert callback. The routed HMX path uses the W4A8 mirror, with bounded first-touch packing from resident CPU weights. The shared expert runs on Oryon between launch and wait. The wait overlaps the remaining CPU expert work before consuming HMX outputs. |
| Dense model verification | The existing six-row floor still governs pure-dense verification. The independent multi-sequence batching path still uses a full 32-row hardware tile. |
| FastRPC | The existing stream ring spans eligible commands during a verify lease. Clean the producer payload to the point of coherency before publishing its sequence. Clean and invalidate reply data after acknowledgement. Both operations use `CTR_EL0.DminLine`. Each fused expert wave crosses the device boundary as one operation. Existing resident batch submission can combine staged descriptor tables. The next layer still depends on CPU residual, attention and routing. |
| MiniCPM5 residency | Probe against estimated packed bytes and staging. During mapping, charge actual allocations against the DMA budget, cgroup limits, CPU weight backing and KV headroom. The W4A8 loader can attempt four PDs. The calibrated X Plus layout defaults to three. A failed setup closes its sessions before retrying. Hot slabs leave one slot for commands. |
| Oryon decode | Linux production Wave 9, 13 and 14 leaves, MiniCPM5 fixed down, narrow Q4 and variable-lane weight prefetch use temporal cache policy. The instruction changes preserve the loads, addresses and reduction order. Existing assembly trial selectors still provide the streaming comparison. |

The strict verifier and prompt mode stay on their existing schedules. Verify dispatch uses the existing mode and KV taint boundaries. Planned CPU expert work is part of the split. A failed device wave reaches the existing `OXE_FORBID_FALLBACK` check before CPU recovery. The packed W4A8 targets can change relaxed logits and acceptance. The planners still have per-layer allocations. Single-token HMX decode, a device-side chain crossing CPU layer dependencies, activation-panel repacking and multi-row kernel traversal are outside this change.

## Physical A/B

Use an attended Linux arm64 host with the same v73 image and runner configuration for both binaries. Run each device separately. Set `MINI`, `DSPARK`, `QWEN4` and `DFLASH2` to your existing local model files. `QWEN4` is the first target shard. Set `DSP_LIBRARY_PATH` to your existing DSP image and system DSP search directories.

```bash
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export OXN_ATTENDED=1 OXE_FORBID_FALLBACK=1 OXE_NPU_STRICT=1
export OXE_BATCH_MAX_SEQS=1 OXN_DOORBELL=auto OXE_TRIPLE_AUDIT=1
export OXE_DSPARK_LOG=1 OXE_PREWARM=1
export LAB=$(mktemp -d)
# Reuse the same existing production ggml cache or build it once here.
if [[ -z ${OXF_GGML_PROD:-} ]]; then
    export OXF_GGML_PROD="$LAB/ggml-prod"
    tools/ci/build_ggml_prod.sh "$LAB/ggml-source"
fi
git worktree add --detach "$LAB/base" 3216b535
for arm in base candidate; do
    src="$PWD"
    [[ $arm != base ]] || src="$LAB/base"
    cargo +1.100.1 build --manifest-path "$src/Cargo.toml" --target-dir "$LAB/$arm-build" \
        --release --locked -p server --features flash-npu-device --bin oxe-server
done
```

Save the following runner as `$LAB/run.sh`. Start it in a user scope with `MemorySwapMax=0`. Use `prose.txt` for a fixed long prompt and `copy.txt` and `edit.txt` for two revisions with a shared prefix. Keep the model files, seed, prompts and DSP image fixed. The copy/edit workload exercises warm prefix reuse. Read the proposal counters to identify observed verifier widths.

```bash
#!/usr/bin/env bash
set -euo pipefail
arm=$1 model=$2 depth=$3 mode=$4 backend=$5 trial=$6
out="$LAB/$trial"
mkdir -p "$out"
args=()
case $model in
    mini) target=$MINI; draft=$DSPARK; spec=draft-dspark ;;
    qwen) target=$QWEN4; draft=$DFLASH2; spec=draft-dflash2
          args+=(--engine qwen4) ;;
    mtp)  target=$QWEN4; spec=mtp
          args+=(--engine qwen4) ;;
esac
if (( depth == 0 )); then
    spec=none
else
    args+=(--spec-draft-n-max "$depth")
    [[ $spec == mtp ]] || args+=(--draft-model "$draft")
fi

alias=lab
exact=true
if [[ $mode != strict ]]; then
    alias="lab:$mode"
    exact=false
fi
"$LAB/$arm-build/release/oxe-server" --host 127.0.0.1 --port 19871 \
    --model "$target" --alias lab --fast-alias lab:fast --turbo-alias lab:turbo \
    --ctx-size 8192 --ubatch-size 2048 --no-idle-reprefill --echo off \
    --spec-type "$spec" --oxe-npu-prefill "$backend" "${args[@]}" >"$out/server.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
for ((i=0; i<1200; i++)); do
    kill -0 "$server"
    if curl -fsS --noproxy '*' http://127.0.0.1:19871/props >"$out/before.json" 2>/dev/null; then
        break
    fi
    sleep 0.5
done
test -s "$out/before.json"

for case in strict_before prose copy edit strict_after; do
    request_alias=$alias
    receipt=$exact
    prompt="$LAB/$case.txt"
    if [[ $case == strict_* ]]; then
        request_alias=lab
        receipt=true
        prompt="$LAB/prose.txt"
    fi
    jq -nc --rawfile prompt "$prompt" --arg model "$request_alias" --argjson exactness "$receipt" \
        '{model:$model, temperature:0, seed:42, max_tokens:64, exactness:$exactness,
          messages:[{role:"user",content:$prompt}]}' |
        curl -fsS --noproxy '*' --max-time 600 -H 'Content-Type: application/json' -d @- \
            http://127.0.0.1:19871/v1/chat/completions >"$out/$case.json"
    jq -e '.choices[0].finish_reason and .usage and .timings' "$out/$case.json" >/dev/null
done
curl -fsS --noproxy '*' http://127.0.0.1:19871/props >"$out/after.json"
jq -e -s '.[0].timings.exactness_sha256 != null and
    .[0].timings.exactness_sha256 == .[1].timings.exactness_sha256 and
    .[0].choices[0].message == .[1].choices[0].message' \
    "$out/strict_before.json" "$out/strict_after.json" >/dev/null
```

```bash
trial() { systemd-run --user --scope -p MemorySwapMax=0 bash "$LAB/run.sh" "$@"; }

# Compare strict plain with strict speculation on the same build and backend.
export OXN_W4A8_MOE=off OXE_NPU_MOE_VERIFY=0 OXE_QWEN4_VERIFY_HMX=off
for arm in base candidate; do
    for model in mini qwen; do
        trial "$arm" "$model" 0 strict none "$arm-$model-plain"
        trial "$arm" "$model" 7 strict none "$arm-$model-spec"
        jq -e -s '.[0].timings.exactness_sha256 != null and
            .[0].timings.exactness_sha256 == .[1].timings.exactness_sha256 and
            .[0].choices[0].message == .[1].choices[0].message' \
            "$LAB/$arm-$model-plain/prose.json" "$LAB/$arm-$model-spec/prose.json"
    done
done

# Isolate each relaxed HMX path on the candidate. The four runs per depth are ABBA.
export OXN_W4A8_MOE=auto
unset OXE_NPU_FULL_HOT
for entry in mini/3 mini/7 qwen/3 qwen/7 qwen/15 mtp/3 mtp/5; do
    model=${entry%/*}
    depth=${entry#*/}
    seq=0
    for enabled in 0 1 1 0; do
        export OXE_NPU_MOE_VERIFY=$enabled
        export OXE_QWEN4_VERIFY_HMX=off
        if (( enabled )); then export OXE_QWEN4_VERIFY_HMX=on; fi
        trial candidate "$model" "$depth" fast device "$model-$depth-$((++seq))"
    done
done

# Isolate temporal loads on single-stream CPU MiniCPM5.
export OXN_W4A8_MOE=off OXE_NPU_MOE_VERIFY=0 OXE_QWEN4_VERIFY_HMX=off
seq=0
for arm in base candidate candidate base; do
    trial "$arm" mini 0 strict none "temporal-$((++seq))"
done
```

Record full-prompt prefill rate and sustained decode rate from `.timings` for each run. Check the MiniCPM5 startup log for `W4A8 hot tier 4347/4347` and the number of MoE sessions. Track the delta of HMX calls and zero-copy experts around the verification workload, plus CPU retries and device faults. Compare cold and warm edit results separately. Exactness receipts check generated IDs and state replay. For full-vocabulary review, capture each verified row from `Engine::logits_lane` or Qwen4's full-output verify API with matched input IDs, positions, and parent rows. Report non-finite values, KL, maximum absolute error, top-1 changes, and acceptance for the relaxed A/B. The HTTP runner does not expose the full vocabulary rows.

For strict full-vocabulary rows on physical hardware, run the existing engine witnesses. Use the same weight files for each arm.

```bash
export MINICPM5_GGUF="$MINI" OXE_MODEL_QWEN4="$QWEN4" OXE_DFLASH2_MODEL="$DFLASH2"
export OXN_W4A8_MOE=off OXE_NPU_MOE_VERIFY=0 OXE_QWEN4_VERIFY_HMX=off
systemd-run --user --scope -p MemorySwapMax=0 cargo +1.100.1 test --locked \
    --release -p model --lib minicpm5_live_copy_windows -- --ignored --nocapture
systemd-run --user --scope -p MemorySwapMax=0 cargo +1.100.1 test --locked \
    --release -p server --features flash-npu-device --lib native_mtp_full_row_replay \
    -- --ignored --nocapture
```

Additional model-free checks on Linux arm64:

```bash
cargo +1.100.1 test --locked -p model --features npu-prefill --lib \
    resident_w4a8_copy_verify_respects_width_and_strict_mode
cargo +1.100.1 test --locked -p model --features npu-prefill --lib npu_prefill::multipd
cargo +1.100.1 test --locked -p qwen4exp --features npu-prefill --lib \
    selftest_verify_hmx_eligibility_vmode1
cc -O2 -I"$FASTRPC_INC" -Inpu/oxn/common npu/oxn/host/test_mapping.c \
    -ldl -pthread -o "$LAB/test-mapping"
"$LAB/test-mapping"
```
