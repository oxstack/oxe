#!/usr/bin/env bash
# Single-thread A/B only. Keep the old per-head scales separate from the
# transposed scales while reusing the Wave 8 fixtures and comparator.
set -euo pipefail
tmp=$(mktemp -d target/graph.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
src=crates/qwen4exp/csrc
prod=${OXF_GGML_PROD:-$HOME/.cache/local-ai/snapdragon-engine/ggml-prod}
git show bbdb118e738453710ca265f187de19c00cb30c8d:$src/flash_graph.cpp |
    sed -n -e '/^static void qwen4_attention_verify_union(/,/^}/p' -e '/^static void fg_gdn_chunked_head_128(/,/^}/p' |
    sed -e 's/qwen4_attention_verify_union/baseline_union/g' \
        -e 's/fg_gdn_chunked_head_128/baseline_chunk/g' \
        -e 's/sh->u_qd/old_qd/g' \
        -e '/const int64_t n_kv  = k->ne/a\    alignas(64) static thread_local float old_qd[FG_GRAPH_SLOTS][16][HEAD_D / 32];' >"$tmp/baseline.inc"
sed '/^static void gdn8/,$d;s/baseline_block/qwen4_attn_block_gqa/g' tools/wave8/check.cpp >"$tmp/graph.cpp"
cat >>"$tmp/graph.cpp" <<'CPP'
static void wy(int m) {
    ggml_tensor q{}, k{}, v{}, g{}, b{};
    std::vector<float> x(128 * m * 3), st(128 * 128), decay(m, -.03f), beta(m, .4f), out[2];
    for (auto &a : x)
        a = sample8();
    for (auto &a : st)
        a = sample8();
    for (auto &a : out)
        a.resize(m * 128 + 128 * 128);
    q.data = x.data();
    k.data = x.data() + 128 * m;
    v.data = x.data() + 256 * m;
    q.nb[2] = k.nb[2] = v.nb[2] = 128 * 4;
    g.nb[2] = b.nb[2] = 4;
    g.data = decay.data();
    b.data = beta.data();
    auto run = [&](int i) {
        (i ? fg_gdn_chunked_head_128 : baseline_chunk)(&q, &k, &v, &g, &b, st.data(), out[i].data() + m * 128,
                                                       out[i].data(), 0, 0, 0, 1, m, false);
    };
    run(0);
    run(1);
    same8(out, "wy", m);
    bench8("WY", 128, m, run);
}
int main() {
    timing = true;
    for (int m : {16, 65, 66, 67, 128})
        wy(m);
    for (int m : {4, 8, 16}) {
        for (int n : {512, 2048}) {
            attention8(n, m, false);
            attention8(n, m, true);
            attention8(n, m, true, true, 1, true);
        }
    }
}
CPP
out=$(dirname "$(find target/release/build -name liboxe_ggml_cpp.a -print -quit)")
g++ -O3 -DNDEBUG -std=c++17 -mcpu=oryon-1+rng+crc+nopauth+dotprod+i8mm+nosve+nosme -fopenmp \
    -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$prod/include" -I"$src" \
    -DFG_WAVE3 -DFG_WAVE4 -DFG_WAVE6 -DFG_WAVE8 "$tmp/graph.cpp" "$src"/{wave8,wave9,wave11_prefill,oxe_gdn_qsa_asm}.S \
    crates/kernels-sys/csrc/oxe_wave6_qwen.S -Wl,--start-group "$out"/*.a "$prod"/lib/libggml-base.a \
    -Wl,--end-group -o "$tmp/graph"
taskset -c "${1:-7}" "$tmp/graph"
