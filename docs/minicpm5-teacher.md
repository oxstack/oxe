# MiniCPM5 teacher capture

On Linux AArch64, use one contiguous teacher-forced sequence of 2 to 32,768 raw little-endian u32 target token IDs. Include any special tokens the prompt requires. The final ID supplies the last hard label. Each preceding ID produces one strict L25 residual and the corresponding full-vocabulary top K. Choose K from 1 to 12,800.

```sh
cargo run --release -p model --bin cpm5-dump-l25 -- model.gguf tokens.u32 teacher.bin vocab.u32 64
python3 tools/vtcm_drafter_distill_v2.py --binary --vocab-map vocab.u32 --unroll 3 --steps 1000 -o draft.oxvd < teacher.bin
```

Use new output filenames. Discard partial files after any error. The map contains all distinct input IDs and fills unused entries with the lowest remaining IDs. Capture at most 12,800 distinct IDs. Increase K if an entire top K misses the shortlist. Keep the map paired with its stream. For unroll 3, choose an input length of 3n + 1. Training stops when input runs out.

Run the synthetic compatibility test with NumPy installed.

```sh
cargo test -p model --bin cpm5-dump-l25 python_roundtrip -- --ignored
```

## Release profiling

Run `tools/pgo-bolt-build.sh ./workload` on Linux AArch64 with matching Rust and LLVM profiling tools, perf permissions and BOLT installed. The executable workload receives the server path followed by any extra arguments. Launch that binary, exercise representative prompts and decode, then stop it gracefully and wait for exit. The helper profiles Rust code, rebuilds with profile feedback and collects cycle samples without branch stacks. It keeps both release candidates in a fresh target subdirectory.

For cross-language optimization set `OXE_CLANG_THINLTO=1` with matching Clang, llvm-ar and lld installed. The helper switches Rust release LTO to linker plugin mode. Compare strict outputs and sustained throughput against the standard build before deployment. Device prefill plus OXVD02 also needs a second prompt measurement to include session reopen and repacking costs.
