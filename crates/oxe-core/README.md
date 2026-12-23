# oxe-core

Phase 0 provides standalone planning and replay primitives. Engine adapters follow separately.

* Keep one state owner per sequence. Bind the prefill identity to the actual backend, layout and prompt schedule. Pass the token common prefix and all external reuse boundaries to `rewind` on every mode switch. Persist immutable root objects before publishing the checksummed record. Validate their contents when loading. A missing compatible checkpoint requires fresh prefill.
* Use one broker per service. Assign stable backing IDs across views and unique IDs for copies. Submit the whole peak together. Serialize eviction planning and scheduling, drain selected views, and retire each fence only after hardware completion. Recheck the live service ceiling at startup.
* Construct the coverage domain independently from the qualified registry. Record observed stages and kernel IDs. Call `assert_zero_fallbacks` during qualification and propagate `check` errors in production.
* Tape callbacks execute synchronously. Each step names a bounds region in one arena. Scratch is local to that callback. Set explicit dependencies for shared data. Callback code must honor bounds and keep replay free of allocation, locking and environment reads.

Run the Linux cgroup v2 probe from the workspace root. The report goes to stderr. The config uses the fastest observed team and 75% of the smaller available host or cgroup headroom.

```sh
cargo run --locked --release -p oxe-core --example calibrate > oxe.toml
cargo test --locked --release -p oxe-core --test overhead -- --nocapture
```

The replay test compares 32 prebound calls against direct calls to the same function, alternating timing order. One byte highlights dispatch cost. The 16 KiB workload measures the same dispatch with a vectorizable loop. The allocator counter covers only the replay thread.
