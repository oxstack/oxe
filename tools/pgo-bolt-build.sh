#!/usr/bin/env bash
# Usage: tools/pgo-bolt-build.sh WORKLOAD [ARGS...]
# WORKLOAD receives the server executable first. Run a representative workload
# synchronously and shut the server down gracefully so profile buffers flush.
set -euo pipefail
if (( $# == 0 )); then
    echo "usage: $0 WORKLOAD [ARGS...]" >&2
    exit 2
fi
[[ $(uname -sm) == "Linux aarch64" ]] || { echo "requires Linux AArch64" >&2; exit 1; }
for tool in cargo rustc llvm-profdata perf perf2bolt llvm-bolt; do
    command -v "$tool" >/dev/null || { echo "missing $tool" >&2; exit 1; }
done
major=$(rustc -vV | awk -F'[ .]' '/^LLVM version:/ {print $3}')
check_version() {
    local version
    version=$("$1" --version)
    [[ $major =~ ^[0-9]+$ && ( $version == *"version $major."* || $version == *"LLD $major."* ) ]] || {
        echo "$1 must match rustc LLVM $major" >&2
        exit 1
    }
}
check_version llvm-profdata
target=aarch64-unknown-linux-gnu
root=${CARGO_TARGET_DIR:-target}
mkdir -p "$root"
work=$(mktemp -d "$(realpath "$root")/pgo.XXXXXXXX")
echo "profile directory $work"
mkdir "$work/raw"
bin="$root/$target/release/oxe-server"
flags=(-C target-cpu=oryon-1 -C "link-arg=-Wl,--emit-relocs")
if [[ ${OXE_CLANG_THINLTO:-0} == 1 ]]; then
    for tool in clang clang++ llvm-ar ld.lld; do check_version "$tool"; done
    export CC=clang CXX=clang++ AR=llvm-ar CARGO_PROFILE_RELEASE_LTO=off
    flags+=(-C linker=clang -C linker-plugin-lto -C link-arg=-fuse-ld=lld)
fi
build_server() {
    local IFS=$'\x1f'
    CARGO_ENCODED_RUSTFLAGS="$*"$'\x1f'"${flags[*]}" cargo build --locked --release --target "$target" -p server --bin oxe-server
}
workload=$1
shift
build_server -C "profile-generate=$work/raw"
"$workload" "$bin" "$@"
llvm-profdata merge -o "$work/train.profdata" "$work"/raw/*.profraw
build_server -C "profile-use=$work/train.profdata"
cp "$bin" "$work/oxe-server.pgo"
perf record -e cycles:u -o "$work/perf.data" -- "$workload" "$work/oxe-server.pgo" "$@"
perf2bolt "$work/oxe-server.pgo" -nl -p "$work/perf.data" -o "$work/profile.fdata"
llvm-bolt "$work/oxe-server.pgo" -data="$work/profile.fdata" -reorder-blocks=ext-tsp \
    -reorder-functions=hfsort+ -o "$work/oxe-server.bolt"
echo "validate strict parity and throughput before deploying $work/oxe-server.bolt"
