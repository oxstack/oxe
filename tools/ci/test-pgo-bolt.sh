#!/usr/bin/env bash
# Simulate both builds and check argument boundaries without hardware counters.
set -euo pipefail
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
export PATH="$root:$PATH" CARGO_TARGET_DIR="$root/build dir"
cat >"$root/mock" <<'MOCK'
#!/usr/bin/env bash
set -eu
if [[ ${1:-} == --version ]]; then
    case ${0##*/} in
        clang) echo "clang version ${MOCK_MAJOR:-23}.1";;
        ld.lld) echo "LLD 23.1";;
        *) echo "LLVM version 23.1";;
    esac
    exit
fi
case ${0##*/} in
uname) echo "Linux aarch64";;
rustc) echo "LLVM version: 23.1";;
cargo)
    flags=${CARGO_ENCODED_RUSTFLAGS//$'\x1f'/ }
    [[ $flags == *--emit-relocs* ]]
    if [[ $OXE_CLANG_THINLTO == 1 ]]; then
        [[ $flags == *linker-plugin-lto* && $flags == *-fuse-ld=lld* ]]
    else
        [[ $flags != *linker-plugin-lto* ]]
    fi
    bin="$CARGO_TARGET_DIR/aarch64-unknown-linux-gnu/release/oxe-server"
    mkdir -p "$(dirname "$bin")"
    echo "$flags" > "$bin";;
workload)
    [[ "$2" == 'two words' ]]
    if [[ $1 == *.pgo ]]; then grep -q profile-use "$1"; else grep -q profile-generate "$1"; fi;;
perf) shift 6; "$@";;
llvm-bolt) touch "${!#}";;
esac
MOCK
chmod +x "$root/mock"
for name in uname rustc cargo clang clang++ ld.lld llvm-ar llvm-profdata perf perf2bolt llvm-bolt workload; do
    ln -s mock "$root/$name"
done
for mode in 0 1; do
    CARGO_TARGET_DIR="$root/build dir/$mode" OXE_CLANG_THINLTO=$mode tools/pgo-bolt-build.sh workload 'two words'
    test -f "$CARGO_TARGET_DIR/$mode"/pgo.*/oxe-server.bolt
done
if MOCK_MAJOR=22 OXE_CLANG_THINLTO=1 tools/pgo-bolt-build.sh workload 'two words' 2>"$root/error"; then
    exit 1
fi
grep -q 'clang must match' "$root/error"
