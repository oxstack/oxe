#!/bin/sh
# Run from the checkout root on Linux after fetching private research assets.
set -eu
umask 077
root=$(cd "${1:?provide the private S2-Pro directory}" && pwd)
work=$(mktemp -d)
unit=oxe-fish-$$
case ${2:-q8} in
    q8) export OXE_FISH_Q4=0 ;;
    q4) export OXE_FISH_Q4=1 ;;
    *) echo "expected q8 or q4" >&2; exit 2 ;;
esac
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --release --locked -p oxe-cli
if [ "$OXE_FISH_Q4" = 0 ]; then
    cargo build --release --locked -p audio-realtime --example s2
    systemd-run --user --wait --pipe --collect -p MemorySwapMax=0 -p MemoryMax=8G \
        "$PWD/target/release/examples/s2" "$root" 24 151644 872 198 9707 1879 0 151645 198 151644 77091 198 151673 >"$work/codes.log"
    awk -F'[= ]' '/frame_ms/ {if(n[$1]++)s[$1]+=$3;else f[$1]=$3}
        END {for(i in s) {if(n[i]!=24)exit 1; print i, "first_ms", f[i], "mean_ms",s[i]/23,"rtf",s[i]/23*44.1/2048}}' "$work/codes.log"
fi
cat >"$work/voice.toml" <<CONFIG
version = 1
listen = "127.0.0.1:18090"
[models.fish]
kind = "realtime"
model = $(node -p 'JSON.stringify(process.argv[1])' "$root")
[models.voice-test]
kind = "realtime"
model = "dual-ar-fixture-v1"
CONFIG
systemd-run --user --collect --unit="$unit" -E OXE_FISH_Q4 -p MemorySwapMax=0 -p MemoryMax=12G -p SendSIGKILL=no \
    "$PWD/target/release/oxe" serve --config "$work/voice.toml"
trap 'systemctl --user stop "$unit"' EXIT
sleep 1
systemctl --user is-active --quiet "$unit"
node tools/audio/loopback.mjs 18090 short
if [ "$OXE_FISH_Q4" = 0 ]; then
    node tools/audio/speech.mjs 18090 "$work/speech.wav"
else
    node tools/audio/speech.mjs 18090 "$work/speech.wav" "Hello world!" 5
    node tools/audio/speech.mjs 18090 "$work/long.wav" "The sun is shining. Let's go for a walk." 5
fi
sleep 3
pid=$(systemctl --user show "$unit" -p MainPID --value)
grep -E 'VmHWM|VmRSS|VmSwap' "/proc/$pid/status"
ticks() { awk '{print $14+$15}' "/proc/$pid/stat"; }
before=$(ticks)
sleep 3
echo "Idle CPU ticks in 3 s: $(($(ticks) - before))"
systemctl --user show "$unit" -p MemoryPeak -p MemorySwapCurrent
echo "Saved outputs in $work"
