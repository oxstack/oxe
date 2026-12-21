#!/usr/bin/env bash
# Exercise policy writes without touching live sysfs or needing privileges.
set -euo pipefail
script="$(dirname "$0")/../snapdragon-perf-tune.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/policy0" "$tmp/policy4"
echo 0 > "$tmp/policy0/boost"
echo 0 > "$tmp/policy4/boost"
# Load functions only. Simulate the kernel diagnostic from Bash printf.
sed '/^case "\$MODE" in/,$d' "$script" > "$tmp/test.sh"
cat >> "$tmp/test.sh" <<'SH'
require_root() { :; }
find_gpu_devfreq() { :; }
CPUFREQ_ROOT="$test_root"
STATE_FILE="$test_root/state"
printf() {
  if [[ ${pol:-} == */policy0 ]]; then
    echo "printf: write error: $diagnostic" >&2
    return 1
  fi
  builtin printf "$@"
}
cmd_apply
SH
export test_root="$tmp"
diagnostic='Invalid argument' bash "$tmp/test.sh" --apply > "$tmp/log" 2>&1
grep -q 'policy0 has no hardware boost OPP' "$tmp/log"
[[ $(cat "$tmp/policy4/boost") == 1 ]]
if diagnostic='Input/output error' bash "$tmp/test.sh" --apply > "$tmp/log" 2>&1; then
  exit 1
fi
grep -q 'Input/output error' "$tmp/log"
bash "$script" --print-persistent > "$tmp/conf"
grep -q '/governor - - - - performance$' "$tmp/conf"
grep -q '/cpufreq/boost - - - - 1$' "$tmp/conf"
