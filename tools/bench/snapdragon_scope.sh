#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One attended visit per scope. Propagate child failures and reject unbalanced
# allocation counters even if free pages happen to recover.
set -euo pipefail
if [[ ${1:-} != --inside ]]; then
    export OXN_ATTENDED=1
    exec systemd-run --user --scope --quiet -p MemoryMax=26G -p MemorySwapMax=0 \
        bash "$0" --inside "$@"
fi
shift
(( $# )) || exit 2
group=/sys/fs/cgroup$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
pool=/sys/kernel/mm/cma/reserved
[[ $OXN_ATTENDED == 1 && $(<"$group/memory.max") == 27917287424 &&
   $(<"$group/memory.swap.max") == 0 ]]
before=$(<"$pool/available_pages")
allocated=$(<"$pool/alloc_pages_success")
released=$(<"$pool/release_pages_success")
failed=$(<"$pool/alloc_pages_fail")
status=0
"$@" || status=$?
# Device teardown may complete just after the process exits.
for ((i=0; i<100; i++)); do
    after=$(<"$pool/available_pages")
    alloc=$(( $(<"$pool/alloc_pages_success") - allocated ))
    free=$(( $(<"$pool/release_pages_success") - released ))
    if (( before == after && alloc == free )); then break; fi
    sleep 0.1
done
fail=$(( $(<"$pool/alloc_pages_fail") - failed ))
swap=$(<"$group/memory.swap.peak")
printf 'cma_before=%s cma_after=%s allocated=%s released=%s failures=%s swap_peak_bytes=%s\n' \
    "$before" "$after" "$alloc" "$free" "$fail" "$swap" >&2
if (( status == 0 && (before != after || alloc != free || fail || swap) )); then status=1; fi
exit "$status"
