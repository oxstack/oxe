#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -pthread \
    "$here/validate_fastrpc_queue.c" -o "$tmp/validate"
"$tmp/validate" "$@"
if [ "$1" = --offline ]; then
    "${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -pthread \
        "$here/test_fastrpc_queue.c" -Wl,--wrap=ioctl -o "$tmp/mock"
    # Never present simulated RTTs as measurements, even on test failure.
    "$tmp/mock" >/dev/null 2>"$tmp/errors" || {
        cat "$tmp/errors" >&2
        exit 1
    }
    echo "mock PASS: queue, stock fallback, readiness, faults, fd teardown"
fi
