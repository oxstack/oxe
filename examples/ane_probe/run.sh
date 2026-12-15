#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
xcrun clang++ -O3 -std=c++20 -Wall -Wextra -Werror -fobjc-arc -mmacosx-version-min=15.0 \
  -framework Foundation -framework Metal -framework CoreML -framework Accelerate \
  examples/ane_probe/probe.mm -o "$work/probe"
"$work/probe" "$work" "$@"
