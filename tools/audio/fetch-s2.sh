#!/bin/sh
# For private research use after reviewing the pinned Fish Audio Research License.
set -eu
umask 077
base=https://huggingface.co/fishaudio/s2-pro/resolve/1de9996b6be38b745688de084d87a5633f714e4e
dest=${1:?provide a private directory outside the checkout}
mkdir -p "$dest"
cd "$dest"
space=$(df -Pk .)
available=$(printf '%s\n' "$space" | awk 'END {print $4}')
case $available in ''|*[!0-9]*) echo 'Cannot determine available disk space' >&2; exit 1 ;; esac
if [ "$available" -lt 12000000 ]; then
    echo 'Need 12 GB free for S2-Pro' >&2
    exit 1
fi
for name in LICENSE.md config.json model.safetensors.index.json; do
    curl --retry 3 -fsSL "$base/$name" -o "$name"
done
for n in 1 2 tokenizer codec; do
    name=model-0000$n-of-00002.safetensors
    case $n in
        tokenizer) name=tokenizer.json; hash=f24e08099d45a8adf3f52f5f0b03276e433bb9d689bb15fcbcc48ce58744588b ;;
        codec) name=codec.pth; hash=74fc41c5a7151c6f350af8bd7e5d6e3accfcc7f3dfbfac23afd35af07052bb2f ;;
        1) hash=c4218e8ac93be83b35eee30b4f94cb2e9b5ecff40f3e21611438d2f4f8804aad ;;
        2) hash=76738d23465deaac431433232c0762908cc99a6eddc3d49f67307d92680827be ;;
    esac
    file=$name
    if [ ! -f "$name" ]; then
        curl --retry 3 -fLsS -C - "$base/$name?download=true" -o "$name.part"
        file=$name.part
    fi
    if command -v sha256sum >/dev/null; then
        echo "$hash  $file" | sha256sum -c -
    else
        echo "$hash  $file" | shasum -a 256 -c -
    fi
    if [ "$file" != "$name" ]; then mv "$file" "$name"; fi
done
