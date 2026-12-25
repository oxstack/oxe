#!/usr/bin/env bash
# FILE_VERSION=v0.10.0 build_linux_bundle.sh ENGINE_ARCHIVE [DIST_DIR]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
tag=${FILE_VERSION:-v$(awk -F'"' '/^version *=/ {print $2; exit}' "$root/Cargo.toml")}
[[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$ ]]
[[ $(uname -sm) == "Linux aarch64" ]]
engine=${1:?pass the matching Linux engine tar.gz}
out=${2:-"$root/dist"}
stem=oxe-arcade-$tag-linux-aarch64
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
prefix=$stage/$stem/usr
private=$prefix/lib/oxe-arcade
mkdir -p "$private" "$out"
tar -xzf "$engine" -C "$private" --strip-components=1 "oxe-$tag-linux-aarch64"
bin=$private/usr/bin
for tool in oxe oxe-server; do
    [[ -x "$bin/$tool" ]]
done
target=${CARGO_TARGET_DIR:-"$root/target"}
OX_BUILD_VERSION="${tag#v}" cargo build --manifest-path "$root/Cargo.toml" --locked --release -p oxe-app --target-dir "$target"
install -m755 "$target/release/oxe-app" "$bin/oxe-arcade"
install -Dm755 "$here/oxe-arcade" "$prefix/bin/oxe-arcade"
id=eu.oxstack.oxe-arcade
desktop-file-validate "$here/$id.desktop"
install -Dm644 "$here/$id.desktop" "$prefix/share/applications/$id.desktop"
install -Dm644 "$here/$id.svg" "$prefix/share/icons/hicolor/scalable/apps/$id.svg"
install -Dm644 "$here/$id.png" "$prefix/share/icons/hicolor/512x512/apps/$id.png"
[[ $("$prefix/bin/oxe-arcade" --version) == "OXE Arcade ${tag#v}" ]]
tar -C "$stage" -czf "$out/$stem.tar.gz" "$stem"
(cd "$out" && sha256sum "$stem.tar.gz" > "$stem.tar.gz.sha256")
