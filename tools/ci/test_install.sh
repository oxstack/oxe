#!/bin/sh
# Offline, unprivileged tests. Rewrite only the fixture copy's hardware paths.
set -eu
if ! command -v sha256sum >/dev/null 2>&1; then
  sha256sum() { shasum -a 256 "$@"; }
fi
cd "$(dirname "$0")/../.."
root=$(mktemp -d)
real_curl=$(command -v curl)
export real_curl
trap 'if [ -n "${server_pid:-}" ]; then kill "$server_pid" || :; fi; rm -rf "$root"' EXIT
export HOME="$root/home" XDG_CONFIG_HOME="$root/config" PATH="$root/bin:$PATH" root
mkdir -p "$root/bin" "$root/proc/device-tree" "$root/dev/dri" "$root/dist"
sed "s|/proc/|$root/proc/|g; s|/sys/|$root/sys/|g; s|/dev/fastrpc|$root/dev/fastrpc|g; s|/dev/dri|$root/dev/dri|g; s|/usr/share/vulkan|$root/usr/share/vulkan|g" install.sh > "$root/install.sh"
cd "$root"
cat >bin/uname <<'MOCK'
#!/bin/sh
case $1 in -s) echo "${os:-Linux}" ;; -m) echo "${arch:-aarch64}" ;; esac
MOCK
cat >bin/sw_vers <<'MOCK'
#!/bin/sh
echo "${mock_version:-15.0}"
MOCK
cat >bin/sysctl <<'MOCK'
#!/bin/sh
case $2 in hw.physicalcpu) echo 12 ;; hw.memsize) echo "${mock_ram:-51539607552}" ;; hw.optional.arm.FEAT_DotProd) echo "${mock_dot:-1}" ;; *) exit 1 ;; esac
MOCK
cat >bin/getconf <<'MOCK'
#!/bin/sh
echo "$cores"
MOCK
cat >bin/curl <<'MOCK'
#!/bin/sh
echo "$*" >> "$root/network"
while [ "$1" != -o ]; do shift; done
case "$3" in
    http://127.0.0.1:8090/health) exit 0 ;;
    https://huggingface.co/*)
        exec "$real_curl" -q -fsSL -C - --noproxy '*' -o "$2" "http://127.0.0.1:$(cat "$root/port")/${3##*/}" ;;
esac
case "$2" in
    /dev/null) echo https://github.com/oxstack/oxe/releases/tag/v1.2.3 ;;
    *) cp "$root/dist/${2##*/}" "$2" ;;
esac
MOCK
cat >bin/gh <<'MOCK'
#!/bin/sh
echo "$*" >> "$root/network"
exit "${attest:-0}"
MOCK
cat >bin/systemctl <<'MOCK'
#!/bin/sh
echo "$*" >> "$root/systemctl.log"
MOCK
cat >bin/launchctl <<'MOCK'
#!/bin/sh
echo "$*" >> "$root/launchctl.log"
if [ "$1" = bootstrap ]; then : >"$root/running"; fi
if [ "$1" = print ]; then
    [ -f "$root/running" ] || exit 1
    echo 'state = running'
fi
MOCK
chmod +x bin/*
contains() { grep -Fq -- "$2" "$1" || { cat "$1"; echo "missing $2" >&2; exit 1; }; }
reject() { if sh install.sh "$@" >out 2>&1; then echo "unexpected success $*"; exit 1; fi; }

unset OXE_CHANNEL OXE_WITH_MODEL OXE_MODEL_DIR OXE_MODELS_DIR XDG_DATA_HOME
export cores=8
echo 'MemTotal: 15500000 kB' >proc/meminfo
printf 'qcom,x1p42100\000' >proc/device-tree/compatible
sh install.sh --dry-run --model 'test one.gguf' --prefix "$root/my prefix" >out
for item in 'X Plus | 8c | 16 GiB' 'CDSP unavailable' 'MEMLAT not detected' 'MemoryMax=13G' 'MemorySwapMax=0' 'my prefix/bin/oxe" serve --allow-empty --listen 127.0.0.1:8090' '"model":"test_one"' 'strict lossless decoding'; do
    contains out "$item"
done
sh install.sh --no-service --dry-run --model 'test one.gguf' --prefix "$root/my prefix" >out
contains out '--ctx-size 16384'
contains out '--ubatch-size 2048'
contains out 'my prefix/bin/oxe-server'
if grep -Eq -- '--(fast|turbo)-alias|:(fast|turbo)' out; then cat out; exit 1; fi
[ ! -e "$root/my prefix" ]
export cores=12
echo 'MemTotal: 31900000 kB' >proc/meminfo
printf 'board\000qcom,x1e80100\000' >proc/device-tree/compatible
mkdir -p sys/class/devfreq/scmi-memlat usr/share/vulkan/icd.d
touch dev/dri/renderD128 dev/fastrpc-cdsp usr/share/vulkan/icd.d/freedreno_icd.aarch64.json
sh install.sh --check >out
contains out 'Turnip Vulkan ICD detected'
contains out 'MEMLAT active'
contains out 'CDSP accessible'
sh install.sh --dry-run >out
for item in 'X Elite | 12c | 32 GiB' 'MemoryMax=28G' 'serve --allow-empty --listen 127.0.0.1:8090'; do
    contains out "$item"
done
sh install.sh --no-service --dry-run >out
contains out '--ctx-size 65536'
contains out '--ubatch-size 4096'
contains out '--oxe-npu-prefill auto'
reject --channel
reject --channel beta
sh install.sh --channel dev --dry-run --model Qwen4-35B.gguf >out
contains out 'latest dev release'
contains out 'Environment=OXE_QWEN4_NVME_KV=auto'
sh install.sh --no-service --dry-run --model Qwen4-35B.gguf >out
contains out '--ctx-size 262144'
OXE_CHANNEL=dev sh install.sh --no-service --channel stable --dry-run --model MiniCPM5.gguf >out
contains out 'latest stable release'
contains out '--ctx-size 131072'
(arch=x86_64 reject --check)
reject --model
reject --model missing.gguf
reject --unknown
echo 'other' >proc/device-tree/compatible
reject --dry-run
printf 'CPU implementer\t: 0x61\nFeatures : asimddp asimdhp asimdfhm i8mm bf16\n' >proc/cpuinfo
echo 'MemTotal: 15500000 kB' >proc/meminfo
cores=8 sh install.sh --no-service --dry-run >out
echo 'MemTotal: 31900000 kB' >proc/meminfo
contains out '--ubatch-size 1024'
contains out 'Apple Silicon Linux | 8c'
contains out '--oxe-npu-prefill none'
contains out '--alias model --host 127.0.0.1'
if grep -Eq 'Snapdragon|CDSP|Adreno|FastRPC' out; then exit 1; fi
echo 'Features : asimddp asimdhp asimdfhm i8mm bf16' >proc/cpuinfo
sh install.sh --check >out
contains out 'ARM64 Linux'
echo 'qcom,x1e80100' >proc/device-tree/compatible
reject --with-model
reject --model-dir
reject --with-model invalid --dry-run
contains out 'Usage:'
reject --model existing.gguf --with-model auto
for spec in 8:nanbeige 14:nanbeige 15:minicpm5 16:minicpm5 29:minicpm5 30:qwen4 32:qwen4; do
    echo "MemTotal: $((${spec%:*} * 1048576)) kB" >proc/meminfo
    sh install.sh --dry-run --with-model auto >out
    contains out "$HOME/.local/share/oxe/models/${spec#*:}/"
done
sh install.sh --dry-run >out
contains out 'sh install.sh --with-model auto'
contains out 'built-in blk.40 MTP + SAM'
OXE_WITH_MODEL=nanbeige XDG_DATA_HOME="$root/data" sh install.sh --dry-run >out
contains out "$root/data/oxe/models/nanbeige/"
OXE_MODEL_DIR="$root/models" sh install.sh --with-model minicpm5 --dry-run >out
contains out "$root/models/minicpm5/"
OXE_WITH_MODEL=auto sh install.sh --dry-run --with-model qwen4 --model-dir "my models" >out
contains out "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf -> $root/my models/qwen4/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
contains out "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf -> $root/my models/qwen4/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"
if grep -Eq 'DFlash2|--draft-model' out; then exit 1; fi
if grep -q -- '--spec-type' out; then exit 1; fi
if grep -q -- '--draft 3' out; then exit 1; fi
OXE_WITH_MODEL=auto sh install.sh --dry-run --with-model minicpm5 --model-dir "my models" >out
contains out "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -> $root/my models/minicpm5/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
contains out "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/resolve/main/MiniCPM5-15B-A2.5B-DSpark.gguf -> $root/my models/minicpm5/MiniCPM5-15B-A2.5B-DSpark.gguf"
OXE_WITH_MODEL=auto sh install.sh --dry-run --with-model nanbeige --model-dir "my models" >out
contains out "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q6_K.gguf -> $root/my models/nanbeige/Nanbeige4.3-3B-Q6_K.gguf"
contains out "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/resolve/main/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf -> $root/my models/nanbeige/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf"
[ ! -e "my models" ] && [ ! -e "$HOME" ] && [ ! -e network ] && [ ! -e systemctl.log ] || exit 1

stem=oxe-v1.2.3-linux-aarch64
mkdir -p "$stem/usr/bin"
for exe in oxe oxe-server; do
    printf '#!/bin/sh\necho "%s 1.2.3"\n' "$exe" > "$stem/usr/bin/$exe"
    cat >>"$stem/usr/bin/$exe" <<'MOCK'
if [ "$1" = models ]; then
    [ "$2" = add ] && [ -s "$3" ] || exit 1
    echo "$*" >>"$root/add.log"
    exit "${add_status:-0}"
fi
MOCK
    chmod +x "$stem/usr/bin/$exe"
done
tar czf "dist/$stem.tar.gz" "$stem"
echo 'corrupt' >dist/SHA256SUMS
reject --no-service
(cd dist && sha256sum "$stem.tar.gz" > SHA256SUMS)
echo bad >>"dist/$stem.tar.gz"
reject --no-service
tar czf "dist/$stem.tar.gz" "$stem"
(cd dist && sha256sum "$stem.tar.gz" > SHA256SUMS)
(attest=1 reject --no-service)
[ ! -e "$HOME/.local/bin/oxe" ]
# Keep the real gh and GNU checksum tools out of these offline fixtures.
mkdir minimal
for tool in id cat sh awk tr grep sed mkdir mktemp rm cp tar gzip mv ln; do
    ln -s "$(command -v "$tool")" "minimal/$tool"
done
: >network
ln -s "$root/bin/uname" minimal/uname
ln -s "$root/bin/getconf" minimal/getconf
(PATH="$root/minimal" reject --no-service)
contains out 'requires GitHub CLI'
[ ! -s network ]
[ ! -e "$HOME/.local/bin/oxe" ]
sh install.sh --no-service >out
[ ! -e systemctl.log ]
contains network "attestation verify $stem.tar.gz --repo oxstack/oxe --signer-workflow oxstack/oxe/.github/workflows/release.yml"
[ "$(readlink "$HOME/.local/bin/oxe")" = "$HOME/.local/lib/oxe/v1.2.3/oxe" ]
mkdir -p "$stem/usr/lib/oxe/dsp" "$HOME/.local/lib/oxe/dsp"
echo existing >"$HOME/.local/lib/oxe/dsp/liboxn_skel_v73.so"
echo fixture >"$stem/usr/lib/oxe/dsp/liboxn_skel_v73.so"
tar czf "dist/$stem.tar.gz" "$stem"
(cd dist && sha256sum "$stem.tar.gz" > SHA256SUMS)
sh install.sh --no-auto-update >out
units=$XDG_CONFIG_HOME/systemd/user
[ ! -e "$units/oxe-update.timer" ] && [ ! -e "$units/oxe-update.service" ] || exit 1
if grep -q oxe-update systemctl.log; then exit 1; fi
sh <install.sh >out
contains systemctl.log 'enable --now oxe-update.timer'
sh install.sh --no-auto-update >out
contains systemctl.log 'disable --now oxe-update.timer'
mv "$units/oxe-update.timer" managed.timer
echo custom > "$units/oxe-update.timer"
: >systemctl.log
sh install.sh --no-auto-update >out
if grep -q oxe-update systemctl.log; then exit 1; fi
mv managed.timer "$units/oxe-update.timer"
contains "$units/oxe-update.service" 'Type=oneshot'
contains "$units/oxe-update.service" '/bin/oxe" update --if-idle'
for item in OnBootSec=10m OnUnitActiveSec=6h RandomizedDelaySec=15m Persistent=true; do
    contains "$units/oxe-update.timer" "$item"
done
contains "$HOME/.local/lib/oxe/v1.2.3/dsp/liboxn_skel_v73.so" fixture
contains "$HOME/.local/lib/oxe/dsp/liboxn_skel_v73.so" existing
contains out 'oxe is healthy'
contains "$units/oxe.service" '/bin/oxe" serve --allow-empty --listen 127.0.0.1:8090'
if grep -q ConditionPathExists "$units/oxe.service"; then exit 1; fi
[ ! -e add.log ]
contains systemctl.log 'enable oxe.service'
contains systemctl.log 'restart oxe.service'
# Upgrading an Arcade-managed service must reuse the same unit.
echo '# Managed by OXE Arcade' >"$units/oxe.service"
echo fixture >'my % model.gguf'
sh install.sh --prefix "$root/my prefix" --model 'my % model.gguf' >out
unit=$XDG_CONFIG_HOME/systemd/user/oxe.service
contains add.log 'my % model.gguf --id my___model --ctx 65536 --oxe-npu-prefill auto'
rm add.log
contains "$unit" 'my prefix/bin/oxe" serve --allow-empty --listen 127.0.0.1:8090'
contains "$unit" 'SendSIGKILL=no'
for setting in MemorySwapMax=0 LimitMEMLOCK=infinity TimeoutStopSec=15 NoNewPrivileges=true; do
    contains "$unit" "$setting"
done
contains systemctl.log 'restart oxe.service'
if command -v systemd-analyze >/dev/null; then XDG_RUNTIME_DIR="$root" systemd-analyze --user verify "$unit" "$units/oxe-update.timer" "$units/oxe-update.service"; fi
# Serve tiny weights over loopback and exercise a real HTTP Range transfer.
python3 - <<'SERVER' &
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

class Weights(BaseHTTPRequestHandler):
    def do_GET(self):
        data = b"fixture"
        partial = self.headers.get("Range") == "bytes=3-"
        self.send_response(206 if partial else 200)
        if partial:
            self.send_header("Content-Range", "bytes 3-6/7")
            data = data[3:]
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

server = HTTPServer(("127.0.0.1", 0), Weights)
Path("port").write_text(str(server.server_port))
server.serve_forever()
SERVER
server_pid=$!
for _ in 1 2 3 4 5; do [ ! -s port ] || break; sleep 1; done
[ -s port ]
hash=$(printf fixture | sha256sum)
sed "s/weight [a-f0-9]\{64\}/weight ${hash%% *}/g" install.sh >fixture.sh
mv fixture.sh install.sh
dir="$root/my models/qwen4"
mkdir -p "$dir"
first="$dir/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
printf fix >"$first.part"
printf corrupt >"$first"
reject --with-model auto --model-dir "my models"
contains out 'SHA-256 mismatch'
[ ! -e add.log ]
rm "$first"
: >systemctl.log
(add_status=1 reject --with-model auto --model-dir "my models")
if grep -q restart systemctl.log; then exit 1; fi
contains network '-fL -C -'
contains "$first" fixture
contains "$dir/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf" fixture
[ ! -e "$first.part" ]
: >network
sh install.sh --with-model auto --model-dir "my models" >out
if grep -q huggingface network; then exit 1; fi
contains add.log "models add $first --id qwen4 --ctx 262144"
if grep -Eq -- '--spec-type|--draft-model' add.log; then exit 1; fi
contains "$unit" '/bin/oxe" serve --allow-empty --listen 127.0.0.1:8090'
if grep -q -- '--draft' "$unit"; then exit 1; fi
contains systemctl.log 'restart oxe.service'
contains systemctl.log 'is-active --quiet oxe.service'
contains network '127.0.0.1:8090/health'
cp systemctl.log before.log
OXE_WITH_MODEL=minicpm5 sh install.sh --no-service >out
contains add.log 'MiniCPM5-15B-A2.5B-Q4_K_M.gguf --id minicpm5 --ctx 131072'
contains out '--draft-model "'
contains out 'MiniCPM5-15B-A2.5B-DSpark.gguf'
cmp before.log systemctl.log
echo 'user unit' >"$unit"
reject
contains "$unit" 'user unit'
stem=oxe-v1.2.3-darwin-aarch64
mkdir -p "$stem/usr"
cp -R oxe-v1.2.3-linux-aarch64/usr/bin "$stem/usr/"
tar czf "dist/$stem.tar.gz" "$stem"
(cd dist && sha256sum "$stem.tar.gz" > SHA256SUMS)
rm -f systemctl.log
(os=Darwin arch=arm64 mock_version=14.6 reject --check)
(os=Darwin arch=arm64 mock_dot=0 reject --check)
(os=Darwin arch=arm64 mock_ram=4294967296 reject --check)
os=Darwin arch=arm64 mock_ram=8589934592 sh install.sh --check >out 2>err
contains out '8 GiB unified RAM'
contains err 'Nanbeige4.3-3B'
contains err '16 GiB+ for 15B or Qwen4 Q3_K_XXS and 32 GiB+ for UD-Q4_K_S'
agents=$HOME/Library/LaunchAgents
mkdir -p "$agents"
legacy=$agents/eu.oxstack.oxe.serve.plist
echo '<!-- Managed by OXE Arcade -->' >"$legacy"
touch running
os=Darwin arch=arm64 sh install.sh --prefix "$root/optout" --model 'my % model.gguf' --no-auto-update >out
[ ! -e "$legacy" ]
contains launchctl.log "bootout gui/$(id -u)/eu.oxstack.oxe.serve"
[ ! -e "$agents/eu.oxstack.oxe.update.plist" ]
contains add.log 'my % model.gguf --id my___model --ctx 65536 --oxe-npu-prefill none'
router=$agents/eu.oxstack.oxe.plist
contains "$router" "$root/optout/bin/oxe"
rm add.log
if command -v shasum >/dev/null; then
    ln -s "$(command -v shasum)" minimal/shasum
    os=Darwin arch=arm64 PATH="$root/bin:$root/minimal" sh install.sh --prefix "$root/darwin" >out
else
    os=Darwin arch=arm64 sh install.sh --prefix "$root/darwin" >out
fi
[ ! -e add.log ]
contains out 'oxe is healthy'
for arg in "$root/darwin/bin/oxe" serve --allow-empty --listen 127.0.0.1:8090; do
    contains "$router" "<string>$arg</string>"
done
contains out '48 GiB unified RAM'
[ -x "$root/darwin/bin/oxe-server" ]
[ -x "$root/darwin/bin/oxe" ]
[ ! -e systemctl.log ]
contains network "$stem.tar.gz"
agent=$agents/eu.oxstack.oxe.update.plist
for item in 21600 "$root/darwin/bin/oxe" '<string>update</string>' '--if-idle' StandardErrorPath; do
    contains "$agent" "$item"
done
contains launchctl.log "bootstrap gui/$(id -u) $agent"
touch running
os=Darwin arch=arm64 sh install.sh --prefix "$root/darwin" --no-auto-update >out
contains launchctl.log "disable gui/$(id -u)/eu.oxstack.oxe.update"
contains launchctl.log "bootout gui/$(id -u)/eu.oxstack.oxe.update"
mv "$agent" managed.plist
echo custom > "$agent"
: >launchctl.log
os=Darwin arch=arm64 sh install.sh --prefix "$root/darwin" --no-auto-update >out
if grep -q oxe.update launchctl.log; then exit 1; fi
mv managed.plist "$agent"
touch running
os=Darwin arch=arm64 sh install.sh --with-model qwen4 >out
contains add.log '--id qwen4 --ctx 262144'
if grep -Eq -- '--spec-type|--draft-model' add.log; then exit 1; fi
if grep -q -- '<string>--draft</string>' "$agents/eu.oxstack.oxe.plist"; then exit 1; fi
if grep -q -- '--draft-model' "$agents/eu.oxstack.oxe.plist"; then exit 1; fi
os=Darwin arch=arm64 mock_ram=8589934592 sh install.sh --with-model auto >out
contains add.log 'Nanbeige4.3-3B-Q6_K.gguf --id nanbeige --ctx 4096'
contains add.log '--draft-model'
contains add.log 'Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf'
contains "$router" '<string>--allow-empty</string>'
if grep -q -- '--draft-model' "$router"; then exit 1; fi
contains launchctl.log "bootout gui/$(id -u)/eu.oxstack.oxe"
contains out 'oxe is healthy'
# The rolling tag stays fixed while the archive and the binary use different SHA separators.
tag=v1.2.4-dev.42.1a2b3c4
bundle=oxe-$tag.provenance.jsonl
echo '{}' >"dist/$bundle"
: >dist/SHA256SUMS
for platform in linux darwin; do
    stem=oxe-$tag-$platform-aarch64
    mkdir -p "$stem/usr/bin"
    for exe in oxe oxe-server; do
        printf '#!/bin/sh\necho "%s 1.2.4-dev.42+1a2b3c4"\n' "$exe" > "$stem/usr/bin/$exe"
        chmod +x "$stem/usr/bin/$exe"
    done
    tar czf "dist/$stem.tar.gz" "$stem"
    (cd dist && sha256sum "$stem.tar.gz" >> SHA256SUMS)
done
: >network
saved=$HOME/.local/lib/oxe/update-channel
(attest=1 reject --channel dev --no-service)
contains "$saved" stable
contains "$XDG_CONFIG_HOME/oxe/update-channel" stable
OXE_CHANNEL=dev sh install.sh --no-service >out
contains "$saved" dev
contains "$XDG_CONFIG_HOME/oxe/update-channel" dev
contains network "/download/dev/oxe-$tag-linux-aarch64.tar.gz"
contains network "--bundle $bundle --repo oxstack/oxe --signer-workflow oxstack/oxe/.github/workflows/dev-build.yml"
[ "$(readlink "$HOME/.local/bin/oxe")" = "$HOME/.local/lib/oxe/$tag/oxe" ]
touch Qwen4.gguf
os=Darwin arch=arm64 sh install.sh --channel dev --prefix "$root/darwin" --model Qwen4.gguf >out
contains "$agents/eu.oxstack.oxe.plist" '<key>OXE_QWEN4_NVME_KV</key><string>auto</string>'
contains network "/download/dev/oxe-$tag-darwin-aarch64.tar.gz"
contains "$root/darwin/lib/oxe/update-channel" dev
(cd dist && sha256sum oxe-v1.2.3-linux-aarch64.tar.gz > SHA256SUMS)
sh install.sh --channel stable --no-service >out
contains "$saved" stable
contains "$XDG_CONFIG_HOME/oxe/update-channel" stable
echo 'installer tests passed'
