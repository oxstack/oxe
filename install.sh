#!/bin/sh
# curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh
# Keep all side effects behind the final call so a truncated pipe cannot install.
set -eu

die() { printf 'oxe: %s\n' "$*" >&2; exit 1; }
usage() {
    echo 'Usage: sh install.sh [--channel stable|dev] [--check | --dry-run] [--prefix DIR] [--model FILE.gguf] [--no-service] [--no-auto-update]'
    echo '  --channel overrides OXE_CHANNEL (default stable) and saves the choice for updates.'
    echo '  --check probes hardware only. --dry-run prints the plan without network or writes.'
    echo '  Installation and scheduled updates require GitHub CLI (gh attestation verify).'
    echo '  Defaults to ~/.local and ~/.local/share/oxe/model.gguf. No weights are downloaded.'
}

probe() {
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64)
            platform=darwin
            version=$(sw_vers -productVersion)
            [ "${version%%.*}" -ge 15 ] || die 'requires macOS 15 or later'
            npu=none
            cores=$(sysctl -n hw.physicalcpu)
            [ "$(sysctl -n hw.optional.arm.FEAT_DotProd)" = 1 ] || die 'CPU requires DotProd'
            kb=$(($(sysctl -n hw.memsize) / 1024))
            chip='macOS arm64'
            ubatch=2048 ;;
        Linux-aarch64)
            platform=linux
            silicon=$(
                for f in /proc/device-tree/compatible /sys/firmware/devicetree/base/compatible /sys/devices/soc0/machine /sys/devices/soc0/family /proc/cpuinfo; do
                    if [ -r "$f" ]; then tr '\000' '\n' < "$f"; fi
                done | tr '[:upper:]' '[:lower:]'
            )
            cores=$(getconf _NPROCESSORS_ONLN)
            npu=auto
            case "$silicon" in
                *x1p*|*"snapdragon x plus"*) chip='X Plus' ;;
                *x1e*|*"snapdragon x elite"*) chip='X Elite' ;;
                *"snapdragon x"*) chip=X ;;
                *)
                    npu=none
                    chip='ARM64 Linux'
                    if awk '$1 == "CPU" && $2 == "implementer" && $NF == "0x61" { apple=1 } END { exit !apple }' /proc/cpuinfo; then
                        chip='Apple Silicon Linux'
                    fi
                    for feature in asimddp asimdhp asimdfhm i8mm bf16; do
                        printf '%s\n' "$silicon" | grep -qw "$feature" || die "CPU requires $feature"
                    done ;;
            esac
            case "$npu:$cores" in
                auto:8) chip='X Plus'; ubatch=2048 ;;
                auto:12) chip='X Elite'; ubatch=4096 ;;
                *) ubatch=2048 ;;
            esac
            kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
            ;;
        *) die 'requires Linux aarch64 or Darwin arm64' ;;
    esac
    if [ "$platform" = darwin ] && [ "$kb" -lt 16777216 ]; then
        [ "$kb" -ge 8388608 ] || die 'requires at least 8 GiB unified RAM'
        echo 'oxe: under 16 GiB, choose Nanbeige4.3-3B. Allow 16 GiB+ for 15B and 32 GiB+ for 35B.' >&2
        tier=8; limit=6G; ctx=4096; ubatch=512
    elif [ "$kb" -ge 29360128 ]; then
        tier=32; limit=28G; ctx=65536
    elif [ "$kb" -ge 12582912 ]; then
        tier=16; limit=13G; ctx=16384; ubatch=2048
    else
        die 'requires the 16 GiB or larger RAM tier'
    fi
    if [ "$npu" = none ]; then
        # Two grouped prompt microbatches share the 16 GiB M2 with the
        # resident target and draft. Keep the scratch below 4096 rows.
        if [ "$chip" = 'Apple Silicon Linux' ] && [ "$tier" = 16 ]; then ubatch=1024; fi
        if [ "$platform" = darwin ]; then
            echo "$chip | ${cores}c | $((kb / 1048576)) GiB unified RAM | CPU inference"
        else
            echo "$chip | ${cores}c | $tier GiB tier | CPU inference"
        fi
        return
    fi
    cdsp=unavailable
    if [ -r /dev/fastrpc-cdsp ] && [ -w /dev/fastrpc-cdsp ]; then cdsp=accessible; fi
    gpu=unavailable
    if [ -r /dev/dri/renderD128 ] && [ -w /dev/dri/renderD128 ]; then
        gpu='render node accessible, Turnip unconfirmed'
        for icd in /usr/share/vulkan/icd.d/*freedreno*json /usr/share/vulkan/icd.d/*turnip*json /etc/vulkan/icd.d/*freedreno*json; do
            if [ -r "$icd" ]; then gpu='Turnip Vulkan ICD detected'; break; fi
        done
    fi
    memlat='not detected'
    for dev in /sys/class/devfreq/*memlat* /sys/bus/platform/drivers/*memlat*/*:* /sys/bus/scmi/drivers/*memlat*/*:*; do
        if [ -d "$dev" ]; then memlat=active; break; fi
    done
    echo "Snapdragon $chip | ${cores}c | $tier GiB tier | Linux aarch64"
    echo "Hexagon v73 CDSP $cdsp | Adreno $gpu | SCMI MEMLAT $memlat"
}

fetch() { curl -q -fsSL --proto '=https' --retry 3 --connect-timeout 15 "$@"; }

replace_file() {
    if ! mv --version >/dev/null 2>&1; then
        [ ! -d "$2" ] || die "refusing directory $2"
        mv -fh "$1" "$2"
    else
        mv -fT "$1" "$2"
    fi
}

release() {
    repo=oxstack/oxe
    url=https://github.com/$repo/releases
    if [ "$channel" = dev ]; then
        release_url=$url/download/dev
        fetch -o "$tmp/SHA256SUMS" "$release_url/SHA256SUMS"
        # CI publishes both platforms. Reject ambiguous manifests during a roll.
        tag=$(awk -v suffix="-$platform-aarch64.tar.gz" '
            NF == 2 && substr($2, length($2)-length(suffix)+1) == suffix {
                if (++count > 1 || substr($2,1,4) != "oxe-") exit 1
                print substr($2,5,length($2)-length(suffix)-4)
            }' "$tmp/SHA256SUMS") || die 'ambiguous dev release'
        printf '%s\n' "$tag" | grep -Eq '^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)-dev\.(0|[1-9][0-9]*)\.[0-9a-f]{7}$' || die 'invalid dev release'
        stamp=${tag%.*}+${tag##*.}
        fetch -o "$tmp/oxe-$tag.provenance.jsonl" "$release_url/oxe-$tag.provenance.jsonl"
    else
        latest=$(fetch -o /dev/null -w '%{url_effective}' "$url/latest")
        tag=${latest##*/}
        printf '%s\n' "$tag" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+$' || die 'invalid release tag'
        stamp=$tag
        release_url=$url/download/$tag
        fetch -o "$tmp/SHA256SUMS" "$release_url/SHA256SUMS"
    fi
    stem=oxe-$tag-$platform-aarch64
    asset=$stem.tar.gz
    fetch -o "$tmp/$asset" "$release_url/$asset"
    (
        cd "$tmp"
        # Never let a manifest name other files on the host.
        digest=$(awk -v name="$asset" '$2 == name && NF == 2 {print $1}' SHA256SUMS)
        [ "${#digest}" = 64 ] || die 'missing or duplicate SHA256SUMS entry'
        printf '%s  %s\n' "$digest" "$asset" | sha256sum -c -
        if [ "$channel" = dev ]; then
            gh attestation verify "$asset" --bundle "oxe-$tag.provenance.jsonl" --repo "$repo" --signer-workflow "$repo/.github/workflows/dev-build.yml"
        else
            gh attestation verify "$asset" --repo "$repo" --signer-workflow "$repo/.github/workflows/release.yml"
        fi
        # Older releases only ship the host binaries.
        tar -tzf "$asset" > members
        if [ "$npu" = auto ] && grep -Fxq "$stem/usr/lib/oxe/dsp/liboxn_skel_v73.so" members; then
            tar -xzf "$asset" --no-same-owner "$stem/usr/lib/oxe/dsp/liboxn_skel_v73.so"
        fi
        tar -xzf "$asset" --no-same-owner "$stem/usr/bin/oxe" "$stem/usr/bin/oxe-server"
    )
    dest=$lib/$tag
    mkdir -p "$dest" "$prefix/bin"
    for exe in oxe oxe-server; do
        src=$tmp/$stem/usr/bin/$exe
        [ -f "$src" ] && [ ! -L "$src" ] && [ -x "$src" ] || die "invalid $exe"
        version=$("$src" --version) || die "cannot run $exe, check CPU and glibc compatibility"
        [ "$version" = "$exe ${stamp#v}" ] || die "version mismatch for $exe"
    done
    dsp=$tmp/$stem/usr/lib/oxe/dsp/liboxn_skel_v73.so
    if [ -e "$dsp" ] || [ -L "$dsp" ]; then
        [ -f "$dsp" ] && [ -s "$dsp" ] && [ ! -L "$dsp" ] || die 'invalid v73 skeleton'
        mkdir -p "$dest/dsp"
        replace_file "$dsp" "$dest/dsp/liboxn_skel_v73.so"
        echo "Installed open LLVM v73 skeleton in $dest/dsp. Device firmware, shell and FastRPC are still required."
    fi
    for exe in oxe oxe-server; do
        replace_file "$tmp/$stem/usr/bin/$exe" "$dest/$exe"
        ln -s "$dest/$exe" "$tmp/$exe"
        replace_file "$tmp/$exe" "$prefix/bin/$exe"
    done
    printf '%s\n' "$channel" > "$tmp/update-channel"
    replace_file "$tmp/update-channel" "$lib/update-channel"
    echo "Installed oxe and oxe-server $tag in $dest"
}

# Quote a single systemd argument. ExecStart's ':' prefix disables dollar expansion.
unit_arg() {
    printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g; s/%/%%/g; s/^/"/; s/$/"/'
}

write_unit() {
    cat <<UNIT
# Managed by oxe install.sh
[Unit]
Description=oxe local inference
ConditionPathExists=$(printf '%s' "$model" | sed 's/%/%%/g')

[Service]
${pager:+Environment=$pager}
ExecStart=:$(unit_arg "$prefix/bin/oxe-server") --model $(unit_arg "$model") $args
MemoryMax=$limit
MemorySwapMax=0
TimeoutStopSec=120
SendSIGKILL=no

[Install]
WantedBy=default.target
UNIT
}

# Escape substitutions in the double-quoted foreground command.
shell_escape() {
    printf '%s' "$1" | sed 's/[\\`"$]/\\&/g'
}

foreground() {
    printf 'Run %s"%s/bin/oxe-server" --model "%s" %s\n' "${pager:+$pager }" "$(shell_escape "$prefix")" "$(shell_escape "$model")" "$args"
}

examples() {
    echo 'One resident model | strict (default), :fast (near-lossless), :turbo (max speed)'
    for id in "$alias" "$alias:fast" "$alias:turbo"; do
        printf "curl -fsS http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"%s\",\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":64}'\n" "$id"
    done
}

check_managed() {
    if [ -e "$1" ] || [ -L "$1" ]; then
        if [ -L "$1" ] || ! grep -Fqx "$2" "$1"; then
            die "existing $1, try --no-service"
        fi
    fi
}

write_updates() {
    cat > "$tmp/oxe-update.service" <<UNIT
# Managed by oxe install.sh
[Unit]
Description=Update oxe while idle

[Service]
Type=oneshot
ExecStart=:$(unit_arg "$prefix/bin/oxe") update --if-idle
TimeoutStartSec=infinity
UNIT
    cat > "$tmp/oxe-update.timer" <<'UNIT'
# Managed by oxe install.sh
[Unit]
Description=Check for oxe updates every six hours

[Timer]
OnBootSec=10m
OnUnitActiveSec=6h
RandomizedDelaySec=15m
Persistent=true

[Install]
WantedBy=timers.target
UNIT
    for name in oxe-update.service oxe-update.timer; do
        replace_file "$tmp/$name" "$units/$name"
    done
}

xml() {
    printf '%s' "$1" | sed 's/\&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g'
}

write_agent() {
    label=$1
    shift
    cat <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!-- Managed by oxe install.sh -->
<plist version="1.0"><dict>
<key>Label</key><string>$label</string>
<key>ProgramArguments</key><array>
PLIST
    for arg do printf '<string>%s</string>\n' "$(xml "$arg")"; done
    echo '</array>'
    if [ "$label" = eu.oxstack.oxe.update ]; then
        echo '<key>StartInterval</key><integer>21600</integer>'
    else
        echo '<key>RunAtLoad</key><true/>'
    fi
    pager_xml=
    if [ "$label" = eu.oxstack.oxe ] && [ -n "$pager" ]; then
        pager_xml='<key>OXE_QWEN4_NVME_KV</key><string>auto</string>'
    fi
    cat <<PLIST
<key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>$pager_xml</dict>
<key>StandardOutPath</key><string>$(xml "$logs/$label.log")</string>
<key>StandardErrorPath</key><string>$(xml "$logs/$label.err.log")</string>
</dict></plist>
PLIST
}

load_agent() {
    plist=$agents/$1.plist
    write_agent "$@" > "$tmp/$1.plist"
    replace_file "$tmp/$1.plist" "$plist"
    if launchctl print "$domain/$1" >/dev/null 2>&1; then
        launchctl bootout "$domain/$1"
    fi
    launchctl enable "$domain/$1"
    launchctl bootstrap "$domain" "$plist"
}

install_agents() {
    mkdir -p "$agents" "$logs" "$prefix/share/oxe"
    domain=gui/$(id -u)
    if [ -f "$model" ]; then
        # args consists only of fixed flags, sanitized aliases and integers.
        # shellcheck disable=SC2086
        load_agent eu.oxstack.oxe "$prefix/bin/oxe-server" --model "$model" $args
    else
        foreground
    fi
    if [ "$auto_update" = yes ]; then
        load_agent eu.oxstack.oxe.update "$prefix/bin/oxe" update --if-idle
    fi
}


main() {
    prefix=$HOME/.local
    model=
    service=yes
    auto_update=yes
    mode=install
    channel=${OXE_CHANNEL-stable}
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --check|--dry-run) mode=$1 ;;
            --channel)
                channel=${2:-}
                [ -n "$channel" ] || die 'missing channel'
                shift ;;
            --prefix|--model)
                [ -n "${2:-}" ] || die "$1 requires a path"
                if [ "$1" = --prefix ]; then prefix=$2; else model=$2; fi
                shift ;;
            --no-auto-update) auto_update=no ;;
            --no-service) service=no ;;
            --help|-h) usage; return ;;
            *) usage >&2; die "unknown option $1" ;;
        esac
        shift
    done
    case "$channel" in stable|dev) ;; *) die 'expected channel stable or dev' ;; esac
    probe
    if [ "$mode" = --check ]; then return; fi
    case "$prefix" in /*) ;; *) prefix=$PWD/$prefix ;; esac
    if [ -z "$model" ]; then
        model=$prefix/share/oxe/model.gguf
    elif [ "$mode" = install ]; then
        [ -f "$model" ] && [ -r "$model" ] || die "cannot read $model"
    fi
    case "$model" in /*) ;; *) model=$PWD/$model ;; esac
    case "$prefix$model" in *[[:cntrl:]]*) die 'control character in path' ;; esac
    alias=${model##*/}
    alias=$(printf '%s' "${alias%.gguf}" | LC_ALL=C tr -c 'a-zA-Z0-9._-' '_')
    [ -n "$alias" ] || die 'empty model name'
    pager=
    if [ "$tier" = 32 ]; then
        case "$(printf '%s' "$alias" | tr '[:upper:]' '[:lower:]')" in
            *qwen4*) ctx=262144; pager=OXE_QWEN4_NVME_KV=auto ;;
            *minicpm5*) ctx=131072 ;;
        esac
    fi
    args="--alias $alias --fast-alias $alias:fast --turbo-alias $alias:turbo --host 127.0.0.1 --port 8090 --ctx-size $ctx --ubatch-size $ubatch --oxe-npu-prefill $npu"
    lib=$prefix/lib/oxe
    units=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
    unit=$units/oxe.service
    agents=$HOME/Library/LaunchAgents
    logs=$HOME/Library/Logs
    if [ "$mode" = --dry-run ]; then
        printf 'Would verify and install latest %s release into %s and %s/bin\n' "$channel" "$lib" "$prefix"
        if [ "$service" = yes ] && [ "$platform" = linux ]; then write_unit; else foreground; fi
        if [ "$service:$auto_update" = yes:yes ]; then echo 'Schedule oxe update --if-idle every six hours'; fi
        examples
        return
    fi
    command -v gh >/dev/null ||
        die 'requires GitHub CLI (gh) to verify release provenance attestation'
    if ! command -v sha256sum >/dev/null && command -v shasum >/dev/null; then
        sha256sum() { shasum -a 256 "$@"; }
    fi
    for tool in curl tar gzip sha256sum mktemp; do command -v "$tool" >/dev/null || die "missing $tool"; done
    if [ "$service:$platform" = yes:linux ]; then
        systemctl --user show-environment >/dev/null || die 'user systemd unavailable, try --no-service'
        check_managed "$unit" '# Managed by oxe install.sh'
        if [ "$auto_update" = yes ]; then
            for name in oxe-update.service oxe-update.timer; do
                check_managed "$units/$name" '# Managed by oxe install.sh'
            done
        fi
    elif [ "$service" = yes ]; then
        command -v launchctl >/dev/null || die 'launchctl unavailable, try --no-service'
        if [ -f "$model" ]; then check_managed "$agents/eu.oxstack.oxe.plist" '<!-- Managed by oxe install.sh -->'; fi
        if [ "$auto_update" = yes ]; then check_managed "$agents/eu.oxstack.oxe.update.plist" '<!-- Managed by oxe install.sh -->'; fi
    fi
    for exe in oxe oxe-server; do
        link=$prefix/bin/$exe
        if [ -e "$link" ] || [ -L "$link" ]; then
            case "$(readlink "$link" || :)" in "$lib"/v*/"$exe") ;; *) die "refusing to replace $link" ;; esac
        fi
    done
    mkdir -p "$lib"
    tmp=$(mktemp -d "$lib/.install.XXXXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    trap 'exit 1' HUP INT TERM
    release
    if [ "$service:$platform" = yes:darwin ]; then
        install_agents
    elif [ "$service" = yes ]; then
        mkdir -p "$units" "$prefix/share/oxe"
        write_unit > "$tmp/oxe.service"
        replace_file "$tmp/oxe.service" "$unit"
        if [ "$auto_update" = yes ]; then write_updates; fi
        systemctl --user daemon-reload
        if [ "$auto_update" = yes ]; then systemctl --user enable --now oxe-update.timer; fi
        systemctl --user enable oxe.service
        if [ -f "$model" ]; then
            systemctl --user restart oxe.service
            echo "Started oxe.service ($chip, $limit limit, $ctx context). Check systemctl --user status oxe.service"
        else
            echo "Place your GGUF at $model then run systemctl --user start oxe.service"
        fi
    else
        foreground
    fi
    examples
}
main "$@"
