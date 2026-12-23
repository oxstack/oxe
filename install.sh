#!/bin/sh
# curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh
# Keep all side effects behind the final call so a truncated pipe cannot install.
set -eu

die() { printf 'oxe: %s\n' "$*" >&2; exit 1; }
usage() {
    echo 'Usage: sh install.sh [--channel stable|dev] [--check | --dry-run] [--prefix DIR] [--model FILE.gguf | --with-model auto|qwen4|minicpm5|nanbeige] [--model-dir DIR] [--no-service] [--no-auto-update]'
    echo '  --channel overrides OXE_CHANNEL (default stable) and saves the choice for updates.'
    echo '  --check probes hardware only. --dry-run prints the plan without network or writes.'
    echo '  This tarball installer requires GitHub CLI (gh attestation verify).'
    echo '  Defaults to ~/.local and ~/.local/share/oxe/model.gguf. Weights are opt-in.'
    echo '  32 GiB: --with-model qwen4 downloads Qwen4-35B-A3B UD-Q4_K_S.'
    echo '  16 GiB: use --model with a local Qwen4-35B-A3B Q3_K_XXS GGUF.'
    echo '  Text uses the lossless base alias. Image models default to :fast.'
    echo '  --with-model overrides OXE_WITH_MODEL. auto selects by RAM (8/15/30 GiB).'
    echo '  --model-dir overrides OXE_MODEL_DIR (default ${XDG_DATA_HOME:-$HOME/.local/share}/oxe/models).'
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
    if [ "$kb" -ge 31457280 ]; then
        recommended=qwen4
    elif [ "$kb" -ge 15728640 ]; then
        recommended=minicpm5
    elif [ "$kb" -ge 8388608 ]; then
        recommended=nanbeige
        echo 'oxe: choose Nanbeige4.3-3B. Allow 16 GiB+ for 15B or Qwen4 Q3_K_XXS and 32 GiB+ for UD-Q4_K_S.' >&2
    else
        die 'requires at least 8 GiB RAM'
    fi
    # Linux MemTotal excludes reserved memory. Preserve existing service budgets.
    if [ "$kb" -ge 29360128 ]; then
        tier=32; limit=28G; ctx=65536
    elif [ "$kb" -ge 15728640 ] || { [ "$platform" = linux ] && [ "$kb" -ge 12582912 ]; }; then
        tier=16; limit=13G; ctx=16384; ubatch=2048
    else
        tier=8; limit=6G; ctx=4096; ubatch=512
    fi
    if [ "$tier" = 16 ] && [ "$platform" = linux ]; then
        echo '16 GiB option: --model /path/to/Qwen4-35B-A3B-Q3_K_XXS.gguf. Full residency needs headroom (up to 14.24 GiB measured peak, 0 B swap). The 13G service may stream experts.'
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

# Pin the Hugging Face LFS SHA-256 values even though resolve/main can move.
weight() {
    file=$model_dir/${2##*/}
    case "$action" in
        paths)
            # Qwen4 has two target shards. Only the other presets end in a drafter.
            if [ -z "$model" ]; then model=$file; elif [ "$preset" != qwen4 ]; then draft=$file; fi ;;
        links) echo "  $2" ;;
        plan) echo "Download $2 -> $file" ;;
        install)
            partial=$file.part
            for path in "$file" "$partial"; do
                if [ -L "$path" ] || { [ -e "$path" ] && [ ! -f "$path" ]; }; then
                    die "expected a regular file at $path"
                fi
            done
            source=$file
            if [ ! -f "$file" ]; then
                echo "Downloading $file"
                curl -q -fL -C - --proto '=https' --retry 3 --connect-timeout 15 \
                    --progress-bar -o "$partial" "$2" || die "download interrupted, rerun to resume $partial"
                source=$partial
            fi
            echo "Verifying $source"
            checksum=$(sha256sum < "$source")
            [ "${checksum%% *}" = "$1" ] || die "SHA-256 mismatch, move aside $source and retry"
            if [ "$source" = "$partial" ]; then replace_file "$partial" "$file"; fi
            ;;
    esac
}

# weight SHA256 URL BYTES. The Rust CLI reads these calls at build time.
weights() {
    action=$1
    case "$preset" in
        qwen4)
            weight abc32169ddeeec56f2a246a9372d2456ffe03073b5ef0fd901a9f38fe77f3080 \
                https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf 22655508576
            weight 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 \
                https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf 11520258240
            ;;
        minicpm5)
            weight 658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523 \
                https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf 9115883936
            weight 13841d58795d722acfe260b30f8ef2bcd7dfa83709309287d399bb7ecd46df9e \
                https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/resolve/main/MiniCPM5-15B-A2.5B-DSpark.gguf 862445472
            ;;
        nanbeige)
            weight 5d89fb9600b8ffa82a5291f13b5f1f7f6a3ff38d1c6158668621fbbff4bfca1c \
                https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q6_K.gguf 3722832480
            weight f6973fb3f00262bf5af11c53a8883038ceecdef25dcd275970edb272fdd00b85 \
                https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/resolve/main/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf 513918176
            ;;
    esac
}

next_step() {
    if [ -z "$with_model" ]; then
        echo "Next step: download your recommended model ($recommended)"
        echo '  curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh -s -- --with-model auto'
        echo '  Local copy: sh install.sh --with-model auto'
        echo '  Rolling build: sh install.sh --channel dev --with-model auto'
        echo 'Or download these files into one directory and run oxe models add on the first file:'
        weights links
    fi
}

verify_service() {
    attempts=0
    until curl -q -fs --noproxy '*' --max-time 2 -o /dev/null http://127.0.0.1:8090/health; do
        attempts=$((attempts + 1))
        [ "$attempts" -lt 120 ] || die 'service did not become healthy on port 8090, check the service logs'
        sleep 1
    done
    if [ "$platform" = linux ]; then
        systemctl --user is-active --quiet oxe.service || die 'oxe.service is inactive'
    else
        launchctl print "$domain/eu.oxstack.oxe" | grep -q 'state = running' || die 'oxe LaunchAgent is inactive'
    fi
    # A raw inference server can pass /health without the local control routes.
    "$prefix/bin/oxe" status --endpoint http://127.0.0.1:8090 --json >/dev/null ||
        die 'the local model manager did not respond, check oxe serve --allow-empty'
    echo "Check the local service with oxe status"
    echo "oxe is healthy at http://127.0.0.1:8090"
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
    case ${XDG_CONFIG_HOME:-} in /*) config=$XDG_CONFIG_HOME ;; *) config=$HOME/.config ;; esac
    [ ! -L "$config" ] && [ ! -L "$config/oxe" ] && [ ! -L "$config/oxe/update-channel" ] || die 'refusing symlink in update channel path'
    mkdir -p "$config/oxe"
    choice=$(mktemp "$config/oxe/.update-channel.XXXXXXXX")
    printf '%s\n' "$channel" > "$choice"
    replace_file "$choice" "$config/oxe/update-channel"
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

[Service]
${pager:+Environment=$pager}
ExecStart=:$(unit_arg "$prefix/bin/oxe") serve --allow-empty --listen 127.0.0.1:8090
MemoryMax=$limit
MemorySwapMax=0
LimitMEMLOCK=infinity
TimeoutStopSec=15
SendSIGKILL=no
NoNewPrivileges=true

[Install]
WantedBy=default.target
UNIT
}

# Escape substitutions in the double-quoted foreground command.
shell_escape() {
    printf '%s' "$1" | sed 's/[\\`"$]/\\&/g'
}

register_model() {
    set -- models add "$model" --id "$alias" --ctx "$ctx" --oxe-npu-prefill "$npu"
    if [ -n "$draft" ]; then set -- "$@" --draft-model "$draft"; fi
    if [ "$mode" = --dry-run ]; then
        printf 'Would run "%s/bin/oxe"' "$(shell_escape "$prefix")"
        for arg do printf ' "%s"' "$(shell_escape "$arg")"; done
        echo
    else
        "$prefix/bin/oxe" "$@"
    fi
}

foreground() {
    printf 'Run %s"%s/bin/oxe-server" --model "%s"%s %s\n' "${pager:+$pager }" "$(shell_escape "$prefix")" "$(shell_escape "$model")" "${draft:+ --draft-model \"$(shell_escape "$draft")\"}" "$args"
}

examples() {
    echo 'One model at a time | Exact (strict lossless decoding)'
    printf "curl -fsS http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"%s\",\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":64}'\n" "$alias"
}

check_managed() {
    if [ -e "$1" ] || [ -L "$1" ]; then
        if [ -L "$1" ] || ! grep -Fqx "$2" "$1"; then
            if [ "$1" = "$unit" ] && [ ! -L "$1" ] && grep -Fqx '# Managed by OXE Arcade' "$1"; then return; fi
            if [ "$1" = "$agents/eu.oxstack.oxe.plist" ] && [ ! -L "$1" ] && grep -Fqx '<!-- Managed by OXE Arcade -->' "$1"; then return; fi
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
    # Retire the previous Arcade label before registering the shared router.
    old=$agents/eu.oxstack.oxe.serve.plist
    if [ -f "$old" ] && [ ! -L "$old" ] && grep -Fqx '<!-- Managed by OXE Arcade -->' "$old"; then
        if launchctl print "$domain/eu.oxstack.oxe.serve" >/dev/null 2>&1; then
            launchctl bootout "$domain/eu.oxstack.oxe.serve"
        fi
        backup=$(mktemp "$old.disabled.XXXXXXXX")
        mv "$old" "$backup"
    fi
    load_agent eu.oxstack.oxe "$prefix/bin/oxe" serve --allow-empty --listen 127.0.0.1:8090
    if [ "$auto_update" = yes ]; then
        load_agent eu.oxstack.oxe.update "$prefix/bin/oxe" update --if-idle
    elif [ -f "$agents/eu.oxstack.oxe.update.plist" ] && [ ! -L "$agents/eu.oxstack.oxe.update.plist" ] &&
        grep -Fqx '<!-- Managed by oxe install.sh -->' "$agents/eu.oxstack.oxe.update.plist"; then
        target=$domain/eu.oxstack.oxe.update
        launchctl disable "$target"
        if launchctl print "$target" >/dev/null 2>&1; then launchctl bootout "$target"; fi
    fi
}


main() {
    prefix=$HOME/.local
    model=
    draft=
    with_model=${OXE_WITH_MODEL:-}
    model_dir=${OXE_MODELS_DIR:-${OXE_MODEL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/oxe/models}}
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
            --with-model)
                with_model=${2:-}
                [ -n "$with_model" ] || { usage >&2; die '--with-model requires a preset'; }
                shift ;;
            --model-dir)
                model_dir=${2:-}
                [ -n "$model_dir" ] || die '--model-dir requires a path'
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
    case "$with_model" in
        '') ;;
        auto|qwen4|minicpm5|nanbeige) [ -z "$model" ] || die 'choose --model or --with-model' ;;
        *) usage >&2; die 'expected --with-model auto, qwen4, minicpm5 or nanbeige' ;;
    esac
    probe
    if [ "$mode" = --check ]; then return; fi
    case "$prefix" in /*) ;; *) prefix=$PWD/$prefix ;; esac
    preset=$with_model
    case "$preset" in auto|'') preset=$recommended ;; esac
    if [ "$preset" = qwen4 ] && { [ -n "$with_model" ] || [ -z "$model" ]; }; then
        echo 'Qwen4 needs ~32 GiB disk for two shards with built-in blk.40 MTP + SAM. No companion required.'
    fi
    if [ -n "$with_model" ]; then
        case "$model_dir" in /*) ;; *) model_dir=$PWD/$model_dir ;; esac
        model_dir=${model_dir%/}/$preset
        weights paths
    elif [ -z "$model" ]; then
        model=$prefix/share/oxe/model.gguf
    elif [ "$mode" = install ]; then
        [ -f "$model" ] && [ -r "$model" ] || die "cannot read $model"
    fi
    case "$model" in /*) ;; *) model=$PWD/$model ;; esac
    case "$prefix$model" in *[[:cntrl:]]*) die 'control character in path' ;; esac
    alias=${model##*/}
    alias=$(printf '%s' "${alias%.gguf}" | LC_ALL=C tr -c 'a-zA-Z0-9._-' '_')
    [ -n "$alias" ] || die 'empty model name'
    if [ -n "$with_model" ]; then alias=$preset; fi
    pager=
    if [ "$tier" = 32 ]; then
        case "$(printf '%s' "$alias" | tr '[:upper:]' '[:lower:]')" in
            *qwen4*) ctx=262144; pager=OXE_QWEN4_NVME_KV=auto ;;
            *minicpm5*) ctx=131072 ;;
        esac
    fi
    args="--alias $alias --host 127.0.0.1 --port 8090 --ctx-size $ctx --ubatch-size $ubatch --oxe-npu-prefill $npu"
    lib=$prefix/lib/oxe
    units=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
    unit=$units/oxe.service
    agents=$HOME/Library/LaunchAgents
    logs=$HOME/Library/Logs
    if [ "$mode" = --dry-run ]; then
        printf 'Would verify and install latest %s release into %s and %s/bin\n' "$channel" "$lib" "$prefix"
        if [ -n "$with_model" ]; then weights plan; fi
        if [ -n "$with_model" ] || { [ "$service" = yes ] && [ -f "$model" ]; }; then register_model; fi
        if [ "$service" = no ]; then foreground
        elif [ "$platform" = linux ]; then write_unit
        else write_agent eu.oxstack.oxe "$prefix/bin/oxe" serve --allow-empty --listen 127.0.0.1:8090
        fi
        if [ "$service:$auto_update" = yes:yes ]; then echo 'Schedule oxe update --if-idle every six hours'; fi
        examples
        next_step
        return
    fi
    if ! command -v gh >/dev/null; then
        if [ "$platform" = darwin ]; then
            die "For Apple Silicon, download the signed, Apple-notarized OXE Arcade DMG from
https://github.com/oxstack/oxe/releases/latest and drag OXE Arcade to Applications.
Settings includes Install 'oxe' in Terminal and signed in-app updates. No gh or Homebrew required.
For the terminal-only tarball installer, install GitHub CLI (gh) to verify release provenance."
        fi
        die 'requires GitHub CLI (gh) to verify release provenance attestation'
    fi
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
        check_managed "$agents/eu.oxstack.oxe.plist" '<!-- Managed by oxe install.sh -->'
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
    if [ -n "$with_model" ]; then
        mkdir -p "$model_dir"
        weights install
    fi
    if [ -n "$with_model" ] || { [ "$service" = yes ] && [ -f "$model" ]; }; then
        register_model
    fi
    if [ "$service:$platform" = yes:darwin ]; then
        install_agents
    elif [ "$service" = yes ]; then
        mkdir -p "$units" "$prefix/share/oxe"
        write_unit > "$tmp/oxe.service"
        replace_file "$tmp/oxe.service" "$unit"
        if [ "$auto_update" = yes ]; then write_updates; fi
        systemctl --user daemon-reload
        if [ "$auto_update" = yes ]; then
            systemctl --user enable --now oxe-update.timer
        elif [ -f "$units/oxe-update.timer" ] && [ ! -L "$units/oxe-update.timer" ] &&
            grep -Fqx '# Managed by oxe install.sh' "$units/oxe-update.timer"; then
            systemctl --user disable --now oxe-update.timer
        fi
        systemctl --user enable oxe.service
        systemctl --user restart oxe.service
        echo "Started oxe.service on 127.0.0.1:8090 ($chip, $limit limit)"
    else
        foreground
    fi
    if [ "$service" = yes ]; then verify_service; fi
    examples
    next_step
}
main "$@"
