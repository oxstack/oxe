#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Opt-in, 100% reversible performance tuner for Snapdragon X Linux hosts
# (e.g., Lenovo IdeaCentre Mini, Yoga Slim 7x, Arch Linux / Omarchy).
#
# Usage:
#   tools/snapdragon-perf-tune.sh --status    Inspect GPU/DDR/LLCC/CPU/CMA/THP state (read-only, no root)
#   sudo tools/snapdragon-perf-tune.sh --apply   Enable Adreno performance governor & CPU boost (saves state)
#   sudo tools/snapdragon-perf-tune.sh --revert  Restore saved governor & CPU boost (or safe defaults)
#   tools/snapdragon-perf-tune.sh --print-persistent   Print desktop tmpfiles.d settings (higher battery drain)
#   tools/snapdragon-perf-tune.sh --help      Show this help message
#
# Notes:
#   - Previous settings are saved to /run/oxe-snapdragon-tune.state on first --apply
#     (never overwritten by repeated --apply runs) and removed on --revert.
#   - Bootloader / kernel cmdline files are NEVER modified automatically; if cma= is
#     missing or undersized, exact non-destructive manual steps are printed instead.
set -euo pipefail

STATE_FILE="/run/oxe-snapdragon-tune.state"
DEFAULT_GPU_DEVFREQ="/sys/class/devfreq/3d00000.gpu"
CPUFREQ_ROOT="/sys/devices/system/cpu/cpufreq"
CMA_LOW_FREE_KB=65536
CMA_RECOMMENDED_TOTAL_KB=262144

MODE=""

usage() {
  sed -n '3,17p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --print-persistent) MODE="persistent"; shift ;;
    --status) MODE="status"; shift ;;
    --apply)  MODE="apply"; shift ;;
    --revert) MODE="revert"; shift ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1 (try --help)" >&2
      exit 2
      ;;
  esac
done

if [ -z "$MODE" ]; then
  usage >&2
  exit 2
fi

read_sys() {
  local path="$1"
  if [ -r "$path" ]; then
    tr -d '\r' < "$path" | tr '\n' ' ' | sed 's/[[:space:]]*$//'
  fi
}

hz_to_mhz() {
  local hz="${1:-}"
  if [[ "$hz" =~ ^[0-9]+$ ]]; then
    echo $(( hz / 1000000 ))
  else
    echo "?"
  fi
}

khz_to_mhz() {
  local khz="${1:-}"
  if [[ "$khz" =~ ^[0-9]+$ ]]; then
    echo $(( khz / 1000 ))
  else
    echo "?"
  fi
}

find_gpu_devfreq() {
  if [ -d "$DEFAULT_GPU_DEVFREQ" ]; then
    echo "$DEFAULT_GPU_DEVFREQ"
    return
  fi
  local d
  for d in /sys/class/devfreq/*gpu*; do
    if [ -d "$d" ]; then
      echo "$d"
      return
    fi
  done
}

parse_meminfo_kb() {
  local key="$1"
  if [ -r /proc/meminfo ]; then
    awk -v k="${key}:" '$1 == k { print $2; exit }' /proc/meminfo
  fi
}

extract_cmdline_cma() {
  if [ -r /proc/cmdline ]; then
    local tok
    local -a args
    read -ra args < /proc/cmdline
    for tok in "${args[@]}"; do
      case "$tok" in
        cma=*)
          echo "$tok"
          return
          ;;
      esac
    done
  fi
}

print_cma_instructions() {
  local cur_cma="$1"
  local cma_total_kb="$2"
  echo
  echo "ACTION REQUIRED (manual, non-destructive — bootloader is NEVER modified automatically):"
  if [ -n "$cur_cma" ]; then
    echo "  Current kernel cmdline has '${cur_cma}' (CmaTotal=${cma_total_kb:-?} kB)."
  else
    echo "  Kernel cmdline has no 'cma=' parameter (defaulting to CmaTotal=${cma_total_kb:-?} kB)."
  fi
  echo "  Add 'cma=512M' to your Linux kernel cmdline and reboot to keep Hexagon HMX/FastRPC"
  echo "  allocations healthy under desktop memory pressure:"
  echo
  if [ -f /etc/kernel/cmdline ]; then
    echo "  Detected /etc/kernel/cmdline (Arch Linux UKI / mkinitcpio / Omarchy):"
    echo "    1. Back up:   sudo cp /etc/kernel/cmdline /etc/kernel/cmdline.bak"
    echo "    2. Append 'cma=512M' to the single line in /etc/kernel/cmdline"
    echo "    3. Rebuild:   sudo mkinitcpio -P   (or 'sudo limine-mkinitcpio' if using Limine)"
    echo "    4. Reboot:    sudo reboot"
  elif [ -f /etc/default/limine ]; then
    echo "  Detected /etc/default/limine (Limine):"
    echo "    1. Back up:   sudo cp /etc/default/limine /etc/default/limine.bak"
    echo "    2. Append 'cma=512M' to KERNEL_CMDLINE[default] in /etc/default/limine"
    echo "    3. Rebuild:   sudo limine-update"
    echo "    4. Reboot:    sudo reboot"
  elif [ -d /boot/loader/entries ]; then
    echo "  Detected /boot/loader/entries (systemd-boot):"
    echo "    1. Edit your active entry in /boot/loader/entries/*.conf"
    echo "    2. Append 'cma=512M' to the 'options' line"
    echo "    3. Reboot:    sudo reboot"
  elif [ -f /etc/default/grub ]; then
    echo "  Detected /etc/default/grub (GRUB):"
    echo "    1. Back up:   sudo cp /etc/default/grub /etc/default/grub.bak"
    echo "    2. Append 'cma=512M' to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub"
    echo "    3. Rebuild:   sudo grub-mkconfig -o /boot/grub/grub.cfg"
    echo "    4. Reboot:    sudo reboot"
  else
    echo "  Add 'cma=512M' to your bootloader kernel parameters, regenerate boot entries, and reboot."
  fi
}

cmd_status() {
  local bottlenecks=()
  local gpu_dir
  gpu_dir="$(find_gpu_devfreq || true)"

  echo "=== Snapdragon X Performance Status ($(hostname), Linux $(uname -r)) ==="
  if [ -f "$STATE_FILE" ]; then
    echo "Tuner state : ACTIVE (saved state in $STATE_FILE)"
  else
    echo "Tuner state : default (no $STATE_FILE)"
  fi

  echo
  echo "[Adreno GPU devfreq]"
  if [ -n "$gpu_dir" ]; then
    local gov cur max min cur_mhz max_mhz min_mhz
    gov="$(read_sys "$gpu_dir/governor")"
    cur="$(read_sys "$gpu_dir/cur_freq")"
    max="$(read_sys "$gpu_dir/max_freq")"
    min="$(read_sys "$gpu_dir/min_freq")"
    cur_mhz="$(hz_to_mhz "$cur")"
    max_mhz="$(hz_to_mhz "$max")"
    min_mhz="$(hz_to_mhz "$min")"
    echo "  device    : $gpu_dir"
    echo "  governor  : ${gov:-unknown}"
    echo "  freq      : ${cur_mhz} MHz (min ${min_mhz} MHz / max ${max_mhz} MHz)"
    if [ "${gov:-}" != "performance" ] && [[ "$cur_mhz" =~ ^[0-9]+$ ]] && [[ "$max_mhz" =~ ^[0-9]+$ ]] && [ "$cur_mhz" -lt "$max_mhz" ]; then
      echo "  [!] BOTTLENECK: Adreno GPU at ${cur_mhz} MHz / ${max_mhz} MHz (governor=${gov:-unknown})"
      bottlenecks+=("Adreno GPU stuck at ${cur_mhz} MHz / ${max_mhz} MHz (governor=${gov:-unknown}; Vulkan prefill throttled)")
    fi
  else
    echo "  not found (/sys/class/devfreq/3d00000.gpu missing)"
  fi

  echo
  echo "[DDR / LLCC devfreq]"
  local dev_name dev_path
  for dev_name in ddr llcc ddr-qos; do
    dev_path="/sys/class/devfreq/$dev_name"
    if [ -d "$dev_path" ]; then
      local gov cur max
      gov="$(read_sys "$dev_path/governor")"
      cur="$(read_sys "$dev_path/cur_freq")"
      max="$(read_sys "$dev_path/max_freq")"
      if [ "$dev_name" = "ddr-qos" ]; then
        printf "  %-9s : cur=%s / max=%s (governor=%s)\n" "$dev_name" "${cur:-?}" "${max:-?}" "${gov:-?}"
      else
        printf "  %-9s : %s MHz / %s MHz (governor=%s)\n" "$dev_name" "$(hz_to_mhz "$cur")" "$(hz_to_mhz "$max")" "${gov:-?}"
      fi
    fi
  done

  echo
  echo "[CPU cpufreq]"
  local boost_low=0
  if [ -r "$CPUFREQ_ROOT/boost" ]; then
    local gboost
    gboost="$(read_sys "$CPUFREQ_ROOT/boost")"
    echo "  global boost : ${gboost:-unknown}"
    if [ "${gboost:-}" = "0" ]; then
      boost_low=1
    fi
  fi
  local pol
  for pol in "$CPUFREQ_ROOT"/policy*; do
    [ -d "$pol" ] || continue
    local pname cpus gov cur max pboost
    pname="$(basename "$pol")"
    cpus="$(read_sys "$pol/affected_cpus")"
    gov="$(read_sys "$pol/scaling_governor")"
    cur="$(khz_to_mhz "$(read_sys "$pol/scaling_cur_freq")")"
    max="$(khz_to_mhz "$(read_sys "$pol/cpuinfo_max_freq")")"
    pboost="$(read_sys "$pol/boost")"
    if [ -n "$pboost" ]; then
      printf "  %-9s : cpus=[%s] governor=%s freq=%s/%s MHz boost=%s\n" \
        "$pname" "${cpus:-?}" "${gov:-?}" "$cur" "$max" "$pboost"
      if [ "$pboost" = "0" ]; then
        boost_low=1
      fi
    else
      printf "  %-9s : cpus=[%s] governor=%s freq=%s/%s MHz\n" \
        "$pname" "${cpus:-?}" "${gov:-?}" "$cur" "$max"
    fi
  done
  if [ "$boost_low" -eq 1 ]; then
    echo "  [!] BOTTLENECK: CPU boost=0 (boost frequencies disabled)"
    bottlenecks+=("CPU cpufreq boost=0 (boost clocks disabled)")
  fi

  echo
  echo "[Linux CMA & Kernel Cmdline]"
  local cma_total cma_free cma_arg
  cma_total="$(parse_meminfo_kb CmaTotal || true)"
  cma_free="$(parse_meminfo_kb CmaFree || true)"
  cma_arg="$(extract_cmdline_cma || true)"
  if [ -n "$cma_total" ] && [ -n "$cma_free" ]; then
    echo "  CmaTotal  : ${cma_total} kB ($(( cma_total / 1024 )) MiB)"
    echo "  CmaFree   : ${cma_free} kB ($(( cma_free / 1024 )) MiB)"
    if [ "$cma_free" -lt "$CMA_LOW_FREE_KB" ]; then
      echo "  [!] BOTTLENECK: CmaFree=${cma_free} kB (< 64 MiB); Hexagon NPU FastRPC mmap will fail with ENOMEM"
      bottlenecks+=("CmaFree=${cma_free} kB / ${cma_total} kB (Hexagon NPU FastRPC pool exhausted; add cma=512M)")
    fi
  else
    echo "  CMA       : not reported in /proc/meminfo"
  fi
  if [ -n "$cma_arg" ]; then
    echo "  cmdline   : ${cma_arg}"
    if [[ "$cma_total" =~ ^[0-9]+$ ]] && [ "$cma_total" -lt "$CMA_RECOMMENDED_TOTAL_KB" ]; then
      echo "  [!] BOTTLENECK: ${cma_arg} gives < 256 MiB CMA; recommend cma=512M"
      bottlenecks+=("kernel cmdline ${cma_arg} reserves < 256 MiB CMA (recommend cma=512M)")
    fi
  else
    echo "  cmdline   : (no cma= parameter set)"
    bottlenecks+=("no cma= kernel cmdline parameter (add cma=512M and reboot for Hexagon NPU headroom)")
  fi

  echo
  echo "[Transparent Huge Pages (THP)]"
  local thp_en thp_def
  thp_en="$(read_sys /sys/kernel/mm/transparent_hugepage/enabled)"
  thp_def="$(read_sys /sys/kernel/mm/transparent_hugepage/defrag)"
  echo "  enabled   : ${thp_en:-unavailable}"
  if [ -n "$thp_def" ]; then
    echo "  defrag    : ${thp_def}"
  fi
  if [[ "${thp_en:-}" == *"[never]"* ]]; then
    echo "  [!] BOTTLENECK: THP disabled ([never]); madvise/always recommended for OXE weight/KV arenas"
    bottlenecks+=("THP is [never] (madvise or always recommended)")
  fi

  echo
  echo "[Summary]"
  if [ "${#bottlenecks[@]}" -eq 0 ]; then
    echo "  OK: No active Snapdragon X performance bottlenecks detected."
  else
    echo "  Detected ${#bottlenecks[@]} active bottleneck(s):"
    local b
    for b in "${bottlenecks[@]}"; do
      echo "    - $b"
    done
    echo "  Run 'sudo $0 --apply' to tune Adreno GPU governor and CPU boost (100% reversible via --revert)."
  fi
}

require_root() {
  if [ "${EUID:-$(id -u)}" -ne 0 ]; then
    echo "ERROR: --${MODE} requires root privileges (run with sudo)." >&2
    exit 1
  fi
}

cmd_apply() {
  require_root
  local gpu_dir
  gpu_dir="$(find_gpu_devfreq || true)"

  # Save original state only once so repeated --apply runs never clobber pre-tune values.
  if [ ! -f "$STATE_FILE" ]; then
    local tmp_state
    tmp_state="$(mktemp "${STATE_FILE}.XXXXXX")"
    {
      echo "# Saved by snapdragon-perf-tune.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ)"
      if [ -n "$gpu_dir" ] && [ -r "$gpu_dir/governor" ]; then
        echo "GPU_DEVFREQ_DIR=$gpu_dir"
        echo "GPU_GOVERNOR=$(read_sys "$gpu_dir/governor")"
      fi
      if [ -r "$CPUFREQ_ROOT/boost" ]; then
        echo "CPU_GLOBAL_BOOST=$(read_sys "$CPUFREQ_ROOT/boost")"
      fi
      local pol
      for pol in "$CPUFREQ_ROOT"/policy*; do
        [ -d "$pol" ] || continue
        if [ -r "$pol/boost" ]; then
          echo "CPU_POLICY_BOOST_$(basename "$pol")=$(read_sys "$pol/boost")"
        fi
      done
    } > "$tmp_state"
    chmod 0644 "$tmp_state"
    mv "$tmp_state" "$STATE_FILE"
    echo "Saved previous tuning state to $STATE_FILE"
  else
    echo "Keeping existing pre-tune state in $STATE_FILE (already tuned)"
  fi

  if [ -n "$gpu_dir" ] && [ -w "$gpu_dir/governor" ]; then
    local prev_gov avail_govs new_cur max_f
    prev_gov="$(read_sys "$gpu_dir/governor")"
    avail_govs="$(read_sys "$gpu_dir/available_governors")"
    if [[ " $avail_govs " == *" performance "* ]]; then
      echo performance > "$gpu_dir/governor"
      new_cur="$(hz_to_mhz "$(read_sys "$gpu_dir/cur_freq")")"
      max_f="$(hz_to_mhz "$(read_sys "$gpu_dir/max_freq")")"
      echo "Adreno GPU ($gpu_dir): governor ${prev_gov} -> performance (cur=${new_cur} MHz / max=${max_f} MHz)"
    else
      echo "WARNING: 'performance' governor not in available_governors (${avail_govs}) for $gpu_dir" >&2
    fi
  else
    echo "WARNING: Adreno GPU devfreq governor not found or not writable ($gpu_dir)" >&2
  fi

  local boost_applied=0
  if [ -w "$CPUFREQ_ROOT/boost" ]; then
    local prev_boost
    prev_boost="$(read_sys "$CPUFREQ_ROOT/boost")"
    echo 1 > "$CPUFREQ_ROOT/boost"
    echo "CPU cpufreq global boost: ${prev_boost} -> $(read_sys "$CPUFREQ_ROOT/boost")"
    boost_applied=1
  fi
  local pol
  for pol in "$CPUFREQ_ROOT"/policy*; do
    [ -d "$pol" ] || continue
    if [ -w "$pol/boost" ]; then
      local cur_pb
      cur_pb="$(read_sys "$pol/boost")"
      if [ "$cur_pb" != "1" ]; then
        if ! error="$(LC_ALL=C printf '1\n' 2>&1 > "$pol/boost")"; then
          if [[ "$error" == *"Invalid argument"* ]]; then
            echo "${pol##*/} has no hardware boost OPP, skipped"
            continue
          fi
          echo "$error" >&2
          return 1
        fi
        echo "CPU cpufreq $(basename "$pol") boost: ${cur_pb} -> $(read_sys "$pol/boost")"
      fi
      boost_applied=1
    fi
  done
  if [ "$boost_applied" -eq 0 ]; then
    echo "WARNING: CPU cpufreq boost knob not found under $CPUFREQ_ROOT" >&2
  fi

  local cma_arg cma_total
  cma_arg="$(extract_cmdline_cma || true)"
  cma_total="$(parse_meminfo_kb CmaTotal || true)"
  if [ -z "$cma_arg" ] || { [[ "$cma_total" =~ ^[0-9]+$ ]] && [ "$cma_total" -lt "$CMA_RECOMMENDED_TOTAL_KB" ]; }; then
    print_cma_instructions "$cma_arg" "$cma_total"
  else
    echo "CMA kernel cmdline: OK (${cma_arg}, CmaTotal=${cma_total:-?} kB)"
  fi

  echo
  echo "Applied live tuning. Run 'sudo $0 --revert' to restore previous settings."
}

cmd_revert() {
  require_root
  local gpu_dir=""
  local saved_gpu_gov="simple_ondemand"
  local saved_global_boost="0"
  local -A saved_policy_boost=()
  local had_state=0

  if [ -f "$STATE_FILE" ]; then
    had_state=1
    local key val
    while IFS='=' read -r key val; do
      [[ -z "$key" || "$key" == \#* ]] && continue
      case "$key" in
        GPU_DEVFREQ_DIR)   gpu_dir="$val" ;;
        GPU_GOVERNOR)      saved_gpu_gov="$val" ;;
        CPU_GLOBAL_BOOST)  saved_global_boost="$val" ;;
        CPU_POLICY_BOOST_*)
          saved_policy_boost["${key#CPU_POLICY_BOOST_}"]="$val"
          ;;
      esac
    done < "$STATE_FILE"
    echo "Restoring settings saved in $STATE_FILE"
  else
    echo "No $STATE_FILE found; restoring defaults (GPU governor=simple_ondemand, CPU boost=0)"
  fi

  if [ -z "$gpu_dir" ]; then
    gpu_dir="$(find_gpu_devfreq || true)"
  fi

  if [ -n "$gpu_dir" ] && [ -w "$gpu_dir/governor" ]; then
    local prev_gov new_cur
    prev_gov="$(read_sys "$gpu_dir/governor")"
    echo "$saved_gpu_gov" > "$gpu_dir/governor"
    new_cur="$(hz_to_mhz "$(read_sys "$gpu_dir/cur_freq")")"
    echo "Adreno GPU ($gpu_dir): governor ${prev_gov} -> ${saved_gpu_gov} (cur=${new_cur} MHz)"
  else
    echo "WARNING: Adreno GPU devfreq governor not found or not writable ($gpu_dir)" >&2
  fi

  if [ -w "$CPUFREQ_ROOT/boost" ]; then
    local prev_boost
    prev_boost="$(read_sys "$CPUFREQ_ROOT/boost")"
    echo "$saved_global_boost" > "$CPUFREQ_ROOT/boost"
    echo "CPU cpufreq global boost: ${prev_boost} -> $(read_sys "$CPUFREQ_ROOT/boost")"
  fi
  local pol
  for pol in "$CPUFREQ_ROOT"/policy*; do
    [ -d "$pol" ] || continue
    if [ -w "$pol/boost" ]; then
      local pname target cur_pb
      pname="$(basename "$pol")"
      target="${saved_policy_boost[$pname]:-$saved_global_boost}"
      cur_pb="$(read_sys "$pol/boost")"
      if [ "$cur_pb" != "$target" ]; then
        echo "$target" > "$pol/boost"
        echo "CPU cpufreq ${pname} boost: ${cur_pb} -> $(read_sys "$pol/boost")"
      fi
    fi
  done

  if [ "$had_state" -eq 1 ]; then
    rm -f "$STATE_FILE"
    echo "Removed $STATE_FILE"
  fi
}

case "$MODE" in
  persistent)
    echo '# /etc/tmpfiles.d/oxe-snapdragon-perf.conf'
    echo '# Plugged-in desktops only. Higher power draw reduces laptop battery life.'
    gpu="$(find_gpu_devfreq || true)"
    echo "w ${gpu:-$DEFAULT_GPU_DEVFREQ}/governor - - - - performance"
    echo "w $CPUFREQ_ROOT/boost - - - - 1"
    ;;
  status) cmd_status ;;
  apply)  cmd_apply ;;
  revert) cmd_revert ;;
esac
