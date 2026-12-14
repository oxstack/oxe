#!/bin/bash
set -euo pipefail
uname -srmp
grep -m1 '^Features' /proc/cpuinfo
for cpu in /sys/devices/system/cpu/cpu[0-9]*; do
    echo "$cpu $(cat "$cpu/regs/identification/midr_el1") $(cat "$cpu/cpu_capacity")"
done
for index in /sys/devices/system/cpu/cpu7/cache/index*; do
    cat "$index"/{type,size,shared_cpu_list}
done
header="/usr/lib/modules/$(uname -r)/build/arch/arm64/include/uapi/asm/hwcap.h"
if [[ -r $header ]]; then grep -i apple "$header" || true; fi
python3 - <<'PY'
import struct
with open('/proc/self/auxv', 'rb') as aux:
    for key, value in struct.iter_unpack('QQ', aux.read()):
        if key in (16, 26, 29):
            print('auxv', key, hex(value))
PY
vulkaninfo | grep -Ei 'subgroupSize |supportedOperations|arithmetic|shaderFloat16|shaderInt8|maxComputeShared|queueFlags|queueCount|cooperative_matrix|deviceName|driverInfo|apiVersion|storageBuffer(8|16)BitAccess'
