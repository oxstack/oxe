# Snapdragon X Linux FastRPC queue RFC

**Experimental, hardware results pending.** On X1E80100 and X1P42100, test whether
one CDSP service call can handle a burst of dependent requests. The supplied
~62 µs stock figure is a planning reference. The target is **under 10 µs hot
p50** for a verified 112-byte echo. Neither number is a measurement from this
RFC. A stock DSP image with no compatible service cannot run this experiment.

| Component | What to use |
| --- | --- |
| Linux 7.4-rc6 | [driver](https://github.com/torvalds/linux/blob/e1a93c1918306748a44cba93fdb3acc0cbfc2c68/drivers/misc/fastrpc.c), [ABI](https://github.com/torvalds/linux/blob/e1a93c1918306748a44cba93fdb3acc0cbfc2c68/include/uapi/misc/fastrpc.h), [Hamoa CDSP context banks](https://github.com/torvalds/linux/blob/e1a93c1918306748a44cba93fdb3acc0cbfc2c68/arch/arm64/boot/dts/qcom/hamoa.dtsi#L9016-L9041) |
| Driver change | [GPL-2.0 RFC](../../patches/upstream/linux-fastrpc-persistent-queue.patch), provisional ioctl number 14 in group R |
| Client | [C11 benchmark](../../tools/upstream/validate_fastrpc_queue.c) and [build wrapper](../../tools/upstream/validate_fastrpc_queue.sh) |
| Service | [MIT echo methods and wire layout](../../tools/upstream/fastrpc_queue_echo.h). Supply your own admitted dynamic user process, dispatcher, clock and device cache hooks outside this tree. |

## First check the unmodified system

Run from the oxe checkout. The wrapper needs a Linux C compiler, libc with
pthreads, Linux UAPI headers including misc/fastrpc.h and mounted procfs.
It builds in a private temporary directory. No SDK, root access or kernel
changes are needed for the offline test.

```sh
uname -a
tools/upstream/validate_fastrpc_queue.sh --offline
ls -l /dev/fastrpc*
tools/upstream/validate_fastrpc_queue.sh --probe /dev/fastrpc-cdsp
```

Offline runs eight threaded epochs over host shared memory and checks ring
reuse, lengths 1–112, a full ring, malformed descriptors, stale tickets,
expiry and STOP. The wrapper also builds a [mock ioctl test](../../tools/upstream/test_fastrpc_queue.c)
using a Linux memfd and GNU ld or LLD's `--wrap=ioctl`. This exercises the
live client with queue support, both stock fallback paths, corrupt echoes,
missing readiness, an unexpected ticket and a failed RUN. It checks that
the transferred descriptor is closed and the fd count restored after each
case. Mock timings are discarded. These checks exercise only userspace.

Probe uses QUERY only. Exit 0
means the requested check passed. Exit 77 means unavailable, including a
missing node, ENOTTY (unknown ioctl) or EOPNOTSUPP (platform gate). Exit 1
means a failure such as permission denial or corrupt data. Exit 2 means bad
arguments. Use the intended nonsecure CDSP node and normal device access
policy. Check vendor ioctl assignments before probing a downstream driver.

## Apply and build

Use a fresh kernel tree with enough disk space. Save the running kernel
configuration, boot entry, matching DTB, firmware and recovery path. On a
laptop with board-specific patches, first build and boot a control kernel
from the same platform tree. Check that ordinary CDSP jobs and suspend work.
A clean patch application alone says nothing about board support.

```sh
# From oxe, on an arm64 build host
patch=$PWD/patches/upstream/linux-fastrpc-persistent-queue.patch
base=e1a93c1918306748a44cba93fdb3acc0cbfc2c68
git clone --filter=blob:none --no-checkout https://github.com/torvalds/linux.git linux-queue
cd linux-queue
git switch -c test/fastrpc-queue "$base"
git apply --check "$patch" && git am "$patch"
git diff --check HEAD^ HEAD
scripts/checkpatch.pl --no-signoff "$patch"
# Compile-only smoke test. Use a separate output tree for the board build.
make O="$PWD/out-smoke" ARCH=arm64 LLVM=1 defconfig
make O="$PWD/out-smoke" ARCH=arm64 LLVM=1 -j4 W=1 drivers/misc/fastrpc.o
```

For a native board build, start with the exact configuration for that board.
Install the normal kernel build dependencies first. Reduce parallelism on
memory-constrained systems. If procfs lacks config.gz, copy the distro kernel
configuration from its build directory instead.

```sh
out=$PWD/out-board
mkdir -p "$out"
zcat /proc/config.gz > "$out/.config"
scripts/config --file "$out/.config" --module QCOM_FASTRPC \
    --set-str LOCALVERSION "-fastrpc-rfc1" --disable LOCALVERSION_AUTO
make O="$out" olddefconfig
grep -E '^CONFIG_(RPMSG|QCOM_FASTRPC|QCOM_SCM|DMA_SHARED_BUFFER)=' "$out/.config"
# Require CONFIG_QCOM_FASTRPC=m for a loadable driver.
make O="$out" -j4 Image dtbs modules
make O="$out" kernelrelease
modinfo -F vermagic "$out/drivers/misc/fastrpc.ko"
# After a complete build, incremental rebuilds can target just the module.
make O="$out" -j4 drivers/misc/fastrpc.ko
```

Install the **matching set** under a unique kernel release using the board's
normal packaging and signing process. Include modules, Image, the correct
DTB and initramfs or UKI in a separate boot entry. A built-in driver needs
a new kernel image. A module-only rebuild requires the matching compiler,
config, generated headers, symbol versions and signing keys. Never force
a mismatched module into the running kernel. See the [Linux build guide](https://docs.kernel.org/admin-guide/quickly-build-trimmed-linux.html).

### Omarchy and Arch Linux ARM

Identify the installed package and boot mechanism before changing anything.

```sh
uname -m
uname -r
modinfo -n fastrpc
pacman -Qo "$(modinfo -n fastrpc)"
ls /etc/mkinitcpio.d/
findmnt /boot
```

Use the board kernel's PKGBUILD and matching headers. Follow the
[Arch kernel packaging workflow](https://wiki.archlinux.org/title/Kernel/Arch_build_system)
with that package's arm64 sources. Add the patch to source and checksums,
apply it once in prepare() after board patches, give the test package and
kernel release distinct names, and check the resulting config. Build with
`makepkg -s` as a normal user. Inspect package contents with `pacman -Qlp`
before installing the test kernel and headers with `sudo pacman -U` and the
exact package paths. Stop if they would replace the known-good boot files.
Check the package hooks. For mkinitcpio, run `sudo mkinitcpio -p NAME` with
the test preset name if needed. Verify the bootloader entry, DTB, root
arguments and signatures using the board's current boot procedure. Keep the
working entry as default until the test succeeds.

Drain inference jobs and stop their services normally. Allow SIGTERM and
shutdown grace for any remaining clients. Check `sudo fuser -v /dev/fastrpc*`.
Avoid forced termination, live driver removal, CDSP resets and rebinding
while clients hold DMA mappings. Reboot into the test entry. Verify
`uname -r`, `modinfo -F vermagic fastrpc`, `journalctl -k -b` and the CDSP
node. Use `sudo modprobe fastrpc` only if the matching module has not loaded.
Run the probe again. On failure drain clients and boot the previous entry.
Remove the test package only after verifying recovery.

## Queue contract

Mainline already polls the response word for eligible dynamic user process
calls and falls back to completion. Each call still sends RPMsg. This RFC
uses one synchronous RUN on a control thread. The calling process exchanges
tickets with the service on another thread until STOP. Startup, retirement
and any firmware callbacks still cost time.

1. QUERY checks the CDSP domain, existing polling support, nonzero SID and
   coherent DT mapping. CREATE additionally requires successful dynamic
   INIT_CREATE. It allocates one zeroed, page-rounded 16 KiB coherent buffer
   per open file. Version is 1. Unused fields and reserved words are zero.
2. Map the entire rounded length shared, read/write, offset zero. RUN takes
   its base, a dynamic handle above 20 and method 0–31. The kernel checks the
   VMA and file identity, uses only allocation-derived DMA extents and passes
   one writable 16 KiB argument. No descriptor supplies a kernel address,
   mapping offset or command to execute in the kernel.
3. The example uses 64 slots of two 128-byte lines. Each line starts with
   little-endian u32 ticket, version, operation and length, then 112 inline
   bytes. After entering method 2, the service publishes UINT32_MAX in
   slot zero's reply ticket. The producer must acquire this ready signal
   before touching the request lines. If it never arrives, discard the
   epoch. The first completion replaces the signal with ticket 1.
   Use slot (ticket − 1) modulo 64. Write payload and
   metadata before publishing the ticket. Acquire the matching reply before
   reading it or reusing the slot. Never exceed 64 outstanding tickets.
   One producer writes requests and one service writes replies. STOP has
   zero length and must be acknowledged. The service caps the epoch at
   65,536 tickets and must enforce an independent two-second deadline.
4. On arm64 the client uses lock-free aligned word operations and
   outer-shareable barriers. Kernel dma_wmb/dma_rmb order the enclosing
   invocation. Verify direct, concurrent access on both processors. An
   output buffer staged until return cannot work. DSP acquire must refresh
   the incoming line and order reads after the ticket. DSP publish must
   order and make data visible before the ticket, then make that ticket
   visible. On a non-snooping mapping this requires platform cache clean,
   invalidate and completion barriers. Never invalidate a dirty peer-owned
   line. Reject the run if memory attributes, atomic word visibility or
   cache operations are unknown. See the [DMA API](https://docs.kernel.org/core-api/dma-api-howto.html).
5. Stop service access before returning. RUN is single-use. The fallback
   wait has a five-second timeout after polling. A local timeout or EINTR
   leaves the context parked for normal file release and remote retirement.
   A VMA or duplicate fd keeps the file alive. Unmap and close all references.
   On reset discard the epoch and start with a fresh file. A stuck remote
   may retain resources until confirmed shutdown or reset. No firmware
   cancellation guarantee is implied.

## Live echo test

A device node alone cannot supply a dynamic handle. Integrate the two
functions in the header into a service admitted by your board's existing
loader. Do not use an arbitrary handle. Dispatch method 1 (scalars
0x01010100) to echo_bytes with input and output lengths. Dispatch method 2
(0x02000100) to echo_epoch with the actual directly mapped output argument
and the three platform hooks described above. Return zero only on success.
Confirm that firmware allows reading that writable mapping during the call.
Do not redistribute loader images, SDK files or compiled service binaries.

Build once before transferring the file. Use a dedicated launcher that
initializes the dynamic process and opens the service on the **same**
FastRPC file. It must transfer ownership of a descriptor ≥3 and its handle
to the executable, with no competing calls or surviving duplicates.

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -pthread \
  tools/upstream/validate_fastrpc_queue.c -o ./validate-queue
# In the launcher's execution environment, with the initialized fd inherited
./validate-queue --live "$fd" "$handle"
```

For an exec-capable loader, clear FD_CLOEXEC on that file for this exec
only and exec the binary directly. If the loader needs in-process state,
compile the client with `-Dmain=queue_main` into a separate object. Call
`queue_main(4, argv)` with the same four strings from a dedicated test
process after initialization. The client installs signal handlers and
closes the supplied fd. A loader that needs other threads for callbacks
must keep them alive and their fd set stable. The repository supplies
neither a board-specific loader nor a firmware admission mechanism.

Run first on the control kernel and then on the patched kernel. The client
checks byte equality for each request, runs ordinary interrupt and polling
calls where supported, and tries the queue only after a successful query.
It checks duplicate CREATE, unaligned RUN and reserved fields. Each path
warms 64 times and records 4,096 dependent RTTs with CLOCK_MONOTONIC.
Stock includes ioctl and copies. Hot queue time covers request construction
through reply copy. It excludes epoch setup and STOP. Compare p50/p95/p99
and separately measure process wall time, CPU usage, idle power and device
clocks. Keep firmware, CPU affinity, thermals and workload fixed. Compare
batch sizes 1, 8 and 40 separately. Dividing batch time by count gives
throughput cost, not dependent RTT.

**Reject** any mismatch, stale completion, hang, regression for ordinary
clients or persistent resource growth. Repeat with fresh sessions and
record fd counts, kernel logs, available CMA and DMA-BUF diagnostics before
and after quiescence. The client checks /proc/self/fd against its starting
count, accounting for the transferred fd. Coherent allocations may be
absent from DMA-BUF listings. Trace allocation/free pairs on a debug
kernel and check IOMMU faults and session availability. Exercise interrupted
waits, close with a surviving VMA, queue saturation, suspend/resume, service
timeout and controlled subsystem restart on a recoverable test machine.
Run unmodified clients concurrently and compare their outputs and latency
to control. These hardware checks remain open.

## Companion work

**DMA-BUF and Turnip.** Keep the queue private to CDSP control. For bulk
GPU/CDSP data use a separate linear nonsecure allocation. Query Vulkan
external-buffer compatibility, dedicated allocation, alignment and memory
type bits. Duplicate fds for independent ownership. Turnip uses
[DRM PRIME import](https://github.com/mirror/mesa/blob/e24dc5bd1e7fe6101bdc866fb16a15a8fcae1aae/src/freedreno/vulkan/tu_knl_drm_msm.cc#L1001).
Use FastRPC MEM_MAP once on the session and verify admissible scatter/gather
ranges independently. Never exchange IOVAs. Test DSP → GPU → DSP checksums
and measure bounce copies and wall time against explicit copies. Transfer
Vulkan queue-family ownership and use proper access masks. Bracket CPU
access with DMA_BUF_IOCTL_SYNC and wait for execution dependencies separately.
See [DMA-BUF synchronization](https://docs.kernel.org/driver-api/dma-buf.html).
A follow-up could import a sync_file dependency and return a completion
fence for bounded batches, holding mappings until completion, propagating
reset errors and waiting outside reservation locks. Bridge via supported
temporary binary semaphores. Keep long-running workers off implicit fences.

[Turnip properties](https://github.com/mirror/mesa/blob/e24dc5bd1e7fe6101bdc866fb16a15a8fcae1aae/src/freedreno/vulkan/tu_device.cc#L1036-L1057)
derive subgroup bounds from threadsize_base and optional doubling.
Query supported compute sizes and operations at runtime. Packed unsigned
and mixed 4×8 acceleration depend on has_dp2acc. Signed packed acceleration
is reported false. The [X1-45 and X1-85 table](https://github.com/mirror/mesa/blob/e24dc5bd1e7fe6101bdc866fb16a15a8fcae1aae/src/freedreno/common/freedreno_devices.py#L999-L1081)
does not establish signed DP4A throughput. Compare ir3 paired DP2ACC with
a mixed dot using XOR 0x80808080 on signed activations and subtracting
128 times the weight sum once per group. Restrict this to non-saturating
arithmetic with defined overflow. Check −128, tails, CTS, emitted ISA,
spills, occupancy and end-to-end time before changing advertised features.

**SCMI MEMLAT.** The [Hamoa RFC](https://lists.openwall.net/linux-kernel/2026/07/24/467)
describes a 4 ms CPUCP sample and 2 ms devfreq observation. Check the
actual firmware, DT and driver first. Faster statistics reads alone cannot
accelerate votes. Trace configured sample interval, votes and achieved
bandwidth across idle gaps for CPU, GPU, DSP and mixed bursts. Only with
firmware acknowledgement compare 4/2/1 ms periods, preserve defaults on
rejection and restore on resume. Bound any bandwidth request to a job and
expire on cancel, timeout or completion. Reject energy/token or desktop
latency regressions. Keep boot policy unchanged during the queue comparison.

## Submit for review

Rebase onto the maintainer's requested tree, check ioctl numbering and
explain why existing MEM_MAP plus a service does not suffice. Include a
reproducible service contract, control results, power data, teardown tests,
regressions and limitations. Split independent lifetime changes for review.
Follow [kernel submission guidance](https://docs.kernel.org/process/submitting-patches.html).
The draft omits legal sign-off. Review provenance and add your own
Signed-off-by only if you can certify the Developer Certificate of Origin.

```sh
# In the kernel checkout, after review and sign-off
git format-patch -1 --subject-prefix="RFC PATCH" --base=HEAD^ -o /tmp/queue-mail
scripts/checkpatch.pl /tmp/queue-mail/*.patch
scripts/get_maintainer.pl /tmp/queue-mail/*.patch
git send-email --dry-run --to=linux-arm-msm@vger.kernel.org \
  --cc=linux-kernel@vger.kernel.org --cc=dri-devel@lists.freedesktop.org \
  --cc-cmd='scripts/get_maintainer.pl --nogit --norolestats' /tmp/queue-mail/*.patch
```

Check the recipient list, inline plain-text formatting and evidence before
sending. Remove the dry-run flag only when ready to submit. Send Mesa work
separately through Mesa's review process.
