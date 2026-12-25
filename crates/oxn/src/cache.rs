//! ARM64 data cache maintenance helpers for non-coherent cached FastRPC (`rpcmem`) buffers.
//!
//! Reads the architectural minimum data cache line size from `CTR_EL0.DminLine` once per process
//! on AArch64 Linux and issues `dc cvac` (clean CPU -> DMA) or `dc civac` (clean+invalidate
//! DMA -> CPU) across every cache line overlapping `[ptr, ptr + len)`, followed by `dsb sy`.
//! On all other targets these operations are no-ops.

/// Decode `CTR_EL0.DminLine` (bits `[19:16]`) into the minimum data cache line size in bytes.
#[inline]
pub const fn line_stride_from_ctr(ctr_el0: u64) -> usize {
    let dmin_line = ((ctr_el0 >> 16) & 0xf) as u32;
    4usize << dmin_line
}

/// Compute `(lead_bytes, total_bytes)` needed to cover `[addr, addr + len)` in `line`-byte
/// cache-line steps starting at `addr - lead_bytes`. Returns `None` for zero-length or
/// address-wrapping ranges.
#[inline]
pub const fn sync_offsets(addr: usize, len: usize, line: usize) -> Option<(usize, usize)> {
    debug_assert!(line.is_power_of_two());
    if len == 0 || addr.checked_add(len).is_none() {
        return None;
    }
    let lead = addr & (line - 1);
    match lead.checked_add(len) {
        Some(total) => Some((lead, total)),
        None => None,
    }
}

/// Runtime AArch64 data cache line stride from `CTR_EL0.DminLine` (defaults to 64 on other targets).
#[inline]
pub fn dcache_line_bytes() -> usize {
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        static LINE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *LINE.get_or_init(|| {
            let ctr: u64;
            // SAFETY: reading `CTR_EL0` is unprivileged and side-effect free on AArch64 Linux.
            unsafe {
                std::arch::asm!(
                    "mrs {}, ctr_el0",
                    out(reg) ctr,
                    options(nomem, nostack, preserves_flags)
                );
            }
            line_stride_from_ctr(ctr)
        })
    }
    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    {
        64
    }
}

/// Issue a full system data synchronization barrier (`dsb sy`) on AArch64 Linux.
///
/// # Safety
/// Safe to execute on any AArch64 Linux user thread; marked `unsafe` to pair with the
/// raw-pointer `*_nodsb` maintenance functions.
#[inline]
pub unsafe fn dcache_dsb() {
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        std::arch::asm!("dsb sy", options(nostack));
    }
}

/// Clean CPU-written cached `rpcmem` to Point of Coherency (`dc cvac`, CPU -> DMA) without
/// issuing `dsb sy`. Call [`dcache_dsb`] before publishing the buffer to the device.
///
/// # Safety
/// If `len > 0` and `!ptr.is_null()`, `[ptr, ptr + len)` must point to mapped, readable memory.
#[inline]
pub unsafe fn dcache_clean_nodsb(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        let line = dcache_line_bytes();
        let addr = ptr.addr();
        if let Some((_, total)) = sync_offsets(addr, len, line) {
            let base = addr & !(line - 1);
            let mut off = 0usize;
            while off < total {
                std::arch::asm!(
                    "dc cvac, {}",
                    in(reg) base.wrapping_add(off),
                    options(nostack)
                );
                off = match off.checked_add(line) {
                    Some(next) => next,
                    None => break,
                };
            }
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    let _ = (ptr, len);
}

/// Clean+invalidate cached `rpcmem` (`dc civac`, DMA -> CPU) without issuing `dsb sy`.
/// Call [`dcache_dsb`] before reading device outputs from `[ptr, ptr + len)`.
///
/// # Safety
/// If `len > 0` and `!ptr.is_null()`, `[ptr, ptr + len)` must point to mapped, writable memory.
#[inline]
pub unsafe fn dcache_clean_invalidate_nodsb(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        let line = dcache_line_bytes();
        let addr = ptr.addr();
        if let Some((_, total)) = sync_offsets(addr, len, line) {
            let base = addr & !(line - 1);
            let mut off = 0usize;
            while off < total {
                std::arch::asm!(
                    "dc civac, {}",
                    in(reg) base.wrapping_add(off),
                    options(nostack)
                );
                off = match off.checked_add(line) {
                    Some(next) => next,
                    None => break,
                };
            }
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    let _ = (ptr, len);
}

/// Clean CPU-written cached `rpcmem` to Point of Coherency (`dc cvac; dsb sy`, CPU -> DMA).
///
/// # Safety
/// If `len > 0` and `!ptr.is_null()`, `[ptr, ptr + len)` must point to mapped, readable memory.
#[inline]
pub unsafe fn dcache_clean(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    dcache_clean_nodsb(ptr, len);
    dcache_dsb();
}

/// Clean+invalidate cached `rpcmem` (`dc civac; dsb sy`, DMA -> CPU) before CPU reads of
/// device-written outputs (or after zeroing an in/out accumulation buffer).
///
/// # Safety
/// If `len > 0` and `!ptr.is_null()`, `[ptr, ptr + len)` must point to mapped, writable memory.
#[inline]
pub unsafe fn dcache_clean_invalidate(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    dcache_clean_invalidate_nodsb(ptr, len);
    dcache_dsb();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctr_dmin_line_decoding() {
        assert_eq!(line_stride_from_ctr(0 << 16), 4);
        assert_eq!(line_stride_from_ctr(3 << 16), 32);
        assert_eq!(line_stride_from_ctr(4 << 16), 64);
        assert_eq!(line_stride_from_ctr(5 << 16), 128);
        assert!(dcache_line_bytes().is_power_of_two());
    }

    #[test]
    fn sync_offsets_alignment_zero_length_and_tails() {
        assert_eq!(sync_offsets(0x1000, 0, 64), None);
        assert_eq!(sync_offsets(0x1003, 0, 64), None);
        // Exact single line.
        assert_eq!(sync_offsets(0x1000, 64, 64), Some((0, 64)));
        // Aligned start with 1-byte trailing tail crosses into second line.
        let (lead, total) = sync_offsets(0x1000, 65, 64).unwrap();
        assert_eq!((lead, total), (0, 65));
        assert_eq!((0..total).step_by(64).collect::<Vec<_>>(), vec![0, 64]);
        // Unaligned start on 128B line with trailing tail spans two 128B lines.
        let (lead, total) = sync_offsets(0x1040, 100, 128).unwrap();
        assert_eq!((lead, total), (64, 164));
        assert_eq!((0..total).step_by(128).collect::<Vec<_>>(), vec![0, 128]);
        // Overflow guard returns None.
        assert_eq!(sync_offsets(0x103f, usize::MAX, 64), None);
        assert_eq!(sync_offsets(usize::MAX - 10, 32, 64), None);
    }

    #[test]
    fn dcache_helpers_handle_zero_length_null_and_unaligned_buffers() {
        let mut buf = vec![0x5au8; 300];
        // SAFETY: null/zero-length are no-ops; `buf` is valid writable heap memory.
        unsafe {
            dcache_clean(std::ptr::null(), 0);
            dcache_clean(std::ptr::null(), 64);
            dcache_clean_invalidate(std::ptr::null(), 0);
            dcache_clean_invalidate(std::ptr::null(), 64);
            dcache_clean(buf.as_ptr(), 0);
            dcache_clean_invalidate(buf.as_mut_ptr(), 0);
            dcache_clean(buf.as_ptr().add(13), 199);
            dcache_clean_invalidate(buf.as_mut_ptr().add(13), 199);
        }
        assert!(buf.iter().all(|&b| b == 0x5a));
    }
}
