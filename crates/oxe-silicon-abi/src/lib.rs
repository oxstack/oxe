//! ABI v1. Each ring belongs to one generation. Drop both endpoints before reset.
pub mod engine;
use std::{
    cell::UnsafeCell,
    sync::atomic::{
        AtomicI32, AtomicU32,
        Ordering::{Acquire, Relaxed, Release},
    },
};
pub const CLEAN: u64 = u64::MAX;
pub const CAPACITY: usize = 256;
pub const VERSION: u32 = 1;
pub const STRICT: u32 = 0;
pub const FAST: u32 = 1;
pub const TURBO: u32 = 2;
pub const CANCELLED: i32 = 1;
pub const INVALID: i32 = -1;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OxeBackendIdentity {
    pub backend: u64,
    pub kv_layout: u64,
    pub arithmetic: u64,
}
impl OxeBackendIdentity {
    /// Upper bound for strict reuse or persistence, in tokens.
    pub fn reusable(self, wanted: Self, len: u64, fast_taint_pos: u64) -> u64 {
        if self == wanted {
            len.min(fast_taint_pos)
        } else {
            0
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OxeSiliconCaps {
    pub identity: OxeBackendIdentity,
    pub version: u32,
    pub max_burst: u32,
    pub features: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OxeBurstRequest {
    pub identity: OxeBackendIdentity,
    pub start_pos: u64,
    pub fast_taint_pos: u64,
    pub count: u32,
    pub mode: u32,
}
#[repr(C)]
#[derive(Default, Debug)]
pub struct OxeBurstStats {
    pub fast_taint_pos: u64,
    pub emitted: u32,
    pub silent_fallbacks: u32,
}
#[repr(C)]
#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub struct OxeToken {
    pub token_id: u32,
    pub logprob: f32,
    pub taint_flags: u32,
    pub step_us: u32,
}
#[repr(C, align(128))]
pub struct OxeBurstRing {
    write_idx: AtomicU32,
    pad0: [u32; 31],
    read_idx: AtomicU32,
    pad1: [u32; 31],
    stop_flag: AtomicU32,
    error_code: AtomicI32,
    pad2: [u32; 30],
    entries: [UnsafeCell<OxeToken>; CAPACITY],
}
const _: () = {
    use std::mem::*;
    assert!(size_of::<OxeBurstRing>() == 4480 && align_of::<OxeBurstRing>() == 128);
    assert!(offset_of!(OxeBurstRing, entries) == 384);
    assert!(
        size_of::<OxeBurstRequest>() == 48
            && size_of::<OxeBurstStats>() == 16
            && size_of::<OxeSiliconCaps>() == 40
    );
};
// SAFETY: private storage, unique endpoints, slots transferred by release/acquire.
unsafe impl Sync for OxeBurstRing {}
pub struct Producer<'a>(&'a OxeBurstRing);
pub struct Consumer<'a>(&'a OxeBurstRing);
impl Default for OxeBurstRing {
    fn default() -> Self {
        Self {
            write_idx: 0.into(),
            read_idx: 0.into(),
            stop_flag: 0.into(),
            error_code: 0.into(),
            pad0: [0; 31],
            pad1: [0; 31],
            pad2: [0; 30],
            entries: std::array::from_fn(|_| UnsafeCell::default()),
        }
    }
}
impl OxeBurstRing {
    pub fn split(&mut self) -> (Producer<'_>, Consumer<'_>) {
        (Producer(self), Consumer(self))
    }
}
impl Drop for Consumer<'_> {
    fn drop(&mut self) {
        self.cancel()
    }
}
impl Consumer<'_> {
    pub fn cancel(&self) {
        self.0.stop_flag.store(1, Release)
    }
    pub fn error(&self) -> i32 {
        self.0.error_code.load(Acquire)
    }
    pub fn pop(&mut self) -> Option<OxeToken> {
        let r = self.0;
        let i = r.read_idx.load(Relaxed);
        if i == r.write_idx.load(Acquire) {
            return None;
        }
        // SAFETY: writer has published this slot and cannot reuse until release below.
        let token = unsafe { *r.entries[i as usize % CAPACITY].get() };
        r.read_idx.store(i.wrapping_add(1), Release);
        Some(token)
    }
}
extern "C" {
    /// Provided by the linked native backend.
    ///
    /// # Safety
    /// Pass a live, exclusive backend context, matching request, unique
    /// producer pointer and writable stats. No pointer may outlive the call.
    pub fn oxe_silicon_step_burst(
        engine: *mut std::ffi::c_void,
        request: *const OxeBurstRequest,
        ring: *mut OxeBurstRing,
        stats: *mut OxeBurstStats,
    ) -> i32;
    fn oxe_reference_step_burst(
        c: *const OxeSiliconCaps,
        q: *const OxeBurstRequest,
        r: *mut OxeBurstRing,
        s: *mut OxeBurstStats,
    ) -> i32;
}
impl Producer<'_> {
    /// Valid only for a synchronous ABI call respecting the SPSC contract.
    pub fn as_ptr(&mut self) -> *mut OxeBurstRing {
        std::ptr::from_ref(self.0).cast_mut()
    }
    pub fn reference(&mut self, c: &OxeSiliconCaps, q: &OxeBurstRequest) -> (i32, OxeBurstStats) {
        let mut s = OxeBurstStats::default();
        // SAFETY: exclusive producer, live arguments, C only writes shared atomics
        // and producer-owned UnsafeCell slots. No pointers escape the call.
        let rc = unsafe { oxe_reference_step_burst(c, q, self.as_ptr(), &mut s) };
        (rc, s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ID: OxeBackendIdentity = OxeBackendIdentity {
        backend: 1,
        kv_layout: 2,
        arithmetic: 3,
    };
    const CAPS: OxeSiliconCaps = OxeSiliconCaps {
        identity: ID,
        version: VERSION,
        max_burst: 64,
        features: 0,
    };
    const Q: OxeBurstRequest = OxeBurstRequest {
        identity: ID,
        start_pos: 0,
        fast_taint_pos: CLEAN,
        count: 64,
        mode: 0,
    };
    #[test]
    fn stress() {
        const N: u32 = 2_097_152;
        let mut ring = OxeBurstRing {
            write_idx: (u32::MAX - 126).into(),
            read_idx: (u32::MAX - 126).into(),
            ..Default::default()
        };
        let (mut p, mut c) = ring.split();
        std::thread::scope(|scope| {
            let writer = scope.spawn(move || {
                for i in (0..N).step_by(64) {
                    let (rc, s) = p.reference(
                        &CAPS,
                        &OxeBurstRequest {
                            start_pos: i.into(),
                            ..Q
                        },
                    );
                    assert_eq!(
                        (rc, s.emitted, s.silent_fallbacks, s.fast_taint_pos),
                        (0, 64, 0, CLEAN)
                    );
                }
            });
            for i in 0..N {
                loop {
                    if let Some(t) = c.pop() {
                        if t != (OxeToken {
                            token_id: i,
                            logprob: -((i % 256) as f32),
                            taint_flags: 0,
                            step_us: 1,
                        }) {
                            c.cancel();
                            panic!("corrupt token {i}")
                        }
                        break;
                    }
                    if writer.is_finished() {
                        assert!(c.0.write_idx.load(Acquire) != c.0.read_idx.load(Relaxed));
                    }
                    std::hint::spin_loop()
                }
            }
            writer.join().unwrap();
            assert!(c.pop().is_none());
        })
    }
    #[test]
    fn cancel_full() {
        let mut r = OxeBurstRing::default();
        let (mut p, c) = r.split();
        for _ in 0..4 {
            assert_eq!(p.reference(&CAPS, &Q).0, 0);
        }
        std::thread::scope(|scope| {
            let w = scope.spawn(move || p.reference(&CAPS, &Q));
            c.cancel();
            let (rc, s) = w.join().unwrap();
            assert_eq!((rc, s.emitted), (1, 0))
        })
    }
    #[test]
    fn disconnect_and_prior_taint() {
        let mut r = OxeBurstRing::default();
        let (mut p, c) = r.split();
        let q = OxeBurstRequest {
            start_pos: 200,
            fast_taint_pos: 100,
            mode: TURBO,
            ..Q
        };
        let (rc, s) = p.reference(&CAPS, &q);
        assert_eq!((rc, s.fast_taint_pos, s.silent_fallbacks), (0, 100, 0));
        drop(c);
        assert_eq!(p.reference(&CAPS, &q).0, CANCELLED);
    }
    #[test]
    fn isolation() {
        let mut r = OxeBurstRing::default();
        let (mut p, mut c) = r.split();
        let q = OxeBurstRequest {
            start_pos: 17,
            mode: 1,
            count: 16,
            ..Q
        };
        let (rc, s) = p.reference(&CAPS, &q);
        assert_eq!(
            (rc, s.fast_taint_pos, c.pop().unwrap().taint_flags),
            (0, 17, 1)
        );
        assert_eq!(ID.reusable(ID, 33, 17), 17);
        for id in [
            OxeBackendIdentity { backend: 0, ..ID },
            OxeBackendIdentity { kv_layout: 0, ..ID },
            OxeBackendIdentity {
                arithmetic: 0,
                ..ID
            },
        ] {
            assert_eq!(ID.reusable(id, 33, CLEAN), 0);
            assert_eq!(
                p.reference(&CAPS, &OxeBurstRequest { identity: id, ..Q }).0,
                -1
            );
        }
        for bad in [
            OxeBurstRequest {
                start_pos: 18,
                fast_taint_pos: 17,
                ..Q
            },
            OxeBurstRequest {
                start_pos: CLEAN,
                ..Q
            },
            OxeBurstRequest { count: 65, ..Q },
        ] {
            assert_eq!(p.reference(&CAPS, &bad).0, -1);
            assert_eq!(c.error(), -1)
        }
    }
}
