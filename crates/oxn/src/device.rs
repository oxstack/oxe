//! Device backend (feature `device`): the oxn skel on the DSP, through the C host library
//! `npu/oxn/host/oxn_host.c`. Opening a device session is refused unless OXN_ATTENDED=1.

use crate::{
    shared_memory::{MemoryPool, RawMemory, SharedMemory},
    weight_imports::WeightImports,
    ImportedWeight,
};
use std::ffi::{c_char, c_int, c_void};
use std::os::fd::{AsFd, AsRawFd};
use std::sync::Mutex;

use crate::{
    AttnParams, Backend, BatchArgs, Buf, DsaParams, GemmArgs, GemmStats, GemmW8a8Args, HcChainArgs,
    MoeFfnArgs, VtcmDraftCrcStats, VtcmDraftKvStats, VtcmDraftLoadStats, VtcmDraftStepStats,
    OP_ATTN, OP_BATCH, OP_DSA, OP_GEMM_W8A8, OP_NEMO_GDP, OP_NEMO_MXFP4_MOE, OP_VTCM_DRAFT,
    VDRAFT_F_CHECK_CRC, VDRAFT_SUB_CRC, VDRAFT_SUB_LOAD, VDRAFT_SUB_RESET_KV, VDRAFT_SUB_REWIND_KV,
    VDRAFT_SUB_STEP,
};

#[repr(C)]
struct Opaque {
    _p: [u8; 0],
}
#[repr(C)]
struct MemoryPoolOpaque {
    _p: [u8; 0],
}
#[repr(C)]
struct MemoryOpaque {
    _p: [u8; 0],
}

/// Mirrors `struct oxn_rsp` in npu/oxn/common/oxn_proto.h (64 bytes). The host library checks
/// status and magic itself, so the Rust side only reads `v`.
#[repr(C)]
#[allow(dead_code)]
struct OxnRsp {
    status: i32,
    op: u32,
    v: [u32; 12],
    magic: u32,
    pad: u32,
}
const _: () = assert!(std::mem::size_of::<OxnRsp>() == 64);

const OP_GEMM: u32 = 6;
const GV_STEPS: usize = 5;
const GV_QTIMER_US: usize = 4;
const GV_ROWBLK: usize = 6;
const GV_COLBLK: usize = 7;
/// v[11] (OXN_V_DETAIL) on GEMM success: low 32 bits of the W8 expansion cycles
const GV_DEQ: usize = 11;
const GEMM_NARGS: usize = 13;
const ERR_LEN: usize = 512;

extern "C" {
    fn oxn_native_reference_sample(
        w: *const u8,
        nw: usize,
        x: *const u16,
        nx: usize,
        kind: u32,
        t: u32,
        k: u32,
        o: u32,
        experts: u32,
        e: u32,
        m: u32,
        n: u32,
        out: *mut f64,
    ) -> c_int;
    fn oxn_host_prefill(h: *mut Opaque, active: c_int);
    fn oxn_host_stream_ready(h: *const Opaque, session: c_int) -> c_int;
    fn oxn_host_stream_submit(
        h: *mut Opaque,
        session: c_int,
        op: u32,
        a: *const u32,
        na: c_int,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_stream_poll(
        h: *mut Opaque,
        session: c_int,
        rsp: *mut OxnRsp,
        wall_s: *mut f64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_stream_wait(
        h: *mut Opaque,
        session: c_int,
        rsp: *mut OxnRsp,
        wall_s: *mut f64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_open(
        out: *mut *mut Opaque,
        n_sessions: c_int,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_invoke_count(h: *const Opaque) -> u64;
    fn oxn_host_sessions(h: *const Opaque) -> c_int;
    fn oxn_host_vtcm_bytes(h: *const Opaque) -> u32;
    fn oxn_host_alloc_map(
        h: *mut Opaque,
        session: c_int,
        bytes: usize,
        slot: *mut u32,
        ptr: *mut *mut c_void,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_alloc_commands(
        h: *mut Opaque,
        session: c_int,
        bytes: usize,
        slot: *mut u32,
        ptr: *mut *mut c_void,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_cap_info(
        h: *mut Opaque,
        session: c_int,
        info: *mut crate::OxnCapInfo,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_unmap_keep(
        h: *mut Opaque,
        session: c_int,
        slot: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_remap(
        h: *mut Opaque,
        session: c_int,
        slot: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_cmd(
        h: *mut Opaque,
        session: c_int,
        op: u32,
        a: *const u32,
        na: c_int,
        rsp: *mut OxnRsp,
        wall_s: *mut f64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_set_resmode(
        h: *mut Opaque,
        session: c_int,
        mode: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_free_last(
        h: *mut Opaque,
        session: c_int,
        slot: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_failed(h: *const Opaque) -> c_int;
    fn oxn_host_close_device(h: *mut Opaque, held: c_int, imports: c_int) -> c_int;
    fn oxn_host_window_bytes(h: *const Opaque, session: c_int) -> usize;
    fn oxn_host_set_window_limit(
        h: *mut Opaque,
        bytes: usize,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_window_admit(
        h: *const Opaque,
        session: c_int,
        bytes: usize,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_import_weight(
        h: *mut Opaque,
        session: c_int,
        fd: c_int,
        ptr: *mut c_void,
        bytes: usize,
        slot: *mut u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_host_release_weight(
        h: *mut Opaque,
        session: c_int,
        slot: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_memory_pool_open(
        out: *mut *mut MemoryPoolOpaque,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_memory_pool_close(pool: *mut MemoryPoolOpaque);
    fn oxn_memory_alloc(
        pool: *mut MemoryPoolOpaque,
        bytes: usize,
        out: *mut *mut MemoryOpaque,
        ptr: *mut *mut c_void,
        fd: *mut c_int,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn oxn_memory_free(mem: *mut MemoryOpaque);
}

/// Pure host sample oracle; no DSP interaction. Bounds are checked again in C.
#[expect(clippy::too_many_arguments)]
pub fn native_reference_sample(
    w: &[u8],
    x: &[u16],
    kind: u32,
    t: u32,
    k: u32,
    o: u32,
    experts: u32,
    e: u32,
    m: u32,
    n: u32,
) -> Result<f64, String> {
    let mut value = 0.;
    let rc = unsafe {
        oxn_native_reference_sample(
            w.as_ptr(),
            w.len(),
            x.as_ptr(),
            x.len(),
            kind,
            t,
            k,
            o,
            experts,
            e,
            m,
            n,
            &mut value,
        )
    };
    if rc != 0 || !value.is_finite() {
        Err("invalid native host reference sample".into())
    } else {
        Ok(value)
    }
}

#[cfg(test)]
mod native_reference_tests {
    use super::*;
    #[test]
    fn host_oracle_bounds_and_zero_weights_without_device() {
        let x = vec![0x3c00u16; 32 * 512];
        for (kind, bytes) in [(3, 880 * 4 * 2), (4, 1152 * 4 * 2)] {
            let w = vec![0u8; bytes];
            assert_eq!(
                native_reference_sample(&w, &x, kind, 32, 512, 32, 1, 0, 31, 31).unwrap(),
                0.
            );
            assert!(
                native_reference_sample(&w[..bytes - 1], &x, kind, 32, 512, 32, 1, 0, 31, 31)
                    .is_err()
            );
            assert!(native_reference_sample(
                &w,
                &x[..x.len() - 1],
                kind,
                32,
                512,
                32,
                1,
                0,
                31,
                31
            )
            .is_err());
            assert!(native_reference_sample(&w, &x, kind, 32, 512, 32, 1, 1, 31, 31).is_err());
            assert!(native_reference_sample(&w, &x, kind, 32, u32::MAX, 32, 1, 0, 31, 31).is_err());
        }
    }
}

pub(crate) struct CpuMemoryPool {
    h: Mutex<*mut MemoryPoolOpaque>,
}
// SAFETY: all allocator callbacks serialized by h; buffers retain this runtime.
unsafe impl Send for CpuMemoryPool {}
unsafe impl Sync for CpuMemoryPool {}
impl CpuMemoryPool {
    pub fn open() -> Result<Self, String> {
        let mut h = std::ptr::null_mut();
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe { oxn_memory_pool_open(&mut h, err.as_mut_ptr(), ERR_LEN) };
        if rc != 0 || h.is_null() {
            return Err(err_text(&err));
        }
        Ok(Self { h: Mutex::new(h) })
    }
}
unsafe impl MemoryPool for CpuMemoryPool {
    fn allocate(&self, bytes: usize) -> Result<RawMemory, String> {
        let h = self.h.lock().map_err(|_| "CPU allocation mutex poisoned")?;
        let mut m = std::ptr::null_mut();
        let mut p = std::ptr::null_mut();
        let mut fd = -1;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_memory_alloc(
                *h,
                bytes,
                &mut m,
                &mut p,
                &mut fd,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(err_text(&err));
        }
        Ok(RawMemory {
            ptr: p.cast(),
            len: bytes,
            fd,
            token: m as usize,
        })
    }
    unsafe fn release(&self, raw: &RawMemory) {
        let _h = self.h.lock().unwrap_or_else(|e| e.into_inner());
        oxn_memory_free(raw.token as *mut MemoryOpaque);
    }
}
impl Drop for CpuMemoryPool {
    fn drop(&mut self) {
        let h = self.h.get_mut().unwrap_or_else(|e| e.into_inner());
        unsafe { oxn_memory_pool_close(*h) };
        *h = std::ptr::null_mut();
    }
}

// c_char is signed on x86_64 and unsigned on aarch64. Preserve the raw bytes on both.
#[allow(clippy::unnecessary_cast)]
fn err_text(err: &[c_char; ERR_LEN]) -> String {
    let buf = err.map(|c| c as u8);
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

// One device per process. Health readers never open a session or issue an RPC.
static LIVE_CAPS: Mutex<Option<u32>> = Mutex::new(None);

/// INFO mask for the currently open skeleton. A reported zero is distinct from unknown.
pub fn live_caps() -> Option<u32> {
    *LIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner())
}

/// An open oxn device object: 1..8 FastRPC sessions on the DSP. One per process (the C library enforces it).
pub struct Device {
    h: *mut Opaque,
    caps: Option<u32>,
    vae_band_v1: bool,
    vae_resblock: bool,
    vae_graph: bool,
    last_batch_vtcm: Option<u32>,
    imports: WeightImports,
    import_failed: bool,
    /// Multi-session PD currently holding `OXN_RES_HOLD` (released cleanly on drop).
    held_session: Option<usize>,
}

// A non-owning ticket used only while linear's session and lifetime gates
// are held. No reference to Device crosses the mutex boundary.
pub(crate) struct NanoCall(*mut Opaque, usize);

impl NanoCall {
    /// SAFETY: keep the host live and this session exclusive through return.
    pub(crate) unsafe fn invoke(self, p: &crate::NemoMxfp4Args) -> Result<GemmStats, String> {
        Device::nano_rpc(self.0, self.1, p)
    }
}

// The session is only moved between threads, never used from two at once.
unsafe impl Send for Device {}

impl Device {
    /// Opens `n_sessions` (1..=8) FastRPC sessions. One session holds the HMX unit (resource mode HOLD);
    /// several take turns on it (resource mode PEROP).
    pub fn open(n_sessions: usize) -> Result<Device, String> {
        if !(1..=8).contains(&n_sessions) {
            return Err(format!(
                "device: {n_sessions} sessions requested, need 1..=8"
            ));
        }
        for name in ["ADSP_LIBRARY_PATH", "DSP_LIBRARY_PATH"] {
            if std::env::var_os(name).is_some_and(|v| crate::suspect_library_path(v.as_ref())) {
                eprintln!("oxn WARNING: {name} looks colon-separated. FastRPC expects ';' separators, e.g. {name}='/custom/dsp;/usr/lib/dsp'. An older system skeleton may load instead.");
            }
        }
        let mut h: *mut Opaque = std::ptr::null_mut();
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe { oxn_host_open(&mut h, n_sessions as c_int, err.as_mut_ptr(), ERR_LEN) };
        if rc != 0 || h.is_null() {
            let text = err_text(&err);
            return Err(format!("oxn_host_open rc {rc}: {text}"));
        }
        let mut dev = Device {
            h,
            caps: None,
            vae_band_v1: false,
            vae_resblock: false,
            vae_graph: false,
            last_batch_vtcm: None,
            imports: WeightImports::new(),
            import_failed: false,
            held_session: None,
        };
        // Best-effort explicit HMX high-corner clock vote (`OXN_OP_HMXCLK(1)`) on each opened
        // session. `op_hmxclk` reports firmware support/rejection as data in `rsp.v[0]` and
        // never fails the RPC, so older firmwares without a separate HMX clock rail stay safe.
        for session in 0..n_sessions {
            let _ = dev.set_hmxclk(session, true);
        }
        let caps = dev.query_info_caps();
        if dev.caps.is_some() {
            eprintln!(
                "oxn: Hexagon v73 skeleton caps={caps:#010x} w4a8={} dsa={} vtcm_draft={} batch={}",
                caps & crate::CAP_GEMM_W4A8 != 0,
                caps & crate::CAP_DSA != 0,
                caps & crate::CAP_VTCM_DRAFT != 0,
                caps & crate::CAP_BATCH != 0,
            );
        } else {
            eprintln!("oxn WARNING: Hexagon v73 skeleton INFO failed, capabilities unknown");
        }
        Ok(dev)
    }

    /// Unmap a buffer from this DSP session without freeing its CPU allocation.
    pub fn unmap_keep(&mut self, b: Buf) -> Result<(), String> {
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_unmap_keep(
                self.h,
                b.session as c_int,
                b.slot,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(err_text(&err))
        }
    }

    /// Re-import an existing allocation. Its CPU pointer stays unchanged; no copy.
    pub fn remap(&mut self, b: Buf) -> Result<(), String> {
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_remap(
                self.h,
                b.session as c_int,
                b.slot,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(err_text(&err))
        }
    }

    /// True once any call on this session has failed (the session refuses further device calls).
    pub fn failed(&self) -> bool {
        self.import_failed || self.h.is_null() || unsafe { oxn_host_failed(self.h) != 0 }
    }

    /// W2b per-PD VA budget, independent of the CPU allocation budget. Legacy
    /// default is unchanged. Admission errors make NO device call, not sticky.
    pub fn set_window_limit(&mut self, bytes: usize) -> Result<(), String> {
        let mut err = [0 as c_char; ERR_LEN];
        if unsafe { oxn_host_set_window_limit(self.h, bytes, err.as_mut_ptr(), ERR_LEN) } != 0 {
            return Err(err_text(&err));
        }
        Ok(())
    }
    pub fn window_bytes(&self, session: usize) -> Result<usize, String> {
        if session >= self.sessions() {
            return Err("window session out of range".into());
        }
        let n = unsafe { oxn_host_window_bytes(self.h, session as c_int) };
        if n == usize::MAX {
            return Err("invalid window accounting".into());
        }
        Ok(n)
    }
    fn admit_window(&self, session: usize, bytes: usize) -> Result<(), String> {
        if session >= self.sessions() {
            return Err("window session out of range".into());
        }
        let mut err = [0 as c_char; ERR_LEN];
        if unsafe {
            oxn_host_window_admit(self.h, session as c_int, bytes, err.as_mut_ptr(), ERR_LEN)
        } != 0
        {
            return Err(err_text(&err));
        }
        Ok(())
    }

    /// Bounded native expert pricing batch, all experts in one projection RPC.
    /// Inputs and outputs are expert-major HMX tiles (Y column-major); no model hook.
    #[expect(clippy::too_many_arguments)]
    pub fn native_batch(
        &mut self,
        x: Buf,
        w: Buf,
        y: Buf,
        t: u32,
        k: u32,
        o: u32,
        experts: u32,
        kind: u32,
    ) -> Result<GemmStats, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if x.session != w.session || x.session != y.session || x.session as usize >= self.sessions()
        {
            return Err("native batch session mismatch".into());
        }
        if self.imports.is_readonly(y.session, y.slot) {
            return Err("native output is read-only weight slot".into());
        }
        let a = [
            x.slot, 0, w.slot, 0, y.slot, 0, t, k, o, experts, kind, 0, 0, 0,
        ];
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0.;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                x.session as c_int,
                14,
                a.as_ptr(),
                14,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("native batch: {}", err_text(&err)));
        }
        let v = rsp.v;
        let q = |i: usize| v[i] as u64 | ((v[i + 1] as u64) << 32);
        Ok(GemmStats {
            wall_s: wall,
            dsp_us: v[4],
            pcycles: q(0),
            wait_pcycles: q(2),
            hmx_pcycles: q(9),
            deq_pcycles: v[11] as u64,
            steps: v[5],
            r: v[6],
            c: v[7],
        })
    }

    /// Import sealed CPU weights without taking ownership of their allocation.
    pub fn import_weight(
        &mut self,
        session: usize,
        memory: &SharedMemory,
    ) -> Result<ImportedWeight, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err("import session out of range".into());
        }
        self.admit_window(session, memory.len())?;
        if self.imports.contains(session as u32, memory.id()) {
            return Err("weight already imported in this session".into());
        }
        self.imports.begin(memory); // retain BEFORE a potentially partial C import
        let mut slot = u32::MAX;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_import_weight(
                self.h,
                session as c_int,
                memory.as_fd().as_raw_fd(),
                memory.ptr().cast(),
                memory.len(),
                &mut slot,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            self.import_failed = true;
            return Err(err_text(&err));
        }
        let h = self.imports.commit(session as u32, slot);
        if h.is_err() {
            self.import_failed = true;
        }
        h
    }
    pub fn release_weight(&mut self, handle: ImportedWeight) -> Result<(), String> {
        self.imports.validate(&handle)?;
        if self.failed() {
            return Err("device failed or closed".into());
        }
        let b = handle.buf();
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_release_weight(
                self.h,
                b.session as c_int,
                b.slot,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            self.import_failed = true;
            return Err(err_text(&err));
        }
        self.imports.release_confirmed(&handle)
    }
    /// Fallible shutdown for owners that must report release failure. Drop is a
    /// safety fallback; uncertain imports deliberately retain CPU storage.
    pub fn close(mut self) -> Result<(), String> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<(), String> {
        if self.h.is_null() {
            return Ok(());
        }
        *LIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let held = self.held_session.take().map_or(-1, |s| s as c_int);
        let imports = !self.imports.is_empty();
        let uncertain = imports && self.failed();
        // SAFETY: transfer the unique host to C, including on timeout. WeightImports
        // retains backing storage on every unconfirmed detach.
        let h = std::mem::replace(&mut self.h, std::ptr::null_mut());
        let rc = unsafe { oxn_host_close_device(h, held, imports.into()) };
        if rc != 0 || uncertain {
            let reason = match rc {
                -2 => "FastRPC shutdown timed out, owner retained until exit",
                -3 | 0 => "imported weight detach uncertain",
                _ => "FastRPC close failed, poisoned owner retained",
            };
            eprintln!("oxn: ERROR {reason}");
            return Err(reason.into());
        }
        self.imports.clear_confirmed();
        Ok(())
    }
    /// Vote explicit HMX clock corner on `session` via `OXN_OP_HMXCLK` (`a[0] = enable as u32`).
    /// Returns the firmware `HAP_power_set` return code in `rsp.v[0]` as data (non-zero on
    /// firmwares without a separate HMX clock rail is non-fatal).
    pub fn set_hmxclk(&mut self, session: usize, enable: bool) -> Result<u32, String> {
        self.vote(session, crate::OP_HMXCLK, enable)
    }
    fn vote(&mut self, session: usize, op: u32, enable: bool) -> Result<u32, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err(format!(
                "set_hmxclk: session {session} out of range (have {})",
                self.sessions()
            ));
        }
        let arg = [u32::from(enable)];
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                session as c_int,
                op,
                arg.as_ptr(),
                arg.len() as c_int,
                &mut rsp,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!(
                "oxn vote op={op}(s={session}, enable={enable}): {}",
                err_text(&err)
            ));
        }
        Ok(rsp.v[0])
    }

    fn alloc_storage(
        &mut self,
        commands: bool,
        session: usize,
        bytes: usize,
    ) -> Result<Buf, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        self.admit_window(session, bytes)?;
        let mut slot: u32 = 0;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut err = [0 as c_char; ERR_LEN];
        let allocate = if commands {
            oxn_host_alloc_commands
        } else {
            oxn_host_alloc_map
        };
        // SAFETY: synchronous host allocation initializes both outputs on success.
        let rc = unsafe {
            allocate(
                self.h,
                session as c_int,
                bytes,
                &mut slot,
                &mut ptr,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn_host_alloc_map: {}", err_text(&err)));
        }
        Ok(Buf {
            session: session as u32,
            slot,
            ptr: ptr as *mut u8,
            len: bytes,
        })
    }

    /// Query session zero, falling back only after a confirmed unknown opcode.
    pub fn cap_info(&mut self) -> Result<crate::OxnCapInfo, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        let mut info = crate::OxnCapInfo::default();
        let mut err = [0 as c_char; ERR_LEN];
        // SAFETY: both fixed-size outputs stay live throughout the synchronous query.
        let rc = unsafe { oxn_host_cap_info(self.h, 0, &mut info, err.as_mut_ptr(), ERR_LEN) };
        if rc == 0 {
            Ok(info)
        } else {
            Err(err_text(&err))
        }
    }

    /// Return the firmware vote results (power, HMX clock) for session zero.
    pub fn power_profile(&mut self, profile: crate::PowerProfile) -> Result<[u32; 2], String> {
        let r = self.control(34, Some(profile as u32))?;
        Ok([r.v[0], r.v[1]])
    }

    fn diagnostic(&mut self, echo: Option<u32>) -> Result<OxnRsp, String> {
        self.control(if echo.is_some() { 1 } else { 7 }, echo)
    }

    fn control(&mut self, op: u32, argument: Option<u32>) -> Result<OxnRsp, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut err = [0 as c_char; ERR_LEN];
        // SAFETY: session zero exists on an open device. These controls use
        // at most one input word and complete before these buffers expire.
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                0,
                op,
                argument
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                c_int::from(argument.is_some()),
                &mut rsp,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc == 0 {
            Ok(rsp)
        } else {
            Err(err_text(&err))
        }
    }

    /// Raw FastRPC command attempts across sessions, including setup and INFO.
    /// Reading this host counter never invokes the DSP.
    pub fn invoke_count(&self) -> u64 {
        // SAFETY: Device owns the handle and the getter accepts null after close.
        unsafe { oxn_host_invoke_count(self.h) }
    }

    /// Maximum kernel VTCM bytes reported by the last successful batch.
    /// Command staging is transient and excluded from response word 8.
    pub fn last_batch_vtcm(&self) -> Option<u32> {
        self.last_batch_vtcm
    }

    fn query_info_caps(&mut self) -> u32 {
        // The loaded skeleton is fixed for the lifetime of this handle.
        if let Some(caps) = self.caps {
            return caps;
        }
        let Ok(rsp) = self.diagnostic(None) else {
            return 0;
        };
        self.caps = Some(rsp.v[4]);
        self.vae_band_v1 = rsp.v[5] == 0x56414504;
        self.vae_graph = rsp.v[7] == 0x56414506;
        self.vae_resblock = rsp.v[6] == 0x56414505;
        *LIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner()) = self.caps;
        rsp.v[4]
    }

    /// Check a single OXN_OP_ECHO round trip on the first session.
    pub fn echo(&mut self, seq: u32) -> Result<(), String> {
        let rsp = self.diagnostic(Some(seq))?;
        if rsp.v[0] != seq {
            return Err("oxn ECHO sequence mismatch".into());
        }
        Ok(())
    }

    /// True when the loaded DSP skeleton advertises `OXN_CAP_ATTN` (`OXN_OP_ATTN = 19`).
    pub fn has_attn(&mut self) -> bool {
        (self.query_info_caps() & crate::CAP_ATTN) != 0
    }

    /// True when the loaded DSP skeleton advertises `OXN_CAP_ATTN_V2` (Wave 10B: `ATTN_F_KV_Q8` + `D=256`).
    pub fn has_attn_v2(&mut self) -> bool {
        (self.query_info_caps() & (crate::CAP_ATTN | crate::CAP_ATTN_V2))
            == (crate::CAP_ATTN | crate::CAP_ATTN_V2)
    }

    /// True when the loaded DSP skeleton advertises `OXN_CAP_DSA` (`OXN_OP_DSA = 25`).
    pub fn has_dsa(&mut self) -> bool {
        (self.query_info_caps() & crate::CAP_DSA) != 0
    }

    /// True when the loaded DSP skeleton advertises `OXN_CAP_DSA_STREAM` (`nkv > 4096`).
    pub fn has_dsa_stream(&mut self) -> bool {
        (self.query_info_caps() & (crate::CAP_DSA | crate::CAP_DSA_STREAM))
            == (crate::CAP_DSA | crate::CAP_DSA_STREAM)
    }

    /// True when the loaded DSP skeleton advertises `OXN_CAP_NEMO_MXFP4_MOE` (`OP 27`).
    pub fn has_nemo_mxfp4_moe(&mut self) -> bool {
        (self.query_info_caps() & crate::CAP_NEMO_MXFP4_MOE) != 0
    }

    /// Execute `OXN_OP_NEMO_MXFP4_MOE = 27` (exact in-VTCM E2M1->FP16 HMX ReLU^2 MoE batch).
    pub fn nemo_mxfp4_moe(
        &mut self,
        session: usize,
        p: &crate::NemoMxfp4Args,
    ) -> Result<GemmStats, String> {
        let call = self.nano_call(session, p)?;
        // SAFETY: exclusive access to the open device.
        unsafe { call.invoke(p) }
    }

    pub(crate) fn nano_call(
        &self,
        session: usize,
        p: &crate::NemoMxfp4Args,
    ) -> Result<NanoCall, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err("nemo_mxfp4_moe session out of range".into());
        }
        if self.imports.is_readonly(session as u32, p.y_slot) {
            return Err("nemo_mxfp4_moe output is read-only weight slot".into());
        }
        Ok(NanoCall(self.h, session))
    }

    fn nano_rpc(
        h: *mut Opaque,
        session: usize,
        p: &crate::NemoMxfp4Args,
    ) -> Result<GemmStats, String> {
        let a = p.try_to_wire_args()?;
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                h,
                session as c_int,
                OP_NEMO_MXFP4_MOE,
                a.as_ptr(),
                a.len() as c_int,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn NEMO_MXFP4_MOE: {}", err_text(&err)));
        }
        let v = &rsp.v;
        let q = |lo: usize| v[lo] as u64 | ((v[lo + 1] as u64) << 32);
        Ok(GemmStats {
            wall_s: wall,
            dsp_us: v[GV_QTIMER_US],
            pcycles: q(0),
            wait_pcycles: q(2),
            hmx_pcycles: q(9),
            deq_pcycles: v[11] as u64,
            steps: v[5],
            r: v[6],
            c: v[7],
        })
    }

    /// ABI 2 requires a distinct capability in addition to op 26.
    pub fn has_vtcm_draft_int4(&mut self) -> bool {
        self.has_vtcm_draft() && self.query_info_caps() & crate::CAP_VTCM_DRAFT_INT4 != 0
    }

    pub fn has_vtcm_draft(&mut self) -> bool {
        (self.query_info_caps() & crate::CAP_VTCM_DRAFT) != 0
    }

    /// True when the loaded DSP skeleton advertises `OXN_CAP_NEMO_GDP` (`OXN_OP_NEMO_GDP = 28`).
    pub fn has_nemo_gdp(&mut self) -> bool {
        (self.query_info_caps() & crate::CAP_NEMO_GDP) != 0
    }

    /// Execute Strike #12 in-VTCM HVX FP32/qf32 NemoChonk GDP recurrence (`OXN_OP_NEMO_GDP = 28`).
    pub fn nemo_gdp(
        &mut self,
        session: usize,
        p: &crate::NemoGdpParams,
    ) -> Result<crate::NemoGdpStats, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err("nemo_gdp session out of range".into());
        }
        if self.imports.is_readonly(session as u32, p.state_out_slot)
            || self.imports.is_readonly(session as u32, p.out_slot)
        {
            return Err("nemo_gdp output is read-only weight slot".into());
        }
        let a = p.try_to_wire_args()?;
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                session as c_int,
                OP_NEMO_GDP,
                a.as_ptr(),
                a.len() as c_int,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn NEMO_GDP: {}", err_text(&err)));
        }
        let v = &rsp.v;
        let q = |lo: usize| v[lo] as u64 | ((v[lo + 1] as u64) << 32);
        Ok(crate::NemoGdpStats {
            wall_s: wall,
            dsp_us: v[4],
            pcycles: q(0),
            wait_pcycles: q(2),
            compute_pcycles: q(9),
            chunk_t: v[5],
            nchunks: v[6],
            nw: v[7],
            vtcm_used: v[8],
        })
    }

    fn vtcm_draft_cmd(&mut self, session: usize, a: &[u32; 9]) -> Result<([u32; 12], f64), String> {
        self.tile_cmd(session, OP_VTCM_DRAFT, a)
    }
    /// Combine eight routed HMX rows per token, in order, into FP32[2048].
    /// The routes slot has one 128-byte record per token, starting with
    /// eight aligned row-pair byte offsets (low bit selects odd), then
    /// eight f32 weights. Slots start at byte zero. Only standard Y is valid.
    pub fn moe_full_layer(
        &mut self,
        session: usize,
        y: u32,
        routes: u32,
        out: u32,
        tokens: u32,
    ) -> Result<(), String> {
        let (rsp, _) =
            self.tile_cmd(session, crate::OP_MOE_FULL_LAYER, &[y, routes, out, tokens])?;
        if rsp[0] != tokens {
            return Err("incomplete MoE reduction".into());
        }
        Ok(())
    }

    fn tile_cmd(&mut self, session: usize, op: u32, a: &[u32]) -> Result<([u32; 12], f64), String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err("tile command session out of range".into());
        }
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                session as c_int,
                op,
                a.as_ptr(),
                a.len() as c_int,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn tile command {op}: {}", err_text(&err)));
        }
        Ok((rsp.v, wall))
    }

    pub fn vtcm_draft_load(
        &mut self,
        session: usize,
        slot: u32,
        off: u32,
        bytes: u32,
        expected_crc: Option<u32>,
    ) -> Result<VtcmDraftLoadStats, String> {
        let (flags, exp) = match expected_crc {
            Some(c) => (VDRAFT_F_CHECK_CRC, c),
            None => (0, 0),
        };
        let flags = flags
            | if bytes as usize == crate::vdraft_v2::VDRAFT_PAYLOAD_BYTES {
                crate::vdraft_v2::FLAG_INT4
            } else {
                0
            };
        let a = [VDRAFT_SUB_LOAD, slot, off, bytes, 0, 0, 0, flags, exp];
        let (v, wall_s) = self.vtcm_draft_cmd(session, &a)?;
        Ok(VtcmDraftLoadStats {
            crc: v[0],
            payload_bytes: v[1],
            vtcm_min_bytes: v[2],
            dsp_us: v[9],
            wall_s,
            pcycles: v[10],
            magic: v[11],
        })
    }

    pub fn vtcm_draft_reset_kv(&mut self, session: usize) -> Result<VtcmDraftKvStats, String> {
        let a = [VDRAFT_SUB_RESET_KV, 0, 0, 0, 0, 0, 0, 0, 0];
        let (v, wall_s) = self.vtcm_draft_cmd(session, &a)?;
        Ok(VtcmDraftKvStats {
            crc: v[0],
            kv_pos: v[8],
            dsp_us: v[9],
            wall_s,
            magic: v[11],
        })
    }

    pub fn vtcm_draft_rewind_kv(
        &mut self,
        session: usize,
        new_pos: u32,
    ) -> Result<VtcmDraftKvStats, String> {
        let a = [VDRAFT_SUB_REWIND_KV, 0, 0, 0, 0, 0, new_pos, 0, 0];
        let (v, wall_s) = self.vtcm_draft_cmd(session, &a)?;
        Ok(VtcmDraftKvStats {
            crc: v[0],
            kv_pos: v[8],
            dsp_us: v[9],
            wall_s,
            magic: v[11],
        })
    }

    pub fn vtcm_draft_crc(&mut self, session: usize) -> Result<VtcmDraftCrcStats, String> {
        let a = [VDRAFT_SUB_CRC, 0, 0, 0, 0, 0, 0, 0, 0];
        let (v, wall_s) = self.vtcm_draft_cmd(session, &a)?;
        Ok(VtcmDraftCrcStats {
            live_crc: v[0],
            expected_crc: v[1],
            ok: v[2] != 0,
            kv_pos: v[8],
            dsp_us: v[9],
            wall_s,
            magic: v[11],
        })
    }

    pub fn vtcm_draft_step(
        &mut self,
        session: usize,
        target_h_slot: u32,
        target_h_off: u32,
        target_h_bytes: u32,
        steps: u32,
        seed_tok: u32,
    ) -> Result<VtcmDraftStepStats, String> {
        let a = [
            VDRAFT_SUB_STEP,
            target_h_slot,
            target_h_off,
            target_h_bytes,
            steps,
            seed_tok,
            0,
            if target_h_bytes as usize == crate::vdraft_v2::VDRAFT_TARGET_H_BYTES {
                crate::vdraft_v2::FLAG_INT4
            } else {
                0
            },
            0,
        ];
        let (v, wall_s) = self.vtcm_draft_cmd(session, &a)?;
        Ok(VtcmDraftStepStats {
            steps,
            tokens: [v[0], v[1], v[2], v[3]],
            logits: [
                f32::from_bits(v[4]),
                f32::from_bits(v[5]),
                f32::from_bits(v[6]),
                f32::from_bits(v[7]),
            ],
            kv_pos: v[8],
            dsp_us: v[9],
            wall_s,
            crc: v[10],
            magic: v[11],
        })
    }

    /// Execute Phase 5G VTCM-resident FP16 HMX DeepSeek Sparse Attention (`OXN_OP_DSA = 25`).
    pub fn dsa(&mut self, session: usize, p: &DsaParams) -> Result<GemmStats, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err("dsa session out of range".into());
        }
        if self.imports.is_readonly(session as u32, p.o_slot) {
            return Err("dsa output is read-only weight slot".into());
        }
        let a = p.try_to_wire_args()?;
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                session as c_int,
                OP_DSA,
                a.as_ptr(),
                a.len() as c_int,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn DSA: {}", err_text(&err)));
        }
        let v = &rsp.v;
        let q = |lo: usize| v[lo] as u64 | ((v[lo + 1] as u64) << 32);
        Ok(GemmStats {
            wall_s: wall,
            dsp_us: v[GV_QTIMER_US],
            pcycles: q(0),
            wait_pcycles: q(2),
            hmx_pcycles: q(9),
            deq_pcycles: v[GV_DEQ] as u64,
            steps: v[GV_STEPS],
            r: v[GV_ROWBLK],
            c: v[GV_COLBLK],
        })
    }

    fn stream_submit_raw(
        &mut self,
        session: usize,
        op: u32,
        a: &[u32],
        out_slot: Option<u32>,
    ) -> Result<(), String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err(format!("stream_submit: session {session} out of range"));
        }
        if let Some(y_slot) = out_slot {
            if self.imports.is_readonly(session as u32, y_slot) {
                return Err("stream_submit output is read-only weight slot".into());
            }
        }
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_stream_submit(
                self.h,
                session as c_int,
                op,
                a.as_ptr(),
                a.len() as c_int,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn stream_submit op {op}: {}", err_text(&err)));
        }
        Ok(())
    }

    fn stream_poll_raw(&mut self, session: usize) -> Result<Option<(u32, [u32; 12], f64)>, String> {
        if self.h.is_null() {
            return Err("device closed".into());
        }
        if session >= self.sessions() {
            return Err(format!("stream_poll: session {session} out of range"));
        }
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_stream_poll(
                self.h,
                session as c_int,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc == 0 {
            return Ok(None);
        }
        if rc < 0 {
            return Err(format!("oxn stream_poll: {}", err_text(&err)));
        }
        Ok(Some((rsp.op, rsp.v, wall)))
    }

    fn stream_wait_raw(&mut self, session: usize) -> Result<(u32, [u32; 12], f64), String> {
        if self.h.is_null() {
            return Err("device closed".into());
        }
        if session >= self.sessions() {
            return Err(format!("stream_wait: session {session} out of range"));
        }
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_stream_wait(
                self.h,
                session as c_int,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn stream_wait: {}", err_text(&err)));
        }
        Ok((rsp.op, rsp.v, wall))
    }

    fn decode_stats_rsp(op: u32, v: &[u32; 12], wall_s: f64) -> Result<GemmStats, String> {
        if !matches!(op, OP_GEMM | OP_GEMM_W8A8 | OP_BATCH | 16 | 19 | 25 | 15) {
            return Err(format!("oxn stream: unexpected stats op {op}"));
        }
        let q = |lo: usize| v[lo] as u64 | ((v[lo + 1] as u64) << 32);
        Ok(GemmStats {
            wall_s,
            dsp_us: v[GV_QTIMER_US],
            pcycles: q(0),
            wait_pcycles: q(2),
            hmx_pcycles: q(9),
            deq_pcycles: v[GV_DEQ] as u64,
            steps: v[GV_STEPS],
            r: v[GV_ROWBLK],
            c: v[GV_COLBLK],
        })
    }

    fn decode_vdraft_step_rsp(
        op: u32,
        steps: u32,
        v: &[u32; 12],
        wall_s: f64,
    ) -> Result<VtcmDraftStepStats, String> {
        if op != OP_VTCM_DRAFT {
            return Err(format!(
                "oxn stream: expected VTCM_DRAFT ({OP_VTCM_DRAFT}), got op {op}"
            ));
        }
        Ok(VtcmDraftStepStats {
            steps,
            tokens: [v[0], v[1], v[2], v[3]],
            logits: [
                f32::from_bits(v[4]),
                f32::from_bits(v[5]),
                f32::from_bits(v[6]),
                f32::from_bits(v[7]),
            ],
            kv_pos: v[8],
            dsp_us: v[9],
            wall_s,
            crc: v[10],
            magic: v[11],
        })
    }

    /// Execute Wave 10 Hexagon v73 HMX FlashAttention-2 (`OXN_OP_ATTN = 19`).
    pub fn attn(&mut self, session: usize, p: &AttnParams) -> Result<GemmStats, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err("attn session out of range".into());
        }
        if self.imports.is_readonly(session as u32, p.o_slot) {
            return Err("attn output is read-only weight slot".into());
        }
        let a = p.try_to_wire_args()?;
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                session as c_int,
                OP_ATTN,
                a.as_ptr(),
                a.len() as c_int,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn ATTN: {}", err_text(&err)));
        }
        let v = &rsp.v;
        let q = |lo: usize| v[lo] as u64 | ((v[lo + 1] as u64) << 32);
        Ok(GemmStats {
            wall_s: wall,
            dsp_us: v[GV_QTIMER_US],
            pcycles: q(0),
            wait_pcycles: q(2),
            hmx_pcycles: q(9),
            deq_pcycles: v[GV_DEQ] as u64,
            steps: v[GV_STEPS],
            r: v[GV_ROWBLK],
            c: v[GV_COLBLK],
        })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

use crate::fitq::{Completion, Submission};
impl Device {
    fn submit_tile(&mut self, op: u32, a: [u32; 8], cap: u32) -> Result<Submission, String> {
        crate::fitq::check_slots(&a)?;
        if self.query_info_caps() & cap == 0 || self.imports.is_readonly(0, a[2]) {
            return Err("unsupported FITQ2 operation or read-only output".into());
        }
        if self.stream_ready(0) {
            self.stream_submit_raw(0, op, &a, Some(a[2]))?;
            Ok(Submission(Completion::InFlight(op)))
        } else {
            let (v, _) = self.tile_cmd(0, op, &a)?;
            Ok(Submission(Completion::Completed(v)))
        }
    }
}
impl crate::fitq::Stream for Device {
    fn stream_submit_bf16(&mut self, a: [u32; 8]) -> Result<Submission, String> {
        self.submit_tile(crate::OP_BF16_GEMM, a, crate::CAP_FITQ2_GEMM)
    }
    fn stream_submit_fitq(&mut self, a: [u32; 8]) -> Result<Submission, String> {
        self.submit_tile(crate::OP_FITQ2_GEMM, a, crate::CAP_FITQ2_GEMM)
    }
    fn stream_submit_moe(&mut self, a: [u32; 8]) -> Result<Submission, String> {
        self.submit_tile(crate::OP_FITQ2_MOE, a, crate::CAP_FITQ2_MOE)
    }
    fn stream_wait_u32_rsp(&mut self, p: Submission) -> Result<[u32; 12], String> {
        match p.0 {
            Completion::Completed(v) => Ok(v),
            Completion::InFlight(expected) => {
                let (op, v, _) = self.stream_wait_raw(0)?;
                if op != expected {
                    return Err("stream response opcode".into());
                }
                Ok(v)
            }
        }
    }
}
impl crate::fitq::sealed::Engine for Device {
    fn fitq_slots(&mut self) -> Result<usize, String> {
        if self.query_info_caps() & crate::CAP_FITQ2_GEMM == 0 {
            return Err("FITQ2 unsupported".into());
        }
        Ok(self.diagnostic(None)?.v[2] as usize)
    }
    fn execute_bf16(&mut self, a: [u32; 8]) -> Result<u32, String> {
        if self.imports.is_readonly(0, a[2]) {
            return Err("BF16: read-only output".into());
        }
        self.tile_cmd(0, crate::OP_BF16_GEMM, &a).map(|r| r.0[0])
    }
    fn execute_moe(&mut self, a: [u32; 8]) -> Result<[u32; 12], String> {
        if self.query_info_caps() & crate::CAP_FITQ2_MOE == 0 || self.imports.is_readonly(0, a[2]) {
            return Err("FITQ2_MOE unsupported or read-only output".into());
        }
        self.tile_cmd(0, crate::OP_FITQ2_MOE, &a).map(|r| r.0)
    }
    fn execute_fitq(&mut self, a: [u32; 8]) -> Result<[u32; 12], String> {
        if self.query_info_caps() & crate::CAP_FITQ2_GEMM == 0 || self.imports.is_readonly(0, a[2])
        {
            return Err("FITQ2 unsupported or read-only output".into());
        }
        self.tile_cmd(0, crate::OP_FITQ2_GEMM, &a).map(|r| r.0)
    }
}

impl Backend for Device {
    fn nano_power(&mut self, active: bool) {
        const OP_POWER: u32 = 9;
        for session in 0..self.sessions() {
            let _ = self.vote(session, OP_POWER, active);
            if active {
                let _ = self.set_hmxclk(session, true);
            }
        }
    }
    fn prefill_stream(&mut self, active: bool) {
        // SAFETY: exclusive access to the live host serializes entry and stream teardown.
        unsafe { oxn_host_prefill(self.h, active.into()) }
    }

    fn supports_stream(&mut self) -> bool {
        (self.query_info_caps() & crate::CAP_STREAM) != 0
    }

    fn stream_ready(&self, session: usize) -> bool {
        if self.h.is_null() {
            return false;
        }
        unsafe { oxn_host_stream_ready(self.h, session as c_int) != 0 }
    }

    fn stream_submit_gemm(&mut self, session: usize, g: &GemmArgs) -> Result<(), String> {
        let a = [
            g.x_slot, g.x_off, g.w_slot, g.w_off, g.y_slot, g.y_off, g.t, g.k, g.o, 0, g.flags,
            g.r, g.c,
        ];
        self.stream_submit_raw(session, OP_GEMM, &a, Some(g.y_slot))
    }

    fn stream_submit_gemm_w8a8(&mut self, session: usize, w: &GemmW8a8Args) -> Result<(), String> {
        let a = [
            w.x_slot,
            w.x_off,
            w.w_slot,
            w.w_off,
            w.y_slot,
            w.y_off,
            w.t,
            w.k,
            w.o,
            w.k_blk,
            w.flags,
            w.shift_plus_1,
            w.vtcm_cap,
            0,
        ];
        self.stream_submit_raw(session, OP_GEMM_W8A8, &a, Some(w.y_slot))
    }

    fn stream_submit_hc_chain(&mut self, session: usize, h: &HcChainArgs) -> Result<(), String> {
        let a = [
            h.x_slot,
            h.x_off,
            h.wd_slot,
            h.wd_off,
            h.wu_slot,
            h.wu_off,
            h.y_slot,
            h.y_off,
            h.r_tot,
            h.k,
            h.m,
            h.o,
            h.scale_f32_bits,
            h.flags,
        ];
        self.stream_submit_raw(session, 16, &a, Some(h.y_slot))
    }

    fn stream_submit_batch(&mut self, session: usize, b: &BatchArgs) -> Result<(), String> {
        if b.flags & crate::BATCH_F_MULTI_FFN != 0 && !self.supports_multi_ffn() {
            return Err("device lacks multi-FFN support".into());
        }
        if b.flags & crate::BATCH_F_VTCM_FFN != 0 && !self.supports_vtcm_ffn() {
            return Err("device lacks VTCM FFN support".into());
        }
        if b.flags & crate::BATCH_F_FULL_PASS != 0 && !self.supports_full_pass() {
            return Err("device lacks full-pass support".into());
        }
        let a = [b.cmd_slot, b.cmd_off, b.count, b.flags];
        self.stream_submit_raw(session, OP_BATCH, &a, None)
    }

    fn stream_submit_vtcm_draft_step(
        &mut self,
        session: usize,
        target_h_slot: u32,
        target_h_off: u32,
        target_h_bytes: u32,
        steps: u32,
        seed_tok: u32,
    ) -> Result<(), String> {
        let a = [
            VDRAFT_SUB_STEP,
            target_h_slot,
            target_h_off,
            target_h_bytes,
            steps,
            seed_tok,
            0,
            if target_h_bytes as usize == crate::vdraft_v2::VDRAFT_TARGET_H_BYTES {
                crate::vdraft_v2::FLAG_INT4
            } else {
                0
            },
            0,
        ];
        self.stream_submit_raw(session, OP_VTCM_DRAFT, &a, None)
    }

    fn stream_poll_stats(&mut self, session: usize) -> Result<Option<GemmStats>, String> {
        let Some((op, v, wall_s)) = self.stream_poll_raw(session)? else {
            return Ok(None);
        };
        Self::decode_stats_rsp(op, &v, wall_s).map(Some)
    }

    fn stream_wait_stats(&mut self, session: usize) -> Result<GemmStats, String> {
        let (op, v, wall_s) = self.stream_wait_raw(session)?;
        Self::decode_stats_rsp(op, &v, wall_s)
    }

    fn stream_poll_vtcm_draft_step(
        &mut self,
        session: usize,
        steps: u32,
    ) -> Result<Option<VtcmDraftStepStats>, String> {
        let Some((op, v, wall_s)) = self.stream_poll_raw(session)? else {
            return Ok(None);
        };
        Self::decode_vdraft_step_rsp(op, steps, &v, wall_s).map(Some)
    }

    fn stream_wait_vtcm_draft_step(
        &mut self,
        session: usize,
        steps: u32,
    ) -> Result<VtcmDraftStepStats, String> {
        let (op, v, wall_s) = self.stream_wait_raw(session)?;
        Self::decode_vdraft_step_rsp(op, steps, &v, wall_s)
    }

    fn name(&self) -> &'static str {
        "device"
    }

    fn sessions(&self) -> usize {
        unsafe { oxn_host_sessions(self.h) as usize }
    }

    fn vtcm_bytes(&self) -> u32 {
        unsafe { oxn_host_vtcm_bytes(self.h) }
    }

    fn alloc(&mut self, session: usize, bytes: usize) -> Result<Buf, String> {
        self.alloc_storage(false, session, bytes)
    }

    fn alloc_commands(&mut self, session: usize, bytes: usize) -> Result<Buf, String> {
        self.alloc_storage(true, session, bytes)
    }

    fn gemm(&mut self, session: usize, g: &GemmArgs) -> Result<GemmStats, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        let mut a = [0u32; GEMM_NARGS];
        a[0] = g.x_slot;
        a[1] = g.x_off;
        a[2] = g.w_slot;
        a[3] = g.w_off;
        a[4] = g.y_slot;
        a[5] = g.y_off;
        a[6] = g.t;
        a[7] = g.k;
        a[8] = g.o;
        a[9] = 0; // VTCM cap: all acquired VTCM
        a[10] = g.flags;
        a[11] = g.r;
        a[12] = g.c;
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                session as c_int,
                OP_GEMM,
                a.as_ptr(),
                GEMM_NARGS as c_int,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn GEMM: {}", err_text(&err)));
        }
        let v = &rsp.v;
        let q = |lo: usize| v[lo] as u64 | ((v[lo + 1] as u64) << 32);
        Ok(GemmStats {
            wall_s: wall,
            dsp_us: v[GV_QTIMER_US],
            pcycles: q(0),
            wait_pcycles: q(2),
            hmx_pcycles: q(9),
            deq_pcycles: v[GV_DEQ] as u64,
            steps: v[GV_STEPS],
            r: v[GV_ROWBLK],
            c: v[GV_COLBLK],
        })
    }

    fn moe_ffn(&mut self, session: usize, m: &MoeFfnArgs) -> Result<GemmStats, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err("moe_ffn session out of range".into());
        }
        if self.imports.is_readonly(session as u32, m.y_slot) {
            return Err("moe_ffn output is read-only weight slot".into());
        }
        let a = [
            m.x_slot,
            m.x_off,
            m.w_slot,
            m.w_off,
            m.y_slot,
            m.y_off,
            m.d_slot,
            m.d_off,
            m.k,
            m.ff,
            m.experts,
            m.gate_kind,
            m.down_kind,
            m.flags,
        ];
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                session as c_int,
                15,
                a.as_ptr(),
                14,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn MOE_FFN: {}", err_text(&err)));
        }
        let v = &rsp.v;
        let q = |lo: usize| v[lo] as u64 | ((v[lo + 1] as u64) << 32);
        Ok(GemmStats {
            wall_s: wall,
            dsp_us: v[GV_QTIMER_US],
            pcycles: q(0),
            wait_pcycles: q(2),
            hmx_pcycles: q(9),
            deq_pcycles: v[GV_DEQ] as u64,
            steps: v[GV_STEPS],
            r: v[GV_ROWBLK],
            c: v[GV_COLBLK],
        })
    }

    fn supports_moe_ffn(&mut self) -> bool {
        (self.query_info_caps() & crate::MOE_CAP_FFN) != 0
    }

    fn supports_moe_ffn_slab(&mut self) -> bool {
        let caps = self.query_info_caps();
        (caps & crate::MOE_CAP_FFN) != 0 && (caps & crate::MOE_CAP_PER_EXPERT_WSLOT) != 0
    }

    fn supports_moe_ffn_q6k(&mut self) -> bool {
        let caps = self.query_info_caps();
        (caps & crate::MOE_CAP_FFN) != 0 && (caps & crate::MOE_CAP_Q6K_8X8) != 0
    }

    fn hc_chain(&mut self, session: usize, h: &HcChainArgs) -> Result<GemmStats, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err("hc_chain session out of range".into());
        }
        if self.imports.is_readonly(session as u32, h.y_slot) {
            return Err("hc_chain output is read-only weight slot".into());
        }
        let a = [
            h.x_slot,
            h.x_off,
            h.wd_slot,
            h.wd_off,
            h.wu_slot,
            h.wu_off,
            h.y_slot,
            h.y_off,
            h.r_tot,
            h.k,
            h.m,
            h.o,
            h.scale_f32_bits,
            h.flags,
        ];
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                session as c_int,
                16,
                a.as_ptr(),
                14,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn HC_CHAIN: {}", err_text(&err)));
        }
        let v = &rsp.v;
        let q = |lo: usize| v[lo] as u64 | ((v[lo + 1] as u64) << 32);
        Ok(GemmStats {
            wall_s: wall,
            dsp_us: v[GV_QTIMER_US],
            pcycles: q(0),
            wait_pcycles: q(2),
            hmx_pcycles: q(9),
            deq_pcycles: v[GV_DEQ] as u64,
            steps: v[GV_STEPS],
            r: v[GV_ROWBLK],
            c: v[GV_COLBLK],
        })
    }

    fn supports_hc_chain(&mut self) -> bool {
        (self.query_info_caps() & crate::HC_CAP_CHAIN) != 0
    }

    fn supports_hc_pre_gated(&mut self) -> bool {
        let caps = self.query_info_caps();
        (caps & crate::HC_CAP_CHAIN) != 0 && (caps & crate::HC_CAP_PRE_GATED) != 0
    }

    fn supports_hc_swiglu(&mut self) -> bool {
        let caps = self.query_info_caps();
        (caps & crate::HC_CAP_CHAIN) != 0 && (caps & crate::HC_CAP_SWIGLU) != 0
    }

    fn supports_gemm_native_quant(&mut self) -> bool {
        (self.query_info_caps() & crate::CAP_GEMM_NATIVE_QUANT) != 0
    }

    fn session_failed(&self) -> bool {
        self.failed()
    }
    fn supports_multi_ffn(&mut self) -> bool {
        self.query_info_caps() & crate::CAP_MULTI_FFN != 0
    }
    fn supports_vtcm_ffn(&mut self) -> bool {
        self.query_info_caps() & crate::CAP_VTCM_FFN != 0
    }

    fn supports_full_pass(&mut self) -> bool {
        let mask = crate::CAP_BATCH | crate::CAP_FULL_PASS;
        self.query_info_caps() & mask == mask
    }

    fn supports_batch(&mut self) -> bool {
        (self.query_info_caps() & crate::CAP_BATCH) != 0
    }

    fn supports_gemm_w4a8(&mut self) -> bool {
        self.query_info_caps() & crate::CAP_GEMM_W4A8 != 0
    }
    fn supports_w8a8(&mut self) -> bool {
        (self.query_info_caps() & crate::CAP_GEMM_W8A8) != 0
    }

    fn supports_hc_out_act(&mut self) -> bool {
        let caps = self.query_info_caps();
        (caps & crate::HC_CAP_CHAIN) != 0 && (caps & crate::HC_CAP_OUT_ACT) != 0
    }

    fn supports_gemm_swiglu(&mut self) -> bool {
        (self.query_info_caps() & crate::CAP_GEMM_SWIGLU) != 0
    }

    fn supports_moe_ffn_gather_rows(&mut self) -> bool {
        let caps = self.query_info_caps();
        (caps & crate::MOE_CAP_FFN) != 0 && (caps & crate::MOE_CAP_GATHER_ROWS) != 0
    }

    fn attn(&mut self, session: usize, a: &AttnParams) -> Result<GemmStats, String> {
        Device::attn(self, session, a)
    }

    fn supports_attn(&mut self) -> bool {
        Device::has_attn(self)
    }

    fn supports_attn_v2(&mut self) -> bool {
        Device::has_attn_v2(self)
    }

    fn dsa(&mut self, session: usize, d: &DsaParams) -> Result<GemmStats, String> {
        Device::dsa(self, session, d)
    }

    fn supports_dsa(&mut self) -> bool {
        Device::has_dsa(self)
    }

    fn supports_dsa_stream(&mut self) -> bool {
        Device::has_dsa_stream(self)
    }

    fn supports_nemo_mxfp4_moe(&mut self) -> bool {
        Device::has_nemo_mxfp4_moe(self)
    }

    fn nemo_mxfp4_moe(
        &mut self,
        session: usize,
        args: &crate::NemoMxfp4Args,
    ) -> Result<GemmStats, String> {
        Device::nemo_mxfp4_moe(self, session, args)
    }

    fn cert_int(&mut self, x: u32, y: u32, blocks: u32) -> Result<(), String> {
        if self.query_info_caps() & crate::CAP_CERT_INT == 0 {
            return Err("integer tiles unsupported".into());
        }
        self.tile_cmd(0, crate::OP_CERT_INT, &[x, y, blocks])
            .map(|_| ())
    }

    fn supports_vtcm_draft(&mut self) -> bool {
        Device::has_vtcm_draft(self)
    }

    fn supports_nemo_gdp(&mut self) -> bool {
        Device::has_nemo_gdp(self)
    }

    fn nemo_gdp(
        &mut self,
        session: usize,
        p: &crate::NemoGdpParams,
    ) -> Result<crate::NemoGdpStats, String> {
        Device::nemo_gdp(self, session, p)
    }

    fn vtcm_draft_load(
        &mut self,
        session: usize,
        slot: u32,
        off: u32,
        bytes: u32,
        expected_crc: Option<u32>,
    ) -> Result<VtcmDraftLoadStats, String> {
        Device::vtcm_draft_load(self, session, slot, off, bytes, expected_crc)
    }

    fn vtcm_draft_reset_kv(&mut self, session: usize) -> Result<VtcmDraftKvStats, String> {
        Device::vtcm_draft_reset_kv(self, session)
    }

    fn vtcm_draft_rewind_kv(
        &mut self,
        session: usize,
        new_pos: u32,
    ) -> Result<VtcmDraftKvStats, String> {
        Device::vtcm_draft_rewind_kv(self, session, new_pos)
    }

    fn vtcm_draft_crc(&mut self, session: usize) -> Result<VtcmDraftCrcStats, String> {
        Device::vtcm_draft_crc(self, session)
    }

    fn vtcm_draft_step(
        &mut self,
        session: usize,
        target_h_slot: u32,
        target_h_off: u32,
        target_h_bytes: u32,
        steps: u32,
        seed_tok: u32,
    ) -> Result<VtcmDraftStepStats, String> {
        Device::vtcm_draft_step(
            self,
            session,
            target_h_slot,
            target_h_off,
            target_h_bytes,
            steps,
            seed_tok,
        )
    }

    fn supports_w8a8_xu8(&mut self) -> bool {
        self.query_info_caps() & crate::CAP_W8A8_XU8 != 0
    }

    fn supports_w8a8_relu2(&mut self) -> bool {
        let required = crate::CAP_GEMM_W8A8 | crate::CAP_W8A8_RELU2;
        self.query_info_caps() & required == required
    }

    fn supports_w8a8_swiglu(&mut self) -> bool {
        let caps = self.query_info_caps();
        (caps & crate::CAP_GEMM_W8A8) != 0 && (caps & crate::CAP_W8A8_SWIGLU) != 0
    }

    fn supports_moe_ycol(&mut self) -> bool {
        self.cap_info().is_ok_and(|info| {
            info.abi_version == 1 && info.cap_words[1] & crate::CAP2_MOE_YCOL != 0
        })
    }

    fn supports_moe_ffn_w4a8(&mut self) -> bool {
        let caps = self.query_info_caps();
        (caps & crate::MOE_CAP_FFN) != 0 && (caps & crate::CAP_W4A8_MOE) != 0
    }

    fn batch(&mut self, session: usize, b: &BatchArgs) -> Result<GemmStats, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err("batch session out of range".into());
        }
        if b.flags & crate::BATCH_F_MULTI_FFN != 0 && !self.supports_multi_ffn() {
            return Err("device lacks multi-FFN support".into());
        }
        if b.flags & crate::BATCH_F_VTCM_FFN != 0 && !self.supports_vtcm_ffn() {
            return Err("device lacks VTCM FFN support".into());
        }
        if b.flags & crate::BATCH_F_FULL_PASS != 0 && !self.supports_full_pass() {
            return Err("device lacks full-pass support".into());
        }
        let a = [b.cmd_slot, b.cmd_off, b.count, b.flags];
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                session as c_int,
                OP_BATCH,
                a.as_ptr(),
                a.len() as c_int,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn BATCH: {}", err_text(&err)));
        }
        let v = &rsp.v;
        self.last_batch_vtcm = Some(v[8]);
        let q = |lo: usize| v[lo] as u64 | ((v[lo + 1] as u64) << 32);
        Ok(GemmStats {
            wall_s: wall,
            dsp_us: v[GV_QTIMER_US],
            pcycles: q(0),
            wait_pcycles: q(2),
            hmx_pcycles: q(9),
            deq_pcycles: v[GV_DEQ] as u64,
            steps: v[GV_STEPS],
            r: v[GV_ROWBLK],
            c: v[GV_COLBLK],
        })
    }

    fn gemm_w8a8_with_aux(
        &mut self,
        session: usize,
        w: &GemmW8a8Args,
        aux_off: u32,
    ) -> Result<GemmStats, String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err("gemm_w8a8 session out of range".into());
        }
        if self.imports.is_readonly(session as u32, w.y_slot) {
            return Err("gemm_w8a8 output is read-only weight slot".into());
        }
        let a = [
            w.x_slot,
            w.x_off,
            w.w_slot,
            w.w_off,
            w.y_slot,
            w.y_off,
            w.t,
            w.k,
            w.o,
            w.k_blk,
            w.flags,
            w.shift_plus_1,
            w.vtcm_cap,
            aux_off,
        ];
        let mut rsp = OxnRsp {
            status: 0,
            op: 0,
            v: [0; 12],
            magic: 0,
            pad: 0,
        };
        let mut wall = 0f64;
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_cmd(
                self.h,
                session as c_int,
                OP_GEMM_W8A8,
                a.as_ptr(),
                a.len() as c_int,
                &mut rsp,
                &mut wall,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!("oxn GEMM_W8A8: {}", err_text(&err)));
        }
        let v = &rsp.v;
        let q = |lo: usize| v[lo] as u64 | ((v[lo + 1] as u64) << 32);
        Ok(GemmStats {
            wall_s: wall,
            dsp_us: v[GV_QTIMER_US],
            pcycles: q(0),
            wait_pcycles: q(2),
            hmx_pcycles: q(9),
            deq_pcycles: v[GV_DEQ] as u64,
            steps: v[GV_STEPS],
            r: v[GV_ROWBLK],
            c: v[GV_COLBLK],
        })
    }

    fn set_resmode(&mut self, session: usize, hold: bool) -> Result<(), String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        if session >= self.sessions() {
            return Err(format!(
                "set_resmode: session {session} out of range (have {})",
                self.sessions()
            ));
        }
        let mode = if hold {
            crate::RES_HOLD
        } else {
            crate::RES_PEROP
        };
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_set_resmode(self.h, session as c_int, mode, err.as_mut_ptr(), ERR_LEN)
        };
        if rc != 0 {
            return Err(format!(
                "oxn_host_set_resmode(s={session}, hold={hold}): {}",
                err_text(&err)
            ));
        }
        if hold {
            self.held_session = Some(session);
        } else if self.held_session == Some(session) {
            self.held_session = None;
        }
        Ok(())
    }

    fn supports_vae_band(&self) -> bool {
        self.vae_band_v1
    }
    fn vae_band(&mut self, session: usize, [a, w, y, width, k]: [u32; 5]) -> Result<u32, String> {
        if !self.vae_band_v1 {
            return Err("missing VAE band ABI".into());
        }
        if ((k >> 16) & 127) >= 6 && !self.vae_graph {
            return Err("missing VAE graph ABI".into());
        }
        if ((k >> 16) & 127) >= 4 && !self.vae_resblock {
            return Err("missing VAE ResBlock ABI".into());
        }
        let (v, _) = self.tile_cmd(session, 20, &[6, a, w, y, width, k])?;
        Ok(v[0])
    }

    fn vae_roof(&mut self, session: usize) -> Result<[u32; 4], String> {
        let (v, _) = self.tile_cmd(session, 20, &[4])?;
        Ok([v[0], v[1], v[2], v[3]])
    }

    fn set_hmxclk(&mut self, session: usize, enable: bool) -> Result<u32, String> {
        Device::set_hmxclk(self, session, enable)
    }

    fn free_last(&mut self, buf: Buf) -> Result<(), String> {
        if self.failed() {
            return Err("device failed or closed".into());
        }
        let mut err = [0 as c_char; ERR_LEN];
        let rc = unsafe {
            oxn_host_free_last(
                self.h,
                buf.session as c_int,
                buf.slot,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(format!(
                "oxn_host_free_last(s={}, slot={}): {}",
                buf.session,
                buf.slot,
                err_text(&err)
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod attn_device_tests {
    use super::*;
    use crate::{AttnFlags, BatchCmd, BatchOp, ATTN_GATE_NONE};

    fn rng(s: &mut u32) -> u32 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *s = x;
        x
    }

    fn rand_f(s: &mut u32, scale: f32) -> f32 {
        let u = (rng(s) >> 8) as f32 * (1.0 / 16_777_216.0);
        (2.0 * u - 1.0) * scale
    }

    fn f32_to_f16(f: f32) -> u16 {
        let x = f.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let exp = ((x >> 23) & 0xff) as i32;
        let man = x & 0x7f_ffff;
        if exp == 0xff {
            return if man != 0 {
                sign | 0x7e00
            } else {
                sign | 0x7c00
            };
        }
        let e = exp - 127 + 15;
        if e >= 31 {
            return sign | 0x7c00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = man | 0x80_0000;
            let shift = (14 - e) as u32;
            let mut hm = m >> shift;
            let rem = m & ((1u32 << shift) - 1);
            let half = 1u32 << (shift - 1);
            if rem > half || (rem == half && hm & 1 != 0) {
                hm += 1;
            }
            return sign | hm as u16;
        }
        let hm = man >> 13;
        let rem = man & 0x1fff;
        let mut h = sign | ((e as u16) << 10) | hm as u16;
        if rem > 0x1000 || (rem == 0x1000 && hm & 1 != 0) {
            h += 1;
        }
        h
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h as u32) & 0x8000) << 16;
        let e = ((h >> 10) & 0x1f) as u32;
        let m = (h & 0x3ff) as u32;
        let bits = if e == 0 {
            if m == 0 {
                sign
            } else {
                let mut mm = m;
                let mut ex: u32 = 113;
                while mm & 0x400 == 0 {
                    mm <<= 1;
                    ex -= 1;
                }
                sign | (ex << 23) | ((mm & 0x3ff) << 13)
            }
        } else if e == 31 {
            sign | 0x7f80_0000 | (m << 13)
        } else {
            sign | ((e + 112) << 23) | (m << 13)
        };
        f32::from_bits(bits)
    }

    fn round_4k(n: usize) -> usize {
        n.div_ceil(4096) * 4096
    }

    fn tile_idx(m: usize, k: usize) -> usize {
        ((m % 32) >> 1) * 64 + 2 * (k % 32) + ((m % 32) & 1)
    }

    #[test]
    #[ignore = "attended Hexagon v73 FIFO and wraparound ABBA"]
    fn independent_gemm_fifo() {
        let mut d = Device::open(1).unwrap();
        d.prefill_stream(true);
        assert!(d.stream_ready(0));
        let x = d.alloc(0, 65536).unwrap();
        let w = d.alloc(0, 524288).unwrap();
        write_u16_buf(&x, 0, &vec![0x3000; 32768]);
        write_u16_buf(&w, 0, &vec![0x3000; 262144]);
        let ys: Vec<_> = (0..8).map(|_| d.alloc(0, 65536).unwrap()).collect();
        let args = |i: usize| crate::GemmArgs {
            x_slot: x.slot,
            w_slot: w.slot,
            y_slot: ys[i].slot,
            t: 64,
            k: 512,
            o: 512,
            flags: crate::GF_YCOL,
            ..Default::default()
        };
        d.gemm(0, &args(0)).unwrap();
        let reference = read_u16_buf(&ys[0], 0, 32768);
        assert!(reference.iter().all(|&x| x == 0x4800));
        d.stream_submit_gemm(0, &args(0)).unwrap();
        assert!(d.stream_submit_gemm(0, &args(0)).is_err());
        let mut reads_pending = args(1);
        reads_pending.x_slot = ys[0].slot;
        assert!(d.stream_submit_gemm(0, &reads_pending).is_err());
        let mut overwrites_input = args(1);
        overwrites_input.y_slot = x.slot;
        overwrites_input.x_slot = ys[1].slot;
        assert!(d.stream_submit_gemm(0, &overwrites_input).is_err());
        d.stream_submit_gemm(0, &args(1)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(80));
        d.stream_wait_stats(0).unwrap();
        assert!(!d.stream_ready(0));
        d.stream_wait_stats(0).unwrap();
        for depth in [1, 8, 8, 1] {
            for y in &ys {
                write_u16_buf(y, 0, &vec![0; 32768]);
            }
            let start = std::time::Instant::now();
            for i in (0..512).step_by(depth) {
                for j in 0..depth {
                    d.stream_submit_gemm(0, &args((i + j) % 8)).unwrap();
                }
                for _ in 0..depth {
                    d.stream_wait_stats(0).unwrap();
                }
            }
            println!("depth={depth} us={}", start.elapsed().as_micros());
            assert!(d.stream_ready(0));
            for y in &ys {
                assert_eq!(read_u16_buf(y, 0, 32768), reference);
            }
        }
        d.prefill_stream(false);
    }

    fn write_u16_buf(buf: &Buf, off: usize, src: &[u16]) {
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr() as *const u8,
                buf.ptr.add(off),
                src.len() * 2,
            );
        }
    }

    fn read_u16_buf(buf: &Buf, off: usize, len: usize) -> Vec<u16> {
        let mut out = vec![0u16; len];
        unsafe {
            std::ptr::copy_nonoverlapping(buf.ptr.add(off), out.as_mut_ptr() as *mut u8, len * 2);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_attn_token_d(
        q: &[u16],
        gate: Option<&[u16]>,
        k: &[u16],
        v: &[u16],
        nq: usize,
        nkv: usize,
        hq: usize,
        hkv: usize,
        q_pos0: usize,
        kv_stride: usize,
        d: usize,
        scale: f32,
        causal: bool,
        t: usize,
    ) -> Vec<f32> {
        let gqa = hq / hkv;
        let valid_end = if causal {
            (q_pos0 + t + 1).min(nkv)
        } else {
            nkv
        };
        let mut out = vec![0.0f32; hq * d];
        let mut scores = vec![0.0f32; valid_end];
        let mut qf = vec![0.0f32; d];
        let mut acc = vec![0.0f32; d];
        for hkv_i in 0..hkv {
            for g in 0..gqa {
                let h = hkv_i * gqa + g;
                let q_row = ((hkv_i * nq + t) * gqa + g) * d;
                for dim in 0..d {
                    qf[dim] = f16_to_f32(q[q_row + dim]);
                }
                let mut m = f32::NEG_INFINITY;
                for (j, sj) in scores.iter_mut().enumerate() {
                    let k_row = hkv_i * kv_stride + j * d;
                    let mut dot = 0.0f32;
                    for dim in 0..d {
                        dot += qf[dim] * f16_to_f32(k[k_row + dim]);
                    }
                    let s = dot * scale;
                    *sj = s;
                    if s > m {
                        m = s;
                    }
                }
                acc.fill(0.0);
                let mut l = 0.0f32;
                for (j, &s) in scores.iter().enumerate() {
                    let p = (s - m).exp();
                    l += p;
                    let v_row = hkv_i * kv_stride + j * d;
                    for dim in 0..d {
                        acc[dim] += p * f16_to_f32(v[v_row + dim]);
                    }
                }
                let inv_l = 1.0 / l;
                for dim in 0..d {
                    let mut val = acc[dim] * inv_l;
                    if let Some(gs) = gate {
                        let gv = f16_to_f32(gs[q_row + dim]);
                        val *= 1.0 / (1.0 + (-gv).exp());
                    }
                    out[h * d + dim] = val;
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_attn_token(
        q: &[u16],
        gate: Option<&[u16]>,
        k: &[u16],
        v: &[u16],
        nq: usize,
        nkv: usize,
        hq: usize,
        hkv: usize,
        q_pos0: usize,
        kv_stride: usize,
        scale: f32,
        causal: bool,
        t: usize,
    ) -> Vec<f32> {
        ref_attn_token_d(
            q, gate, k, v, nq, nkv, hq, hkv, q_pos0, kv_stride, 128, scale, causal, t,
        )
    }

    fn quantize_q8_0_rows(src_f16: &[u16], d: usize) -> (Vec<u8>, Vec<u16>) {
        let nrows = src_f16.len() / d;
        let nb = d / 32;
        let row_b = nb * 34;
        let mut q8 = vec![0u8; nrows * row_b];
        let mut deq_f16 = vec![0u16; src_f16.len()];
        for r in 0..nrows {
            for bi in 0..nb {
                let mut amax = 0.0f32;
                let mut vals = [0.0f32; 32];
                for j in 0..32 {
                    let v = f16_to_f32(src_f16[r * d + bi * 32 + j]);
                    vals[j] = v;
                    amax = amax.max(v.abs());
                }
                let dh = f32_to_f16(amax / 127.0);
                let df = f16_to_f32(dh);
                let inv = if df > 0.0 { 1.0 / df } else { 0.0 };
                let off = r * row_b + bi * 34;
                q8[off..off + 2].copy_from_slice(&dh.to_le_bytes());
                for j in 0..32 {
                    let q = (vals[j] * inv).round().clamp(-127.0, 127.0) as i8;
                    q8[off + 2 + j] = q as u8;
                    deq_f16[r * d + bi * 32 + j] = f32_to_f16((q as f32) * df);
                }
            }
        }
        (q8, deq_f16)
    }

    fn compare_metrics(got: &[f32], exp: &[f32]) -> (f64, f32, f64) {
        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        let mut max_abs = 0.0f32;
        let mut sum_abs = 0.0f64;
        for (&a, &b) in got.iter().zip(exp.iter()) {
            let af = a as f64;
            let bf = b as f64;
            dot += af * bf;
            n1 += af * af;
            n2 += bf * bf;
            let diff = (a - b).abs();
            if diff > max_abs {
                max_abs = diff;
            }
            sum_abs += diff as f64;
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        (cos, max_abs, sum_abs / got.len() as f64)
    }

    #[test]
    #[ignore]
    fn wave10_live_hexagon_v73_accuracy_and_bench() {
        let mut dev = Device::open(1).expect("Device::open(1) failed");
        assert!(
            dev.has_attn(),
            "loaded DSP skeleton does not advertise OXN_CAP_ATTN"
        );
        eprintln!(
            "[Wave10] Opened Hexagon v73 CDSP: vtcm={} KiB, has_attn={}",
            dev.vtcm_bytes() >> 10,
            dev.has_attn()
        );

        let d = 128usize;
        let scale = 1.0f32 / (d as f32).sqrt();

        // 1. Accuracy sweep across MiniCPM5 (GQA=16), Nanbeige (GQA=6), q_pos0>0, gated, fast_exp, non-aligned tail!
        struct AccCase {
            name: &'static str,
            nq: usize,
            nkv: usize,
            hq: usize,
            hkv: usize,
            q_pos0: usize,
            kv_stride_tok: usize,
            flags: AttnFlags,
            min_cos: f64,
        }
        let acc_cases = [
            AccCase {
                name: "MiniCPM5_GQA16_1024_causal",
                nq: 1024,
                nkv: 1024,
                hq: 32,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99995,
            },
            AccCase {
                name: "MiniCPM5_GQA16_1024of2048_pos1024",
                nq: 1024,
                nkv: 2048,
                hq: 32,
                hkv: 2,
                q_pos0: 1024,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99995,
            },
            AccCase {
                name: "MiniCPM5_GQA16_2048_causal",
                nq: 2048,
                nkv: 2048,
                hq: 32,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99995,
            },
            AccCase {
                name: "MiniCPM5_GQA16_2048_causal_FAST_EXP",
                nq: 2048,
                nkv: 2048,
                hq: 32,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL | AttnFlags::FAST_EXP,
                min_cos: 0.99995,
            },
            AccCase {
                name: "MiniCPM5_GQA16_2048_causal_GATED",
                nq: 2048,
                nkv: 2048,
                hq: 32,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL | AttnFlags::GATED,
                min_cos: 0.99995,
            },
            AccCase {
                name: "MiniCPM5_GQA16_tail_37x513_HMX_TILES",
                nq: 37,
                nkv: 513,
                hq: 32,
                hkv: 2,
                q_pos0: 476,
                kv_stride_tok: 576,
                flags: AttnFlags::CAUSAL | AttnFlags::GATED | AttnFlags::OUT_HMX_TILES,
                min_cos: 0.99995,
            },
            AccCase {
                name: "Nanbeige_GQA6_1024of2048_pos1024",
                nq: 1024,
                nkv: 2048,
                hq: 24,
                hkv: 4,
                q_pos0: 1024,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99995,
            },
            AccCase {
                name: "Nanbeige_GQA6_2048_causal",
                nq: 2048,
                nkv: 2048,
                hq: 24,
                hkv: 4,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99995,
            },
            AccCase {
                name: "Nanbeige_GQA6_tail_73x513_HMX_TILES",
                nq: 73,
                nkv: 513,
                hq: 24,
                hkv: 4,
                q_pos0: 440,
                kv_stride_tok: 576,
                flags: AttnFlags::CAUSAL | AttnFlags::OUT_HMX_TILES,
                min_cos: 0.99995,
            },
            AccCase {
                name: "MiniCPM5_GQA16_stream_16x8320",
                nq: 16,
                nkv: 8320,
                hq: 32,
                hkv: 2,
                q_pos0: 8304,
                kv_stride_tok: 8320,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99995,
            },
        ];

        for (ci, c) in acc_cases.iter().enumerate() {
            let mut seed = 0x2026_0001u32 + ci as u32 * 7919;
            let kv_stride = c.kv_stride_tok * d;
            let q_len = c.nq * c.hq * d;
            let kv_len = (c.hkv - 1) * kv_stride + c.nkv * d;
            let q_vals: Vec<u16> = (0..q_len)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.7)))
                .collect();
            let gated = c.flags.contains(AttnFlags::GATED);
            let out_tiles = c.flags.contains(AttnFlags::OUT_HMX_TILES);
            let g_vals: Vec<u16> = if gated {
                (0..q_len)
                    .map(|_| f32_to_f16(rand_f(&mut seed, 2.0)))
                    .collect()
            } else {
                Vec::new()
            };
            let k_vals: Vec<u16> = (0..kv_len)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.7)))
                .collect();
            let v_vals: Vec<u16> = (0..kv_len)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.7)))
                .collect();

            let q_bytes = q_len * 2;
            let gate_off = ((q_bytes + 127) & !127) as u32;
            let qb = dev
                .alloc(
                    0,
                    round_4k(if gated {
                        gate_off as usize + q_bytes
                    } else {
                        q_bytes
                    }),
                )
                .unwrap();
            let kv_bytes = kv_len * 2;
            let v_off = ((kv_bytes + 127) & !127) as u32;
            let kvb = dev.alloc(0, round_4k(v_off as usize + kv_bytes)).unwrap();
            let t_out = if out_tiles { (c.nq + 31) & !31 } else { c.nq };
            let ob = dev.alloc(0, round_4k(t_out * c.hq * d * 2)).unwrap();

            write_u16_buf(&qb, 0, &q_vals);
            if gated {
                write_u16_buf(&qb, gate_off as usize, &g_vals);
            }
            write_u16_buf(&kvb, 0, &k_vals);
            write_u16_buf(&kvb, v_off as usize, &v_vals);
            unsafe { std::ptr::write_bytes(ob.ptr, 0xaa, ob.len) };

            let params = AttnParams {
                q_slot: qb.slot,
                q_off: 0,
                kv_slot: kvb.slot,
                k_off: 0,
                v_off,
                o_slot: ob.slot,
                o_off: 0,
                gate_off: if gated { gate_off } else { ATTN_GATE_NONE },
                nq: c.nq as u32,
                nkv: c.nkv as u32,
                hq: c.hq as u32,
                hkv: c.hkv as u32,
                q_pos0: c.q_pos0 as u32,
                kv_head_stride_elems: kv_stride as u32,
                scale_f32_bits: scale.to_bits(),
                flags: c.flags,
                head_dim: d as u32,
            };

            // Warmup + timed runs for latency
            let _ = dev.attn(0, &params).unwrap();
            let mut dsp_us_runs = Vec::new();
            let mut wall_ms_runs = Vec::new();
            let mut last_st = GemmStats::default();
            for _ in 0..5 {
                let st = dev.attn(0, &params).unwrap();
                dsp_us_runs.push(st.dsp_us);
                wall_ms_runs.push(st.wall_s * 1e3);
                last_st = st;
            }
            dsp_us_runs.sort_unstable();
            wall_ms_runs.sort_by(|a, b| a.total_cmp(b));
            let med_dsp_ms = dsp_us_runs[2] as f64 / 1e3;
            let min_dsp_ms = dsp_us_runs[0] as f64 / 1e3;
            let med_wall_ms = wall_ms_runs[2];

            // Compute exact causal FLOPs: 4 * Hq * D * sum_{t} valid_keys(t)
            let causal = c.flags.contains(AttnFlags::CAUSAL);
            let total_pairs: u64 = (0..c.nq)
                .map(|t| if causal { (c.q_pos0 + t + 1).min(c.nkv) } else { c.nkv } as u64)
                .sum();
            let flops = 4.0 * (c.hq as f64) * (d as f64) * (total_pairs as f64);
            let tflops = flops / (med_dsp_ms * 1e9);

            // Accuracy check against exact FP32 reference (sample evenly up to 64 tokens + first/last)
            let raw_o = read_u16_buf(&ob, 0, t_out * c.hq * d);
            let nkt = c.hq * (d / 32);
            if out_tiles {
                for t in c.nq..t_out {
                    for h in 0..c.hq {
                        for dim in 0..d {
                            let rt = t / 32;
                            let kt = h * (d / 32) + dim / 32;
                            let v = raw_o[(rt * nkt + kt) * 1024 + tile_idx(t % 32, dim % 32)];
                            assert_eq!(v, 0, "non-zero pad row at t={t} h={h} dim={dim}");
                        }
                    }
                }
            }
            let mut check_tokens: Vec<usize> = if c.nq <= 64 {
                (0..c.nq).collect()
            } else {
                let step = c.nq / 32;
                let mut v: Vec<usize> = (0..c.nq).step_by(step).collect();
                if *v.last().unwrap() != c.nq - 1 {
                    v.push(c.nq - 1);
                }
                v
            };
            check_tokens.sort_unstable();
            check_tokens.dedup();
            let mut got_f32 = Vec::with_capacity(check_tokens.len() * c.hq * d);
            let mut exp_f32 = Vec::with_capacity(check_tokens.len() * c.hq * d);
            for &t in &check_tokens {
                let ref_t = ref_attn_token(
                    &q_vals,
                    if gated { Some(&g_vals) } else { None },
                    &k_vals,
                    &v_vals,
                    c.nq,
                    c.nkv,
                    c.hq,
                    c.hkv,
                    c.q_pos0,
                    kv_stride,
                    scale,
                    causal,
                    t,
                );
                exp_f32.extend_from_slice(&ref_t);
                for h in 0..c.hq {
                    for dim in 0..d {
                        let bits = if out_tiles {
                            let rt = t / 32;
                            let kt = h * (d / 32) + dim / 32;
                            raw_o[(rt * nkt + kt) * 1024 + tile_idx(t % 32, dim % 32)]
                        } else {
                            raw_o[(t * c.hq + h) * d + dim]
                        };
                        got_f32.push(f16_to_f32(bits));
                    }
                }
            }
            let (cos, max_abs, mean_abs) = compare_metrics(&got_f32, &exp_f32);
            let hmx_pct = if last_st.pcycles > 0 {
                100.0 * last_st.hmx_pcycles as f64 / last_st.pcycles as f64
            } else {
                0.0
            };
            let s1_pct = if last_st.pcycles > 0 {
                100.0 * last_st.deq_pcycles as f64 / last_st.pcycles as f64
            } else {
                0.0
            };
            let mhz = if last_st.dsp_us > 0 {
                last_st.pcycles as f64 / last_st.dsp_us as f64
            } else {
                0.0
            };
            eprintln!(
                "[Wave10] {:38} | cos={:.7} max_abs={:.5} mean_abs={:.6} | dsp={:.3}ms (min {:.3}ms) wall={:.3}ms | {:.2} TFLOPS | HMX={:.1}% S1={:.1}% {:.0}MHz steps={}",
                c.name, cos, max_abs, mean_abs, med_dsp_ms, min_dsp_ms, med_wall_ms, tflops, hmx_pct, s1_pct, mhz, last_st.steps
            );
            assert!(
                cos >= c.min_cos,
                "{}: cos {:.7} < {:.5}",
                c.name,
                cos,
                c.min_cos
            );

            dev.free_last(ob).unwrap();
            dev.free_last(kvb).unwrap();
            dev.free_last(qb).unwrap();
        }

        // 2. Live OXN_OP_BATCH chain: Attn(GATED | OUT_HMX_TILES) -> Gemm(out_proj) in ONE RPC!
        {
            let (nq, nkv, hq, hkv, o_dim) = (512usize, 512usize, 32usize, 2usize, 2048usize);
            let k_out = hq * d; // 4096
            let mut seed = 0x9999_u32;
            let q_vals: Vec<u16> = (0..nq * k_out)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.6)))
                .collect();
            let g_vals: Vec<u16> = (0..nq * k_out)
                .map(|_| f32_to_f16(rand_f(&mut seed, 1.5)))
                .collect();
            let k_vals: Vec<u16> = (0..hkv * nkv * d)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.6)))
                .collect();
            let v_vals: Vec<u16> = (0..hkv * nkv * d)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.6)))
                .collect();
            let w_rm: Vec<u16> = (0..o_dim * k_out)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.05)))
                .collect();
            // Pack W[o_dim, k_out] -> HMX weight tiles [ot][kt]
            let nkt = k_out / 32;
            let mut w_tiles = vec![0u16; o_dim * k_out];
            for n in 0..o_dim {
                for kk in 0..k_out {
                    let tile = (n / 32) * nkt + kk / 32;
                    let wt_idx = ((kk % 32) >> 1) * 64 + 2 * (n % 32) + ((kk % 32) & 1);
                    w_tiles[tile * 1024 + wt_idx] = w_rm[n * k_out + kk];
                }
            }

            let q_bytes = q_vals.len() * 2;
            let gate_off = ((q_bytes + 127) & !127) as u32;
            let qb = dev.alloc(0, round_4k(gate_off as usize + q_bytes)).unwrap();
            let kv_bytes = k_vals.len() * 2;
            let v_off = ((kv_bytes + 127) & !127) as u32;
            let kvb = dev.alloc(0, round_4k(v_off as usize + kv_bytes)).unwrap();
            let ob = dev.alloc(0, round_4k(nq * k_out * 2)).unwrap();
            let wb = dev.alloc(0, round_4k(w_tiles.len() * 2)).unwrap();
            let yb_batch = dev.alloc(0, round_4k(nq * o_dim * 2)).unwrap();
            let yb_solo = dev.alloc(0, round_4k(nq * o_dim * 2)).unwrap();
            let cb = dev.alloc(0, 4096).unwrap();

            write_u16_buf(&qb, 0, &q_vals);
            write_u16_buf(&qb, gate_off as usize, &g_vals);
            write_u16_buf(&kvb, 0, &k_vals);
            write_u16_buf(&kvb, v_off as usize, &v_vals);
            write_u16_buf(&wb, 0, &w_tiles);

            let attn_p = AttnParams {
                q_slot: qb.slot,
                q_off: 0,
                kv_slot: kvb.slot,
                k_off: 0,
                v_off,
                o_slot: ob.slot,
                o_off: 0,
                gate_off,
                nq: nq as u32,
                nkv: nkv as u32,
                hq: hq as u32,
                hkv: hkv as u32,
                q_pos0: 0,
                kv_head_stride_elems: (nkv * d) as u32,
                scale_f32_bits: scale.to_bits(),
                flags: AttnFlags::CAUSAL | AttnFlags::GATED | AttnFlags::OUT_HMX_TILES,
                head_dim: d as u32,
            };
            let gemm_a = GemmArgs {
                x_slot: ob.slot,
                x_off: 0,
                w_slot: wb.slot,
                w_off: 0,
                y_slot: yb_batch.slot,
                y_off: 0,
                t: nq as u32,
                k: k_out as u32,
                o: o_dim as u32,
                flags: 0,
                r: 0,
                c: 0,
            };
            let cmds: [BatchCmd; 2] = [BatchOp::Attn(attn_p).into(), BatchOp::Gemm(gemm_a).into()];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    cmds.as_ptr() as *const u8,
                    cb.ptr,
                    std::mem::size_of_val(&cmds),
                );
            }
            let st_batch = dev
                .batch(
                    0,
                    &BatchArgs {
                        cmd_slot: cb.slot,
                        cmd_off: 0,
                        count: 2,
                        flags: 0,
                    },
                )
                .unwrap();

            // Standalone comparison: exact bit-for-bit match!
            dev.attn(0, &attn_p).unwrap();
            dev.gemm(
                0,
                &GemmArgs {
                    y_slot: yb_solo.slot,
                    ..gemm_a
                },
            )
            .unwrap();
            let got_b = read_u16_buf(&yb_batch, 0, nq * o_dim);
            let got_s = read_u16_buf(&yb_solo, 0, nq * o_dim);
            assert_eq!(got_b, got_s, "OXN_OP_BATCH Attn->out_proj not bit-exact");

            // Also verify chained output against F32 reference of token 0 & token 511!
            let not_o = o_dim / 32;
            let mut got_f = Vec::new();
            let mut exp_f = Vec::new();
            for &t in &[0usize, 255, 511] {
                let attn_t = ref_attn_token(
                    &q_vals,
                    Some(&g_vals),
                    &k_vals,
                    &v_vals,
                    nq,
                    nkv,
                    hq,
                    hkv,
                    0,
                    nkv * d,
                    scale,
                    true,
                    t,
                );
                for o_i in 0..o_dim {
                    let mut acc = 0.0f32;
                    for kk in 0..k_out {
                        acc += attn_t[kk] * f16_to_f32(w_rm[o_i * k_out + kk]);
                    }
                    exp_f.push(acc);
                    let tile = (t / 32) * not_o + o_i / 32;
                    got_f.push(f16_to_f32(got_b[tile * 1024 + tile_idx(t % 32, o_i % 32)]));
                }
            }
            let (cos, max_abs, mean_abs) = compare_metrics(&got_f, &exp_f);
            eprintln!(
                "[Wave10] BATCH Attn(512,GATED,HMX_TILES)->out_proj(4096->2048): bit-exact vs solo, ref cos={:.7} max_abs={:.5} mean_abs={:.6} dsp={:.3}ms",
                cos, max_abs, mean_abs, st_batch.dsp_us as f64 / 1e3
            );
            assert!(
                cos >= 0.99995,
                "chained Attn->out_proj cos {:.7} < 0.99995",
                cos
            );

            dev.free_last(cb).unwrap();
            dev.free_last(yb_solo).unwrap();
            dev.free_last(yb_batch).unwrap();
            dev.free_last(wb).unwrap();
            dev.free_last(ob).unwrap();
            dev.free_last(kvb).unwrap();
            dev.free_last(qb).unwrap();
        }
    }

    #[test]
    #[ignore]
    fn wave10b_live_hexagon_v73_accuracy_and_bench() {
        let mut dev = Device::open(1).expect("Device::open(1) failed");
        assert!(
            dev.has_attn_v2(),
            "loaded DSP skeleton does not advertise OXN_CAP_ATTN_V2"
        );
        eprintln!(
            "[Wave10B] Opened Hexagon v73 CDSP: vtcm={} KiB, has_attn={}, has_attn_v2={}",
            dev.vtcm_bytes() >> 10,
            dev.has_attn(),
            dev.has_attn_v2()
        );

        struct Case {
            name: &'static str,
            d: usize,
            nq: usize,
            nkv: usize,
            hq: usize,
            hkv: usize,
            q_pos0: usize,
            kv_stride_tok: usize,
            flags: AttnFlags,
            min_cos: f64,
        }
        let cases = [
            Case {
                name: "MiniCPM5_GQA16_2048_causal_F16",
                d: 128,
                nq: 2048,
                nkv: 2048,
                hq: 32,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99999,
            },
            Case {
                name: "MiniCPM5_GQA16_2048_causal_GATED",
                d: 128,
                nq: 2048,
                nkv: 2048,
                hq: 32,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL | AttnFlags::GATED,
                min_cos: 0.99999,
            },
            Case {
                name: "MiniCPM5_GQA16_2048_causal_GATED_TILES",
                d: 128,
                nq: 2048,
                nkv: 2048,
                hq: 32,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL | AttnFlags::GATED | AttnFlags::OUT_HMX_TILES,
                min_cos: 0.99999,
            },
            Case {
                name: "MiniCPM5_GQA16_2048_causal_KV_Q8",
                d: 128,
                nq: 2048,
                nkv: 2048,
                hq: 32,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL | AttnFlags::KV_Q8,
                min_cos: 0.99999,
            },
            Case {
                name: "MiniCPM5_GQA16_2048_causal_GATED_Q8",
                d: 128,
                nq: 2048,
                nkv: 2048,
                hq: 32,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL | AttnFlags::GATED | AttnFlags::KV_Q8,
                min_cos: 0.99999,
            },
            Case {
                name: "Nanbeige_GQA6_2048_causal_F16",
                d: 128,
                nq: 2048,
                nkv: 2048,
                hq: 24,
                hkv: 4,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99999,
            },
            Case {
                name: "Nanbeige_GQA6_2048_causal_KV_Q8",
                d: 128,
                nq: 2048,
                nkv: 2048,
                hq: 24,
                hkv: 4,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL | AttnFlags::KV_Q8,
                min_cos: 0.99999,
            },
            Case {
                name: "Qwen4_QSA_GQA8_D256_2048_causal_F16",
                d: 256,
                nq: 2048,
                nkv: 2048,
                hq: 16,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99999,
            },
            Case {
                name: "Qwen4_QSA_GQA8_D256_2048_causal_KV_Q8",
                d: 256,
                nq: 2048,
                nkv: 2048,
                hq: 16,
                hkv: 2,
                q_pos0: 0,
                kv_stride_tok: 2048,
                flags: AttnFlags::CAUSAL | AttnFlags::KV_Q8,
                min_cos: 0.99999,
            },
            Case {
                name: "Qwen4_QSA_GQA8_D256_tail_37x513_Q8_TL",
                d: 256,
                nq: 37,
                nkv: 513,
                hq: 16,
                hkv: 2,
                q_pos0: 476,
                kv_stride_tok: 576,
                flags: AttnFlags::CAUSAL | AttnFlags::KV_Q8 | AttnFlags::OUT_HMX_TILES,
                min_cos: 0.99999,
            },
            Case {
                name: "Qwen4_QSA_GQA8_D256_stream_32x8320",
                d: 256,
                nq: 32,
                nkv: 8320,
                hq: 16,
                hkv: 2,
                q_pos0: 8288,
                kv_stride_tok: 8320,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99999,
            },
            Case {
                name: "MiniCPM5_GQA16_stream_16x8320",
                d: 128,
                nq: 16,
                nkv: 8320,
                hq: 32,
                hkv: 2,
                q_pos0: 8304,
                kv_stride_tok: 8320,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99999,
            },
            Case {
                name: "MiniCPM5_GQA16_stream3_32x16384_F16",
                d: 128,
                nq: 32,
                nkv: 16384,
                hq: 32,
                hkv: 2,
                q_pos0: 16352,
                kv_stride_tok: 16384,
                flags: AttnFlags::CAUSAL,
                min_cos: 0.99998,
            },
            Case {
                name: "MiniCPM5_GQA16_stream3_32x16384_Q8",
                d: 128,
                nq: 32,
                nkv: 16384,
                hq: 32,
                hkv: 2,
                q_pos0: 16352,
                kv_stride_tok: 16384,
                flags: AttnFlags::CAUSAL | AttnFlags::KV_Q8,
                min_cos: 0.99998,
            },
        ];

        for (ci, c) in cases.iter().enumerate() {
            let d = c.d;
            let scale = 1.0f32 / (d as f32).sqrt();
            let mut seed = 0x2026_10b0u32 + ci as u32 * 7919;
            let gated = c.flags.contains(AttnFlags::GATED);
            let kv_q8 = c.flags.contains(AttnFlags::KV_Q8);
            let out_tiles = c.flags.contains(AttnFlags::OUT_HMX_TILES);
            let causal = c.flags.contains(AttnFlags::CAUSAL);

            let q_len = c.nq * c.hq * d;
            let q_vals: Vec<u16> = (0..q_len)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.7)))
                .collect();
            let g_vals: Vec<u16> = if gated {
                (0..q_len)
                    .map(|_| f32_to_f16(rand_f(&mut seed, 2.0)))
                    .collect()
            } else {
                Vec::new()
            };

            let q_bytes = q_len * 2;
            let gate_off = ((q_bytes + 127) & !127) as u32;
            let qb = dev
                .alloc(
                    0,
                    round_4k(if gated {
                        gate_off as usize + q_bytes
                    } else {
                        q_bytes
                    }),
                )
                .unwrap();
            write_u16_buf(&qb, 0, &q_vals);
            if gated {
                write_u16_buf(&qb, gate_off as usize, &g_vals);
            }

            let kv_ref_stride = c.nkv * d;
            let k_f16_all: Vec<u16> = (0..c.hkv * kv_ref_stride)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.7)))
                .collect();
            let v_f16_all: Vec<u16> = (0..c.hkv * kv_ref_stride)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.7)))
                .collect();

            let (kv_head_stride, kvb, v_off, k_ref, v_ref) = if kv_q8 {
                let row_b = crate::attn_kv_q8_row_bytes(d as u32) as usize;
                let stride_b =
                    crate::attn_kv_q8_head_stride_bytes(c.kv_stride_tok as u32, d as u32) as usize;
                let kv_bytes = (c.hkv - 1) * stride_b + c.nkv * row_b;
                let v_off = ((kv_bytes + 127) & !127) as u32;
                let kvb = dev.alloc(0, round_4k(v_off as usize + kv_bytes)).unwrap();
                let mut k_deq = vec![0u16; c.hkv * kv_ref_stride];
                let mut v_deq = vec![0u16; c.hkv * kv_ref_stride];
                for hi in 0..c.hkv {
                    let (kq, kd) = quantize_q8_0_rows(
                        &k_f16_all[hi * kv_ref_stride..(hi + 1) * kv_ref_stride],
                        d,
                    );
                    let (vq, vd) = quantize_q8_0_rows(
                        &v_f16_all[hi * kv_ref_stride..(hi + 1) * kv_ref_stride],
                        d,
                    );
                    k_deq[hi * kv_ref_stride..(hi + 1) * kv_ref_stride].copy_from_slice(&kd);
                    v_deq[hi * kv_ref_stride..(hi + 1) * kv_ref_stride].copy_from_slice(&vd);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            kq.as_ptr(),
                            kvb.ptr.add(hi * stride_b),
                            kq.len(),
                        );
                        std::ptr::copy_nonoverlapping(
                            vq.as_ptr(),
                            kvb.ptr.add(v_off as usize + hi * stride_b),
                            vq.len(),
                        );
                    }
                }
                (stride_b as u32, kvb, v_off, k_deq, v_deq)
            } else {
                let stride_e = c.kv_stride_tok * d;
                let kv_bytes = ((c.hkv - 1) * stride_e + c.nkv * d) * 2;
                let v_off = ((kv_bytes + 127) & !127) as u32;
                let kvb = dev.alloc(0, round_4k(v_off as usize + kv_bytes)).unwrap();
                for hi in 0..c.hkv {
                    write_u16_buf(
                        &kvb,
                        hi * stride_e * 2,
                        &k_f16_all[hi * kv_ref_stride..(hi + 1) * kv_ref_stride],
                    );
                    write_u16_buf(
                        &kvb,
                        v_off as usize + hi * stride_e * 2,
                        &v_f16_all[hi * kv_ref_stride..(hi + 1) * kv_ref_stride],
                    );
                }
                (stride_e as u32, kvb, v_off, k_f16_all, v_f16_all)
            };

            let t_out = if out_tiles { (c.nq + 31) & !31 } else { c.nq };
            let ob = dev.alloc(0, round_4k(t_out * c.hq * d * 2)).unwrap();
            unsafe { std::ptr::write_bytes(ob.ptr, 0xaa, ob.len) };

            let params = AttnParams {
                q_slot: qb.slot,
                q_off: 0,
                kv_slot: kvb.slot,
                k_off: 0,
                v_off,
                o_slot: ob.slot,
                o_off: 0,
                gate_off: if gated { gate_off } else { ATTN_GATE_NONE },
                nq: c.nq as u32,
                nkv: c.nkv as u32,
                hq: c.hq as u32,
                hkv: c.hkv as u32,
                q_pos0: c.q_pos0 as u32,
                kv_head_stride_elems: kv_head_stride,
                scale_f32_bits: scale.to_bits(),
                flags: c.flags,
                head_dim: d as u32,
            };

            // Warmup + 5 timed runs
            let _ = dev.attn(0, &params).unwrap();
            let mut dsp_us_runs = Vec::new();
            let mut wall_ms_runs = Vec::new();
            let mut last_st = GemmStats::default();
            for _ in 0..5 {
                let st = dev.attn(0, &params).unwrap();
                dsp_us_runs.push(st.dsp_us);
                wall_ms_runs.push(st.wall_s * 1e3);
                last_st = st;
            }
            dsp_us_runs.sort_unstable();
            wall_ms_runs.sort_by(|a, b| a.total_cmp(b));
            let med_dsp_ms = dsp_us_runs[2] as f64 / 1e3;
            let min_dsp_ms = dsp_us_runs[0] as f64 / 1e3;
            let med_wall_ms = wall_ms_runs[2];

            let total_pairs: u64 = (0..c.nq)
                .map(|t| if causal { (c.q_pos0 + t + 1).min(c.nkv) } else { c.nkv } as u64)
                .sum();
            let flops = 4.0 * (c.hq as f64) * (d as f64) * (total_pairs as f64);
            let tflops = flops / (med_dsp_ms * 1e9);

            let raw_o = read_u16_buf(&ob, 0, t_out * c.hq * d);
            let nkt = c.hq * (d / 32);
            if out_tiles {
                for t in c.nq..t_out {
                    for h in 0..c.hq {
                        for dim in 0..d {
                            let rt = t / 32;
                            let kt = h * (d / 32) + dim / 32;
                            let v = raw_o[(rt * nkt + kt) * 1024 + tile_idx(t % 32, dim % 32)];
                            assert_eq!(v, 0, "non-zero pad row at t={t} h={h} dim={dim}");
                        }
                    }
                }
            }
            let mut check_tokens: Vec<usize> = if c.nq <= 32 {
                (0..c.nq).collect()
            } else {
                let step = c.nq / 16;
                let mut v: Vec<usize> = (0..c.nq).step_by(step).collect();
                if *v.last().unwrap() != c.nq - 1 {
                    v.push(c.nq - 1);
                }
                v
            };
            check_tokens.sort_unstable();
            check_tokens.dedup();
            let mut got_f32 = Vec::with_capacity(check_tokens.len() * c.hq * d);
            let mut exp_f32 = Vec::with_capacity(check_tokens.len() * c.hq * d);
            for &t in &check_tokens {
                let ref_t = ref_attn_token_d(
                    &q_vals,
                    if gated { Some(&g_vals) } else { None },
                    &k_ref,
                    &v_ref,
                    c.nq,
                    c.nkv,
                    c.hq,
                    c.hkv,
                    c.q_pos0,
                    kv_ref_stride,
                    d,
                    scale,
                    causal,
                    t,
                );
                exp_f32.extend_from_slice(&ref_t);
                for h in 0..c.hq {
                    for dim in 0..d {
                        let bits = if out_tiles {
                            let rt = t / 32;
                            let kt = h * (d / 32) + dim / 32;
                            raw_o[(rt * nkt + kt) * 1024 + tile_idx(t % 32, dim % 32)]
                        } else {
                            raw_o[(t * c.hq + h) * d + dim]
                        };
                        got_f32.push(f16_to_f32(bits));
                    }
                }
            }
            let (cos, max_abs, mean_abs) = compare_metrics(&got_f32, &exp_f32);
            let hmx_pct = if last_st.pcycles > 0 {
                100.0 * last_st.hmx_pcycles as f64 / last_st.pcycles as f64
            } else {
                0.0
            };
            let s1_pct = if last_st.pcycles > 0 {
                100.0 * last_st.deq_pcycles as f64 / last_st.pcycles as f64
            } else {
                0.0
            };
            let mhz = if last_st.dsp_us > 0 {
                last_st.pcycles as f64 / last_st.dsp_us as f64
            } else {
                0.0
            };
            eprintln!(
                "[Wave10B] {:38} | cos={:.7} max_abs={:.5} mean_abs={:.6} | dsp={:.3}ms (min {:.3}ms) wall={:.3}ms | {:.2} TFLOPS | R={} Ck={} HMX={:.1}% S1={:.1}% {:.0}MHz steps={}",
                c.name, cos, max_abs, mean_abs, med_dsp_ms, min_dsp_ms, med_wall_ms, tflops, last_st.r, last_st.c, hmx_pct, s1_pct, mhz, last_st.steps
            );
            assert!(
                cos >= c.min_cos,
                "{}: cos {:.7} < {:.5}",
                c.name,
                cos,
                c.min_cos
            );

            dev.free_last(ob).unwrap();
            dev.free_last(kvb).unwrap();
            dev.free_last(qb).unwrap();
        }
    }

    #[test]
    #[ignore = "requires an attended Hexagon device with YCOL support"]
    fn live_moe_ycol_bits() {
        use crate::{MoeDesc, MoeFfnArgs, MOE_KIND_Q4K_8X8, MOE_KIND_W4A8};
        let mut dev = Device::open(1).unwrap();
        let (k, ff) = (2048, 512);
        let mut seed = 97u32;
        let rows = [16usize, 3, 2];
        let total = rows.iter().sum::<usize>() * 32 * k;
        let xb = dev.alloc(0, total * 2).unwrap();
        let yb = dev.alloc(0, total * 2).unwrap();
        let db = dev.alloc(0, 4096).unwrap();
        let x: Vec<_> = (0..total)
            .map(|_| f32_to_f16(rand_f(&mut seed, 0.2)))
            .collect();
        write_u16_buf(&xb, 0, &x);
        let mut off = 0;
        for (i, &r) in rows.iter().enumerate() {
            // SAFETY: three aligned descriptors fit within the allocated page.
            unsafe {
                db.ptr
                    .cast::<MoeDesc>()
                    .add(i)
                    .write(MoeDesc::new(off, 0, off, r as u32));
            }
            off += (r * 32 * k * 2) as u32;
        }
        for kind in [MOE_KIND_Q4K_8X8, MOE_KIND_W4A8] {
            let mut weights = Vec::new();
            for (o, d) in [(ff, k), (ff, k), (k, ff)] {
                let (raw, reference) = build_q4k_8x8_matrix(o, d, &mut seed);
                if kind == MOE_KIND_W4A8 {
                    let start = weights.len();
                    weights.resize(start + crate::moe_matrix_bytes(kind, o as u32, d as u32), 0);
                    crate::wfmt::pack_moe_w4a8_from_f32(&mut weights[start..], &reference, o, d);
                } else {
                    weights.extend_from_slice(&raw);
                }
            }
            let wb = dev.alloc(0, weights.len().div_ceil(4096) * 4096).unwrap();
            // SAFETY: wb has enough space for this complete packed expert.
            unsafe {
                std::ptr::copy_nonoverlapping(weights.as_ptr(), wb.ptr, weights.len());
            }
            let mut args = MoeFfnArgs {
                x_slot: xb.slot,
                y_slot: yb.slot,
                d_slot: db.slot,
                w_slot: wb.slot,
                k: k as u32,
                ff: ff as u32,
                experts: rows.len() as u32,
                gate_kind: kind,
                down_kind: kind,
                ..Default::default()
            };
            dev.moe_ffn(0, &args).unwrap();
            let row = read_u16_buf(&yb, 0, total);
            assert!(row.windows(2).any(|w| w[0] != w[1]));
            args.flags = crate::MOE_F_YCOL;
            dev.moe_ffn(0, &args).unwrap();
            let col = read_u16_buf(&yb, 0, total);
            let mut base = 0;
            for count in rows {
                for r in 0..count {
                    for c in 0..k / 32 {
                        let i = base + (r * (k / 32) + c) * 1024;
                        let j = base + (c * count + r) * 1024;
                        assert_eq!(row[i..i + 1024], col[j..j + 1024]);
                    }
                }
                base += count * 32 * k;
            }
            dev.free_last(wb).unwrap();
        }
    }

    fn build_q4k_8x8_matrix(o: usize, k: usize, seed: &mut u32) -> (Vec<u8>, Vec<f32>) {
        let nb = k / 256;
        let nstrips = o / 32;
        let strip_b = 4 * nb * 1152;
        let mut raw = vec![0u8; nstrips * strip_b];
        let mut f32_out = vec![0f32; o * k];
        for ot in 0..nstrips {
            for g in 0..4 {
                for kb in 0..nb {
                    let b = &mut raw[ot * strip_b + (g * nb + kb) * 1152..][..1152];
                    let mut d_arr = [0f32; 8];
                    let mut m_arr = [0f32; 8];
                    for j in 0..8 {
                        let d = 0.0003 + (rng(seed) % 50) as f32 * 4e-6;
                        let dm = d * 7.5;
                        let dh = f32_to_f16(d);
                        let mh = f32_to_f16(dm);
                        b[2 * j..2 * j + 2].copy_from_slice(&dh.to_le_bytes());
                        b[16 + 2 * j..16 + 2 * j + 2].copy_from_slice(&mh.to_le_bytes());
                        d_arr[j] = f16_to_f32(dh);
                        m_arr[j] = f16_to_f32(mh);
                    }
                    // Pack 12-byte scales per sub-block ib in 0..8 matching deq_q45k_matrix_f32
                    for ib in 0..8 {
                        let mut s8 = [0u8; 8];
                        let mut m8 = [0u8; 8];
                        for j in 0..8 {
                            let v = (1 + (rng(seed) % 16)) as u8;
                            s8[j] = v;
                            m8[j] = v;
                        }
                        let sc = &mut b[32 + 12 * ib..32 + 12 * ib + 12];
                        for c in 0..4 {
                            sc[c] = (s8[c] & 63) | ((s8[c + 4] >> 4) << 6);
                            sc[4 + c] = (m8[c] & 63) | ((m8[c + 4] >> 4) << 6);
                            sc[8 + c] = (s8[c + 4] & 15) | ((m8[c + 4] & 15) << 4);
                        }
                    }
                    for sb in 0..4 {
                        for chunk in 0..4 {
                            for j in 0..8 {
                                for pos in 0..8 {
                                    let qlo = (rng(seed) & 0x0f) as u8;
                                    let qhi = (rng(seed) & 0x0f) as u8;
                                    b[128 + sb * 256 + chunk * 64 + j * 8 + pos] = qlo | (qhi << 4);
                                }
                            }
                        }
                    }
                    // Exact dequant reference
                    for j in 0..8 {
                        let row = ot * 32 + g * 8 + j;
                        for ib in 0..8 {
                            let sc = &b[32 + 12 * ib..32 + 12 * ib + 12];
                            let c = j & 3;
                            let sv = if j < 4 {
                                (sc[c] & 63) as u32
                            } else {
                                ((sc[8 + c] & 15) | ((sc[c] >> 6) << 4)) as u32
                            };
                            let mv = if j < 4 {
                                (sc[4 + c] & 63) as u32
                            } else {
                                ((sc[8 + c] >> 4) | ((sc[4 + c] >> 6) << 4)) as u32
                            };
                            let scale = d_arr[j] * sv as f32;
                            let minv = m_arr[j] * mv as f32;
                            let sb = ib >> 1;
                            let hi_nib = (ib & 1) != 0;
                            for kl in 0..32 {
                                let chunk = kl >> 3;
                                let pos = kl & 7;
                                let qbyte = b[128 + sb * 256 + chunk * 64 + j * 8 + pos];
                                let q = if hi_nib { qbyte >> 4 } else { qbyte & 0x0f } as u32;
                                f32_out[row * k + kb * 256 + ib * 32 + kl] =
                                    scale * q as f32 - minv;
                            }
                        }
                    }
                }
            }
        }
        (raw, f32_out)
    }

    fn build_lut4_iq4xs_matrix(o: usize, k: usize, seed: &mut u32) -> (Vec<u8>, Vec<f32>) {
        const LUT: [i8; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let nb = k / 256;
        let nstrips = o / 32;
        let strip_b = 8 * nb * 560;
        let mut raw = vec![0u8; nstrips * strip_b];
        let mut f32_out = vec![0f32; o * k];
        for ot in 0..nstrips {
            for g in 0..8 {
                for kb in 0..nb {
                    let b = &mut raw[ot * strip_b + (g * nb + kb) * 560..][..560];
                    let mut df = [0f32; 4];
                    for r in 0..4 {
                        df[r] = 0.00003 + (rng(seed) % 40) as f32 * 1e-6;
                        b[r * 4..r * 4 + 4].copy_from_slice(&df[r].to_le_bytes());
                    }
                    for ib in 0..8 {
                        let mut sc = [0f32; 4];
                        for r in 0..4 {
                            let s8 = (1 + (rng(seed) % 30)) as i8;
                            b[16 + ib * 4 + r] = s8 as u8;
                            sc[r] = df[r] * s8 as f32;
                        }
                        for chunk in 0..4 {
                            for pair in 0..2 {
                                for pos in 0..8 {
                                    let qlo = (rng(seed) & 0x0f) as u8;
                                    let qhi = (rng(seed) & 0x0f) as u8;
                                    b[48 + ib * 64 + chunk * 16 + pair * 8 + pos] =
                                        qlo | (qhi << 4);
                                    let kl = chunk * 8 + pos;
                                    let col = kb * 256 + ib * 32 + kl;
                                    let row0 = ot * 32 + g * 4 + pair;
                                    let row1 = ot * 32 + g * 4 + pair + 2;
                                    f32_out[row0 * k + col] = sc[pair] * LUT[qlo as usize] as f32;
                                    f32_out[row1 * k + col] =
                                        sc[pair + 2] * LUT[qhi as usize] as f32;
                                }
                            }
                        }
                    }
                }
            }
        }
        (raw, f32_out)
    }

    #[expect(clippy::needless_range_loop)]
    fn build_q6k_8x8_bytes_only(o: usize, k: usize, seed: &mut u32) -> Vec<u8> {
        let nb = k / 256;
        let nstrips = o / 32;
        let strip_b = 4 * nb * 1680;
        let mut raw = vec![0u8; nstrips * strip_b];
        for ot in 0..nstrips {
            for g in 0..4 {
                for kb in 0..nb {
                    let b = &mut raw[ot * strip_b + (g * nb + kb) * 1680..][..1680];
                    for r in 0..8 {
                        let dh = f32_to_f16(0.001 + (rng(seed) % 50) as f32 * 2e-5);
                        b[r * 2..r * 2 + 2].copy_from_slice(&dh.to_le_bytes());
                    }
                    for i in 16..1680 {
                        b[i] = (rng(seed) & 0x3f) as u8;
                    }
                }
            }
        }
        raw
    }

    // The second Nanbeige edit microbatch has 524 live rows padded to 17 HMX
    // tiles. Keep the three gate/up and three down projections in one RPC,
    // as in NpuCtx::swiglu_down_inner. A stale weight group can be finite.
    #[test]
    #[ignore = "requires an attended v73 CDSP and the candidate skeleton"]
    fn nanbeige_q6k_replay_is_bit_exact() {
        use crate::{BatchArgs, BatchCmd, GemmArgs, GF_Q6K, GF_SWIGLU, GF_YCOL};

        const T: usize = 544;
        const K: usize = 3072;
        const FF: usize = 3584;
        let mut dev = Device::open(1).unwrap();
        let mut seed = 0x7212;
        let x = dev.alloc(0, T * K * 2).unwrap();
        let y = dev.alloc(0, 3 * T * (K + FF) * 2).unwrap();
        let cmd = dev.alloc(0, 4096).unwrap();
        let input: Vec<_> = (0..T * K)
            .map(|_| f32_to_f16(rand_f(&mut seed, 0.01)))
            .collect();
        write_u16_buf(&x, 0, &input);
        let mut commands = Vec::new();
        for (k, o, flags) in [(K, 2 * FF, GF_SWIGLU), (FF, K, GF_YCOL)] {
            let raw = build_q6k_8x8_bytes_only(o, k, &mut seed);
            let weights: Vec<_> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_le_bytes)
                .collect();
            let w = dev.alloc(0, round_4k(raw.len())).unwrap();
            write_u16_buf(&w, 0, &weights);
            for chunk in 0..3 {
                let mid = ((3 * K + chunk * FF) * T * 2) as u32;
                let gate = flags == GF_SWIGLU;
                let g = BatchCmd::gemm(&GemmArgs {
                    x_slot: if gate { x.slot } else { y.slot },
                    x_off: if gate { 0 } else { mid },
                    w_slot: w.slot,
                    y_slot: y.slot,
                    y_off: if gate {
                        mid
                    } else {
                        (chunk * K * T * 2) as u32
                    },
                    t: T as u32,
                    k: k as u32,
                    o: o as u32,
                    flags: GF_Q6K | flags,
                    c: 4,
                    ..Default::default()
                });
                for word in [g.op, g.ver].into_iter().chain(g.a) {
                    commands.extend([word as u16, (word >> 16) as u16]);
                }
            }
        }
        write_u16_buf(&cmd, 0, &commands);
        let args = BatchArgs {
            cmd_slot: cmd.slot,
            cmd_off: 0,
            count: 6,
            flags: 0,
        };
        dev.batch(0, &args).unwrap();
        let expected = read_u16_buf(&y, 0, 3 * T * (K + FF));
        assert!(expected.iter().all(|v| v & 0x7c00 != 0x7c00));
        for pass in 1..=2048 {
            dev.batch(0, &args).unwrap();
            let got = read_u16_buf(&y, 0, expected.len());
            if let Some(i) = got.iter().zip(&expected).position(|(a, b)| a != b) {
                panic!(
                    "Q6_K replay {pass} changed word {i} from {} to {}",
                    expected[i], got[i]
                );
            }
        }
    }

    #[test]
    #[ignore]
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn wave11_live_hexagon_v73_accuracy_and_bench() {
        use crate::{
            moe_matrix_bytes, w8a8_weight_bytes, BatchArgs, BatchCmd, GemmArgs, GemmW8a8Args,
            MoeDesc, MoeFfnArgs, GF_Q6K, GF_SWIGLU, GF_W8, GF_YCOL, MOE_F_FULL, MOE_F_GATHER_ROWS,
            MOE_F_PER_EXPERT_WSLOT, MOE_GATHER_PAD, MOE_KIND_LUT4_IQ4_XS, MOE_KIND_Q4K_8X8,
            W8A8_F_2PASS, W8A8_F_FWHT64, W8A8_F_SWIGLU, W8A8_F_X_TILES, W8A8_F_YCOL,
        };

        let mut dev = Device::open(1).expect("Device::open(1) failed");
        let caps = dev.query_info_caps();
        let has_w8a8_sw = dev.supports_w8a8_swiglu();
        eprintln!(
            "[Wave11] Opened Hexagon v73 CDSP: vtcm={} KiB, caps=0x{:x}, has_w8a8_swiglu={}",
            dev.vtcm_bytes() >> 10,
            caps,
            has_w8a8_sw
        );

        // =========================================================================
        // PART 1: Wave 11A MoE Benchmarks & Exact FP32 Accuracy Verification
        // =========================================================================
        struct MoeBenchCase {
            name: &'static str,
            k: usize,
            ff: usize,
            e_total: usize,
            t_shared: usize,
            kind: u32,
            gather: bool,
            r_list: Vec<usize>,
        }
        // 1) MiniCPM5 160E routed MoE (T=1024, top-8 -> ~51 tok/exp -> 2..3 tiles/exp, GATHER_ROWS)
        let mut r_minicpm = Vec::with_capacity(160);
        for i in 0..160 {
            r_minicpm.push(if i % 5 == 0 { 3 } else { 2 });
        }
        // 2) Qwen4 256E routed MoE (T=1024, top-8 -> ~32 tok/exp -> 1..2 tiles/exp, GATHER_ROWS)
        let mut r_qwen4 = Vec::with_capacity(256);
        for i in 0..256 {
            r_qwen4.push(if i % 3 == 0 { 2 } else { 1 });
        }
        // 3) MiniCPM5 shexp (T=512 -> 16 row tiles, GATHER_ROWS and normal)
        let moe_cases = [
            MoeBenchCase {
                name: "MiniCPM5_160E_Q4K_GATHER_T1024",
                k: 2048,
                ff: 512,
                e_total: 160,
                t_shared: 1024,
                kind: MOE_KIND_Q4K_8X8,
                gather: true,
                r_list: r_minicpm,
            },
            MoeBenchCase {
                name: "MiniCPM5_shexp_Q4K_R16_GATHER",
                k: 2048,
                ff: 512,
                e_total: 1,
                t_shared: 512,
                kind: MOE_KIND_Q4K_8X8,
                gather: true,
                r_list: vec![16],
            },
            MoeBenchCase {
                name: "MiniCPM5_shexp_Q4K_R16_TILED",
                k: 2048,
                ff: 512,
                e_total: 2,
                t_shared: 1024,
                kind: MOE_KIND_Q4K_8X8,
                gather: false,
                r_list: vec![16, 16],
            },
            MoeBenchCase {
                name: "Q5K_GATHER_R3",
                k: 768,
                ff: 512,
                e_total: 1,
                t_shared: 96,
                kind: crate::MOE_KIND_Q5K_8X8,
                gather: true,
                r_list: vec![3],
            },
            MoeBenchCase {
                name: "Q6K_GATHER_R3",
                k: 768,
                ff: 512,
                e_total: 1,
                t_shared: 96,
                kind: crate::MOE_KIND_Q6K_8X8,
                gather: true,
                r_list: vec![3],
            },
            MoeBenchCase {
                name: "Qwen4_256E_LUT4_GATHER_T1024",
                k: 2048,
                ff: 512,
                e_total: 256,
                t_shared: 1024,
                kind: MOE_KIND_LUT4_IQ4_XS,
                gather: true,
                r_list: r_qwen4,
            },
        ];

        for mc in &moe_cases {
            let mut seed = 0x11a0_0001u32 ^ (mc.e_total as u32 * 97) ^ (mc.kind * 313);
            let k = mc.k;
            let ff = mc.ff;
            let nkt_k = k / 32;
            let gate_b = moe_matrix_bytes(mc.kind, ff as u32, k as u32);
            let down_b = moe_matrix_bytes(mc.kind, k as u32, ff as u32);
            let exp_b = (2 * gate_b + down_b + 127) & !127;

            let mut weights = |o, k| {
                let raw = match mc.kind {
                    MOE_KIND_Q4K_8X8 => return build_q4k_8x8_matrix(o, k, &mut seed),
                    MOE_KIND_LUT4_IQ4_XS => return build_lut4_iq4xs_matrix(o, k, &mut seed),
                    crate::MOE_KIND_Q5K_8X8 => {
                        // Q5_K adds a 256-byte high-bit plane after each Q4_K header.
                        let (q4, _) = build_q4k_8x8_matrix(o, k, &mut seed);
                        let mut raw = Vec::with_capacity(q4.len() / 1152 * 1408);
                        for block in q4.chunks_exact(1152) {
                            raw.extend_from_slice(&block[..128]);
                            raw.extend((0..256).map(|_| (rng(&mut seed) >> 16) as u8));
                            raw.extend_from_slice(&block[128..]);
                        }
                        raw
                    }
                    crate::MOE_KIND_Q6K_8X8 => {
                        let mut raw = build_q6k_8x8_bytes_only(o, k, &mut seed);
                        for block in raw.chunks_exact_mut(1680) {
                            for byte in &mut block[16..] {
                                *byte = (rng(&mut seed) >> 16) as u8;
                            }
                            for scale in &mut block[16..144] {
                                *scale = (*scale as i8 / 16) as u8;
                            }
                        }
                        raw
                    }
                    _ => unreachable!(),
                };
                let reference = crate::emu::deq_kquant_matrix_f32(mc.kind, &raw, o, k);
                (raw, reference)
            };
            let (wg0, wg0_f32) = weights(ff, k);
            let (wu0, wu0_f32) = weights(ff, k);
            let (wd0, wd0_f32) = weights(k, ff);

            let n_unique_w = mc.e_total.min(8);
            let w_total = round_4k(n_unique_w * exp_b);
            let tot_r: usize = mc.r_list.iter().sum();
            let max_r: usize = mc.r_list.iter().copied().max().unwrap_or(1);
            // Keep Y buffer compact (<= 8 MiB) while preserving exact non-overwritten output
            // slots for checked experts (0, 1, E-1) and non-overlapping ping-pong slots for the rest!
            let y_slots = mc.e_total.min(8);
            let y_slot_r = max_r;
            let x_bytes = if mc.gather {
                round_4k(mc.t_shared * k * 2)
            } else {
                round_4k(tot_r * nkt_k * 2048)
            };
            let y_bytes = round_4k(y_slots * y_slot_r * nkt_k * 2048);
            let desc_tbl_b = (mc.e_total * 16 + 127) & !127;
            let idx_total_b = tot_r * 64;
            let d_bytes = round_4k(desc_tbl_b + idx_total_b + 128);

            let xb = dev.alloc(0, x_bytes).unwrap();
            let wb = dev.alloc(0, w_total).unwrap();
            let yb = dev.alloc(0, y_bytes).unwrap();
            let db = dev.alloc(0, d_bytes).unwrap();

            // Fill weights across n_unique_w experts (so cache is genuinely cold in DDR!)
            for ei in 0..n_unique_w {
                let off = ei * exp_b;
                unsafe {
                    std::ptr::copy_nonoverlapping(wg0.as_ptr(), wb.ptr.add(off), gate_b);
                    std::ptr::copy_nonoverlapping(wu0.as_ptr(), wb.ptr.add(off + gate_b), gate_b);
                    std::ptr::copy_nonoverlapping(
                        wd0.as_ptr(),
                        wb.ptr.add(off + 2 * gate_b),
                        down_b,
                    );
                }
            }

            // Fill shared X (row-major for gather, or pre-tiled for tiled)
            let x_rm_f16: Vec<u16> = (0..mc.t_shared * k)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.5)))
                .collect();
            let x_rm_f32: Vec<f32> = x_rm_f16.iter().map(|&h| f16_to_f32(h)).collect();
            if mc.gather {
                write_u16_buf(&xb, 0, &x_rm_f16);
            } else {
                // Pack tiles for each expert slice from x_rm_f16
                let mut r_off = 0usize;
                for &re in &mc.r_list {
                    let mut tiled = vec![0u16; re * nkt_k * 1024];
                    for m in 0..re * 32 {
                        let tok = (r_off * 32 + m) % mc.t_shared;
                        for kk in 0..k {
                            let tile = (m / 32) * nkt_k + kk / 32;
                            tiled[tile * 1024 + tile_idx(m % 32, kk % 32)] = x_rm_f16[tok * k + kk];
                        }
                    }
                    write_u16_buf(&xb, r_off * nkt_k * 2048, &tiled);
                    r_off += re;
                }
            }

            // Build descriptors & gather indices
            // Map expert ei -> Y slot so experts 0, 1, and E-1 each own an unshared slot!
            let y_slot_for = |ei: usize| -> usize {
                if mc.e_total <= y_slots {
                    ei
                } else if ei == 0 {
                    0
                } else if ei == 1 {
                    1
                } else if ei + 1 == mc.e_total {
                    2
                } else {
                    3 + (ei % (y_slots - 3))
                }
            };
            let mut descs = Vec::with_capacity(mc.e_total);
            let mut idx_per_exp: Vec<Vec<u16>> = Vec::with_capacity(mc.e_total);
            let mut r_cur = 0usize;
            let mut idx_off = desc_tbl_b;
            for (ei, &re) in mc.r_list.iter().enumerate() {
                let w_off = (ei % n_unique_w) * exp_b;
                let y_off = y_slot_for(ei) * y_slot_r * nkt_k * 2048;
                let x_off = if mc.gather {
                    let n_rows = re * 32;
                    let mut idxs = Vec::with_capacity(n_rows);
                    let valid_rows = if re == 16 { n_rows } else { n_rows - 5 };
                    for ri in 0..n_rows {
                        if ri < valid_rows {
                            // Mix contiguous runs and strided jumps like real top-8 routing
                            let tok = if re == 16 {
                                ri % mc.t_shared
                            } else {
                                (ei * 37 + ri * 7 + (ri / 4) * 13) % mc.t_shared
                            };
                            idxs.push(tok as u16);
                        } else {
                            idxs.push(MOE_GATHER_PAD);
                        }
                    }
                    write_u16_buf(&db, idx_off, &idxs);
                    idx_per_exp.push(idxs);
                    let this_off = idx_off;
                    idx_off += re * 64;
                    this_off
                } else {
                    r_cur * nkt_k * 2048
                };
                descs.push(MoeDesc::with_wslot(
                    x_off as u32,
                    wb.slot,
                    w_off as u32,
                    y_off as u32,
                    re as u32,
                ));
                r_cur += re;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    descs.as_ptr() as *const u8,
                    db.ptr,
                    descs.len() * std::mem::size_of::<MoeDesc>(),
                );
            }

            let flags =
                MOE_F_FULL | MOE_F_PER_EXPERT_WSLOT | if mc.gather { MOE_F_GATHER_ROWS } else { 0 };
            let args = MoeFfnArgs {
                x_slot: xb.slot,
                x_off: 0,
                w_slot: wb.slot,
                w_off: 0,
                y_slot: yb.slot,
                y_off: 0,
                d_slot: db.slot,
                d_off: 0,
                k: k as u32,
                ff: ff as u32,
                experts: mc.e_total as u32,
                gate_kind: mc.kind,
                down_kind: mc.kind,
                flags,
            };

            // Warmup + 5 timed runs
            let _ = dev.moe_ffn(0, &args).expect("moe_ffn warmup failed");
            let mut dsp_ms = Vec::new();
            let mut wall_ms = Vec::new();
            let mut last_st = GemmStats::default();
            for _ in 0..5 {
                let st = dev.moe_ffn(0, &args).expect("moe_ffn bench failed");
                dsp_ms.push(st.dsp_us as f64 / 1000.0);
                wall_ms.push(st.wall_s * 1000.0);
                last_st = st;
            }
            dsp_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            wall_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_dsp = dsp_ms[dsp_ms.len() / 2];
            let min_dsp = dsp_ms[0];
            let flops = 6.0 * (tot_r * 32) as f64 * k as f64 * ff as f64;
            let tflops = flops / (med_dsp * 1e9);

            // Accuracy check: verify expert 0, expert 1 (if E>1), and last expert (if E>2) against exact FP32!
            let mut check_exps = vec![0usize];
            if mc.e_total > 1 {
                check_exps.push(1);
            }
            if mc.e_total > 2 {
                check_exps.push(mc.e_total - 1);
            }
            let mut got_all = Vec::new();
            let mut exp_all = Vec::new();
            for &ei in &check_exps {
                let r_start: usize = mc.r_list[..ei].iter().sum();
                let re = mc.r_list[ei];
                let y_e = read_u16_buf(
                    &yb,
                    y_slot_for(ei) * y_slot_r * nkt_k * 2048,
                    re * nkt_k * 1024,
                );
                let sample_rows: Vec<usize> = vec![0, 1, re * 32 - 6, re * 32 - 1]
                    .into_iter()
                    .filter(|&r| r < re * 32)
                    .collect();
                for &m in &sample_rows {
                    let is_pad = mc.gather && idx_per_exp[ei][m] == MOE_GATHER_PAD;
                    let tok = if mc.gather {
                        idx_per_exp[ei][m] as usize
                    } else {
                        (r_start * 32 + m) % mc.t_shared
                    };
                    let mut h = vec![0f64; ff];
                    if !is_pad {
                        for j in 0..ff {
                            let (mut gv, mut uv) = (0f64, 0f64);
                            for kk in 0..k {
                                let xv = x_rm_f32[tok * k + kk] as f64;
                                gv += xv * wg0_f32[j * k + kk] as f64;
                                uv += xv * wu0_f32[j * k + kk] as f64;
                            }
                            h[j] = (gv / (1.0 + (-gv).exp())) * uv;
                        }
                    }
                    for o_i in (0..k).step_by(8) {
                        let mut ref_v = 0f64;
                        if !is_pad {
                            for j in 0..ff {
                                ref_v += h[j] * wd0_f32[o_i * ff + j] as f64;
                            }
                        }
                        let tile = (m / 32) * nkt_k + o_i / 32;
                        let got = f16_to_f32(y_e[tile * 1024 + tile_idx(m % 32, o_i % 32)]);
                        got_all.push(got);
                        exp_all.push(ref_v as f32);
                    }
                }
            }
            let (cos, max_abs, mean_abs) = compare_metrics(&got_all, &exp_all);
            let hmx_pct = if last_st.pcycles > 0 {
                100.0 * last_st.hmx_pcycles as f64 / last_st.pcycles as f64
            } else {
                0.0
            };
            let wait_pct = if last_st.pcycles > 0 {
                100.0 * last_st.wait_pcycles as f64 / last_st.pcycles as f64
            } else {
                0.0
            };
            let deq_pct = if last_st.pcycles > 0 {
                100.0 * last_st.deq_pcycles as f64 / last_st.pcycles as f64
            } else {
                0.0
            };
            eprintln!(
                "[Wave11-MoE] {:30} | cos={:.7} max={:.5} mean={:.6} | dsp={:.3}ms (min {:.3}ms) | {:.2} TFLOPS | R={} C={} HMX={:.1}% WAIT={:.1}% DEQ={:.1}%",
                mc.name, cos, max_abs, mean_abs, med_dsp, min_dsp, tflops, last_st.r, last_st.c, hmx_pct, wait_pct, deq_pct
            );
            assert!(
                cos >= 0.99995,
                "{}: MoE cos {:.7} < 0.99995 (max_abs={:.5})",
                mc.name,
                cos,
                max_abs
            );

            dev.free_last(db).unwrap();
            dev.free_last(yb).unwrap();
            dev.free_last(wb).unwrap();
            dev.free_last(xb).unwrap();
        }

        // =========================================================================
        // PART 2: Wave 11B W8A8+SwiGLU Live Accuracy Check (2-pass & 3-pass + Batch Chain)
        // =========================================================================
        for (t, k, ff, k_blk) in [(96usize, 512usize, 256usize, 256usize), (96, 768, 768, 256)] {
            if !has_w8a8_sw {
                break;
            }
            let mut seed = 0x11b0_7777u32;
            let o_gu = 2 * ff;
            let nkt_k = k / 32;
            let x_rm_f16: Vec<u16> = (0..t * k)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.5)))
                .collect();
            let x_rm_f32: Vec<f32> = x_rm_f16.iter().map(|&h| f16_to_f32(h)).collect();
            let mut x_tiled = vec![0u16; t * k];
            for m in 0..t {
                for kk in 0..k {
                    let tile = (m / 32) * nkt_k + kk / 32;
                    x_tiled[tile * 1024 + tile_idx(m % 32, kk % 32)] = x_rm_f16[m * k + kk];
                }
            }
            let wg_f32: Vec<f32> = (0..ff * k).map(|_| rand_f(&mut seed, 0.25)).collect();
            let wu_f32: Vec<f32> = (0..ff * k).map(|_| rand_f(&mut seed, 0.25)).collect();
            let wd_f32: Vec<f32> = (0..k * ff).map(|_| rand_f(&mut seed, 0.25)).collect();
            let mut w_inter = vec![0f32; o_gu * k];
            for p in 0..(ff / 32) {
                for rr in 0..32 {
                    let s = (p * 32 + rr) * k;
                    let dg = ((2 * p) * 32 + rr) * k;
                    let du = ((2 * p + 1) * 32 + rr) * k;
                    w_inter[dg..dg + k].copy_from_slice(&wg_f32[s..s + k]);
                    w_inter[du..du + k].copy_from_slice(&wu_f32[s..s + k]);
                }
            }
            let mut w_gu_p = vec![0u8; w8a8_weight_bytes(o_gu as u32, k as u32, k_blk as u32)];
            let mut w_dn_p = vec![0u8; w8a8_weight_bytes(k as u32, ff as u32, k_blk as u32)];
            crate::wfmt::pack_w8a8_from_f32(&mut w_gu_p, &w_inter, o_gu, k, k_blk, true);
            crate::wfmt::pack_w8a8_from_f32(&mut w_dn_p, &wd_f32, k, ff, k_blk, true);

            let xb = dev.alloc(0, round_4k(2 * t * k * 2)).unwrap();
            let wgub = dev.alloc(0, round_4k(w_gu_p.len())).unwrap();
            let wdnb = dev.alloc(0, round_4k(w_dn_p.len())).unwrap();
            let midb = dev.alloc(0, round_4k(3 * t * ff * 2)).unwrap();
            let yb = dev.alloc(0, round_4k(t * k * 2)).unwrap();
            let cmdb = dev.alloc(0, 4096).unwrap();
            write_u16_buf(&xb, 0, &x_tiled);
            unsafe {
                std::ptr::copy_nonoverlapping(w_gu_p.as_ptr(), wgub.ptr, w_gu_p.len());
                std::ptr::copy_nonoverlapping(w_dn_p.as_ptr(), wdnb.ptr, w_dn_p.len());
            }

            // Compute exact FP32 reference for mid (SwiGLU) and y (full FFN)
            let mut ref_mid = vec![0f32; t * ff];
            let mut ref_y = vec![0f32; t * k];
            for m in 0..t {
                for j in 0..ff {
                    let (mut gv, mut uv) = (0f64, 0f64);
                    for kk in 0..k {
                        let xv = x_rm_f32[m * k + kk] as f64;
                        gv += xv * wg_f32[j * k + kk] as f64;
                        uv += xv * wu_f32[j * k + kk] as f64;
                    }
                    ref_mid[m * ff + j] = ((gv / (1.0 + (-gv).exp())) * uv) as f32;
                }
                for o_i in 0..k {
                    let mut sum = 0f64;
                    for j in 0..ff {
                        sum += ref_mid[m * ff + j] as f64 * wd_f32[o_i * ff + j] as f64;
                    }
                    ref_y[m * k + o_i] = sum as f32;
                }
            }

            let mut shifted = None;
            for &(two_pass, label) in &[(true, "W8A8_SWIGLU_2PASS"), (false, "W8A8_SWIGLU_3PASS")] {
                let mut gu_fl = W8A8_F_FWHT64 | W8A8_F_X_TILES | W8A8_F_SWIGLU;
                let mut dn_fl = W8A8_F_FWHT64 | W8A8_F_X_TILES | W8A8_F_YCOL;
                if two_pass {
                    gu_fl |= W8A8_F_2PASS;
                    dn_fl |= W8A8_F_2PASS;
                }
                // First change the input offset, then reuse exactly the same
                // input. Each result has its own range in the middle buffer.
                let gate = GemmW8a8Args {
                    x_slot: xb.slot,
                    w_slot: wgub.slot,
                    y_slot: midb.slot,
                    t: t as u32,
                    k: k as u32,
                    o: o_gu as u32,
                    k_blk: k_blk as u32,
                    flags: gu_fl,
                    ..Default::default()
                };
                let cmds = [
                    BatchCmd::gemm_w8a8(&GemmW8a8Args {
                        x_off: (t * k * 2) as u32, // zero-filled second input
                        y_off: (2 * t * ff * 2) as u32,
                        ..gate
                    }),
                    BatchCmd::gemm_w8a8(&GemmW8a8Args {
                        y_off: (t * ff * 2) as u32,
                        ..gate
                    }),
                    BatchCmd::gemm_w8a8(&gate),
                    BatchCmd::gemm_w8a8(&GemmW8a8Args {
                        x_slot: midb.slot,
                        w_slot: wdnb.slot,
                        y_slot: yb.slot,
                        t: t as u32,
                        k: ff as u32,
                        o: k as u32,
                        k_blk: k_blk as u32,
                        flags: dn_fl,
                        ..Default::default()
                    }),
                ];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        cmds.as_ptr() as *const u8,
                        cmdb.ptr,
                        std::mem::size_of_val(&cmds),
                    );
                }
                dev.batch(
                    0,
                    &BatchArgs {
                        cmd_slot: cmdb.slot,
                        cmd_off: 0,
                        count: cmds.len() as u32,
                        flags: 0,
                    },
                )
                .expect("W8A8+SwiGLU chained batch failed");

                let mid_u16 = read_u16_buf(&midb, 0, t * ff);
                let fresh = read_u16_buf(&midb, t * ff * 2, t * ff);
                let zero = read_u16_buf(&midb, 2 * t * ff * 2, t * ff);
                assert!(zero != fresh, "{label} ignored the input offset");
                assert!(fresh == mid_u16, "{label} changed on repeated input");
                let mut got_mid = vec![0f32; t * ff];
                let not_mid = ff / 32;
                for m in 0..t {
                    for j in 0..ff {
                        let tile = (m / 32) * not_mid + j / 32;
                        got_mid[m * ff + j] =
                            f16_to_f32(mid_u16[tile * 1024 + tile_idx(m % 32, j % 32)]);
                    }
                }
                let y_u16 = read_u16_buf(&yb, 0, t * k);
                if k == 768 {
                    // Three K blocks and a 16+8 column split. Limit VTCM to
                    // two weight buffers and compare with the full-VTCM run.
                    write_u16_buf(&yb, 0, &vec![0xffff; t * k]);
                    dev.gemm_w8a8(
                        0,
                        &GemmW8a8Args {
                            x_slot: midb.slot,
                            w_slot: wdnb.slot,
                            y_slot: yb.slot,
                            t: t as u32,
                            k: ff as u32,
                            o: k as u32,
                            k_blk: k_blk as u32,
                            flags: dn_fl,
                            vtcm_cap: if two_pass { 1152 * 1024 } else { 1280 * 1024 },
                            ..Default::default()
                        },
                    )
                    .expect("capped W8A8 down projection");
                    let capped = read_u16_buf(&yb, 0, t * k);
                    assert!(capped == y_u16, "{label} changed with reduced VTCM");
                }
                let mut got_y = vec![0f32; t * k];
                let nrt = t / 32;
                for m in 0..t {
                    for o_i in 0..k {
                        let tile = (o_i / 32) * nrt + m / 32;
                        got_y[m * k + o_i] =
                            f16_to_f32(y_u16[tile * 1024 + tile_idx(m % 32, o_i % 32)]);
                    }
                }
                let (cos_m, max_m, _) = compare_metrics(&got_mid, &ref_mid);
                let (cos_y, max_y, _) = compare_metrics(&got_y, &ref_y);
                eprintln!(
                    "[Wave11-W8A8-Acc] {:20} | mid_cos={:.7} (max={:.5}) | ffn_cos={:.7} (max={:.5})",
                    label, cos_m, max_m, cos_y, max_y
                );
                if two_pass {
                    shifted = Some((got_mid, got_y));
                } else {
                    // Compare drains on the same quantized weights, independently
                    // of the FWHT and W8A8 error against the FP32 reference.
                    let (mid, y) = shifted.take().unwrap();
                    for (stage, actual, reference) in [("SwiGLU", mid, got_mid), ("Down", y, got_y)]
                    {
                        let (cos, max_diff, _) = compare_metrics(&actual, &reference);
                        eprintln!(
                            "[W8A8] {stage} two vs three passes cos={cos:.8} max_diff={max_diff:.6}"
                        );
                        assert!(cos >= 0.9999, "{stage} shifted readout cosine {cos}");
                    }
                }
                assert!(cos_m > 0.999, "{label}: mid cos {cos_m:.7} <= 0.999");
                assert!(cos_y > 0.9985, "{label}: ffn cos {cos_y:.7} <= 0.9985");
            }

            dev.free_last(cmdb).unwrap();
            dev.free_last(yb).unwrap();
            dev.free_last(midb).unwrap();
            dev.free_last(wdnb).unwrap();
            dev.free_last(wgub).unwrap();
            dev.free_last(xb).unwrap();
        }

        // =========================================================================
        // PART 3: Dense FFN Live Benchmarks (Nanbeige K=3072,FF=10752 & MiniCPM5 L0 K=2048,FF=8192, T=1024)
        // Comparing Q6_K GF_SWIGLU vs W8 GF_SWIGLU vs Wave 11B W8A8+SwiGLU (chained GateUp -> Down in 1 OXN_OP_BATCH!)
        // Splits FF into K-chunks (3x3584 for Nanbeige, 2x4096 for MiniCPM5) matching production NpuCtx slabs!
        // =========================================================================
        for &(name, t, k, ff, nchunks, k_blk) in &[
            (
                "Nanbeige_FFN_K3072_FF10752_T1024",
                1024usize,
                3072usize,
                10752usize,
                3usize,
                512usize,
            ),
            (
                "MiniCPM5_L0_K2048_FF8192_T1024",
                1024usize,
                2048usize,
                8192usize,
                2usize,
                512usize,
            ),
        ] {
            let ff_c = ff / nchunks;
            let o_gu_c = 2 * ff_c;
            let flops = 6.0 * t as f64 * k as f64 * ff as f64;
            let mut seed = 0x11b0_9999u32 ^ (k as u32);
            let xb = dev.alloc(0, round_4k(t * k * 2)).unwrap();
            let midb = dev.alloc(0, round_4k(t * ff * 2)).unwrap();
            let yb = dev.alloc(0, round_4k(nchunks * t * k * 2)).unwrap();
            let cmdb = dev.alloc(0, 4096).unwrap();
            let x_init: Vec<u16> = (0..t * k)
                .map(|_| f32_to_f16(rand_f(&mut seed, 0.5)))
                .collect();
            write_u16_buf(&xb, 0, &x_init);

            // (a) Q6_K OXN_GF_SWIGLU -> Q6_K Down (chained OXN_OP_BATCH across all nchunks)
            {
                let wg_bytes = moe_matrix_bytes(crate::MOE_KIND_Q6K_8X8, o_gu_c as u32, k as u32);
                let wd_bytes = moe_matrix_bytes(crate::MOE_KIND_Q6K_8X8, k as u32, ff_c as u32);
                let wg_raw = build_q6k_8x8_bytes_only(o_gu_c, k, &mut seed);
                let wd_raw = build_q6k_8x8_bytes_only(k, ff_c, &mut seed);
                let wgub = dev.alloc(0, round_4k(wg_bytes)).unwrap();
                let wdnb = dev.alloc(0, round_4k(wd_bytes)).unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(wg_raw.as_ptr(), wgub.ptr, wg_bytes);
                    std::ptr::copy_nonoverlapping(wd_raw.as_ptr(), wdnb.ptr, wd_bytes);
                }
                let mut cmds = Vec::with_capacity(2 * nchunks);
                for c in 0..nchunks {
                    cmds.push(BatchCmd::gemm(&GemmArgs {
                        x_slot: xb.slot,
                        w_slot: wgub.slot,
                        y_slot: midb.slot,
                        t: t as u32,
                        k: k as u32,
                        o: o_gu_c as u32,
                        flags: GF_Q6K | GF_SWIGLU,
                        r: 0,
                        c: 4,
                        ..Default::default()
                    }));
                    cmds.push(BatchCmd::gemm(&GemmArgs {
                        x_slot: midb.slot,
                        w_slot: wdnb.slot,
                        y_slot: yb.slot,
                        y_off: (c * t * k * 2) as u32,
                        t: t as u32,
                        k: ff_c as u32,
                        o: k as u32,
                        flags: GF_Q6K | GF_YCOL,
                        r: 0,
                        c: 4,
                        ..Default::default()
                    }));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        cmds.as_ptr() as *const u8,
                        cmdb.ptr,
                        cmds.len() * std::mem::size_of::<BatchCmd>(),
                    );
                }
                let ba = BatchArgs {
                    cmd_slot: cmdb.slot,
                    cmd_off: 0,
                    count: cmds.len() as u32,
                    flags: 0,
                };
                let _ = dev.batch(0, &ba).expect("Q6_K GF_SWIGLU batch warmup");
                let mut ms = Vec::new();
                let mut st_last = GemmStats::default();
                for _ in 0..5 {
                    st_last = dev.batch(0, &ba).unwrap();
                    ms.push(st_last.dsp_us as f64 / 1000.0);
                }
                ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = ms[ms.len() / 2];
                let tops = flops / (med * 1e9);
                eprintln!(
                    "[Wave11-FFN] {:32} | Q6K_GF_SWIGLU  | dsp={:.3}ms (min {:.3}ms) | {:.2} TFLOPS | HMX={:.1}%",
                    name, med, ms[0], tops, 100.0 * st_last.hmx_pcycles as f64 / st_last.pcycles.max(1) as f64
                );
                dev.free_last(wdnb).unwrap();
                dev.free_last(wgub).unwrap();
            }

            // (b) W8 OXN_GF_SWIGLU -> W8 Down (chained OXN_OP_BATCH across all nchunks)
            {
                let wg_bytes = (o_gu_c / 32) * (k / 32) * 1152;
                let wd_bytes = (k / 32) * (ff_c / 32) * 1152;
                let wgub = dev.alloc(0, round_4k(wg_bytes)).unwrap();
                let wdnb = dev.alloc(0, round_4k(wd_bytes)).unwrap();
                let mut cmds = Vec::with_capacity(2 * nchunks);
                for c in 0..nchunks {
                    cmds.push(BatchCmd::gemm(&GemmArgs {
                        x_slot: xb.slot,
                        w_slot: wgub.slot,
                        y_slot: midb.slot,
                        t: t as u32,
                        k: k as u32,
                        o: o_gu_c as u32,
                        flags: GF_W8 | GF_SWIGLU,
                        r: 0,
                        c: 4,
                        ..Default::default()
                    }));
                    cmds.push(BatchCmd::gemm(&GemmArgs {
                        x_slot: midb.slot,
                        w_slot: wdnb.slot,
                        y_slot: yb.slot,
                        y_off: (c * t * k * 2) as u32,
                        t: t as u32,
                        k: ff_c as u32,
                        o: k as u32,
                        flags: GF_W8 | GF_YCOL,
                        r: 0,
                        c: 4,
                        ..Default::default()
                    }));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        cmds.as_ptr() as *const u8,
                        cmdb.ptr,
                        cmds.len() * std::mem::size_of::<BatchCmd>(),
                    );
                }
                let ba = BatchArgs {
                    cmd_slot: cmdb.slot,
                    cmd_off: 0,
                    count: cmds.len() as u32,
                    flags: 0,
                };
                let _ = dev.batch(0, &ba).expect("W8 GF_SWIGLU batch warmup");
                let mut ms = Vec::new();
                let mut st_last = GemmStats::default();
                for _ in 0..5 {
                    st_last = dev.batch(0, &ba).unwrap();
                    ms.push(st_last.dsp_us as f64 / 1000.0);
                }
                ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = ms[ms.len() / 2];
                let tops = flops / (med * 1e9);
                eprintln!(
                    "[Wave11-FFN] {:32} | W8_GF_SWIGLU   | dsp={:.3}ms (min {:.3}ms) | {:.2} TFLOPS | HMX={:.1}%",
                    name, med, ms[0], tops, 100.0 * st_last.hmx_pcycles as f64 / st_last.pcycles.max(1) as f64
                );
                dev.free_last(wdnb).unwrap();
                dev.free_last(wgub).unwrap();
            }

            // (c) Wave 11B W8A8+SwiGLU -> W8A8 Down (chained OXN_OP_BATCH in ONE ioctl!)
            if has_w8a8_sw {
                let wg_bytes = w8a8_weight_bytes(o_gu_c as u32, k as u32, k_blk as u32);
                let wd_bytes = w8a8_weight_bytes(k as u32, ff_c as u32, k_blk as u32);
                let wgub = dev.alloc(0, round_4k(wg_bytes)).unwrap();
                let wdnb = dev.alloc(0, round_4k(wd_bytes)).unwrap();
                let mut cmds = Vec::with_capacity(2 * nchunks);
                for c in 0..nchunks {
                    cmds.push(BatchCmd::gemm_w8a8(&GemmW8a8Args {
                        x_slot: xb.slot,
                        w_slot: wgub.slot,
                        y_slot: midb.slot,
                        y_off: (c * t * ff_c * 2) as u32,
                        t: t as u32,
                        k: k as u32,
                        o: o_gu_c as u32,
                        k_blk: k_blk as u32,
                        flags: W8A8_F_FWHT64 | W8A8_F_2PASS | W8A8_F_X_TILES | W8A8_F_SWIGLU,
                        ..Default::default()
                    }));
                }
                // Match NpuCtx's full Gate/Up group before Down projections.
                for c in 0..nchunks {
                    cmds.push(BatchCmd::gemm_w8a8(&GemmW8a8Args {
                        x_slot: midb.slot,
                        x_off: (c * t * ff_c * 2) as u32,
                        w_slot: wdnb.slot,
                        y_slot: yb.slot,
                        y_off: (c * t * k * 2) as u32,
                        t: t as u32,
                        k: ff_c as u32,
                        o: k as u32,
                        k_blk: k_blk as u32,
                        flags: W8A8_F_FWHT64 | W8A8_F_2PASS | W8A8_F_X_TILES | W8A8_F_YCOL,
                        ..Default::default()
                    }));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        cmds.as_ptr() as *const u8,
                        cmdb.ptr,
                        cmds.len() * std::mem::size_of::<BatchCmd>(),
                    );
                }
                let ba = BatchArgs {
                    cmd_slot: cmdb.slot,
                    cmd_off: 0,
                    count: cmds.len() as u32,
                    flags: 0,
                };
                let _ = dev.batch(0, &ba).expect("W8A8+SwiGLU batch warmup");
                let mut ms = Vec::new();
                let mut st_last = GemmStats::default();
                for _ in 0..5 {
                    st_last = dev.batch(0, &ba).unwrap();
                    ms.push(st_last.dsp_us as f64 / 1000.0);
                }
                ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = ms[ms.len() / 2];
                let tops = flops / (med * 1e9);
                eprintln!(
                    "[Wave11-FFN] {:32} | W8A8_SWIGLU_2P | dsp={:.3}ms (min {:.3}ms) | {:.2} TOPS   | HMX={:.1}% DEQ={:.1}% WAIT={:.1}%",
                    name, med, ms[0], tops,
                    100.0 * st_last.hmx_pcycles as f64 / st_last.pcycles.max(1) as f64,
                    100.0 * st_last.deq_pcycles as f64 / st_last.pcycles.max(1) as f64,
                    100.0 * st_last.wait_pcycles as f64 / st_last.pcycles.max(1) as f64,
                );
                // Per-op breakdown for 1 chunk: GateUp plain vs GateUp+SwiGLU vs Down
                let st_gu_sw = dev
                    .gemm_w8a8(
                        0,
                        &GemmW8a8Args {
                            x_slot: xb.slot,
                            w_slot: wgub.slot,
                            y_slot: midb.slot,
                            t: t as u32,
                            k: k as u32,
                            o: o_gu_c as u32,
                            k_blk: k_blk as u32,
                            flags: W8A8_F_FWHT64 | W8A8_F_2PASS | W8A8_F_X_TILES | W8A8_F_SWIGLU,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let st_dn = dev
                    .gemm_w8a8(
                        0,
                        &GemmW8a8Args {
                            x_slot: midb.slot,
                            w_slot: wdnb.slot,
                            y_slot: yb.slot,
                            t: t as u32,
                            k: ff_c as u32,
                            o: k as u32,
                            k_blk: k_blk as u32,
                            flags: W8A8_F_FWHT64 | W8A8_F_2PASS | W8A8_F_X_TILES | W8A8_F_YCOL,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                for (lbl, st) in [("GateUp+SwiGLU(1ch)", &st_gu_sw), ("Down(1ch)", &st_dn)] {
                    let pc = st.pcycles.max(1) as f64;
                    let mhz = st.pcycles as f64 / st.dsp_us.max(1) as f64;
                    eprintln!(
                        "   -> {:20} dsp={:.3}ms ({:.0}MHz) | HMX={:.1}% DEQ={:.1}% WAIT={:.1}% | r={} c={} steps={} pc/step={:.0}",
                        lbl, st.dsp_us as f64 / 1000.0, mhz,
                        100.0 * st.hmx_pcycles as f64 / pc,
                        100.0 * st.deq_pcycles as f64 / pc,
                        100.0 * st.wait_pcycles as f64 / pc,
                        st.r, st.c, st.steps,
                        st.pcycles as f64 / st.steps.max(1) as f64
                    );
                }
                dev.free_last(wdnb).unwrap();
                dev.free_last(wgub).unwrap();
            }

            // (d) Wave 11B W8A8+SwiGLU with large K_blk (1024/1792 for Nanbeige, 2048 for MiniCPM5 L0!)
            if has_w8a8_sw {
                let kb_gu = if k % 2048 == 0 { 2048usize } else { 1024usize };
                let kb_dn = if ff_c % 2048 == 0 {
                    2048usize
                } else if ff_c % 1792 == 0 {
                    1792usize
                } else {
                    1024usize
                };
                let wg_bytes = w8a8_weight_bytes(o_gu_c as u32, k as u32, kb_gu as u32);
                let wd_bytes = w8a8_weight_bytes(k as u32, ff_c as u32, kb_dn as u32);
                let wgub = dev.alloc(0, round_4k(wg_bytes)).unwrap();
                let wdnb = dev.alloc(0, round_4k(wd_bytes)).unwrap();
                let mut cmds = Vec::with_capacity(2 * nchunks);
                for c in 0..nchunks {
                    cmds.push(BatchCmd::gemm_w8a8(&GemmW8a8Args {
                        x_slot: xb.slot,
                        w_slot: wgub.slot,
                        y_slot: midb.slot,
                        y_off: (c * t * ff_c * 2) as u32,
                        t: t as u32,
                        k: k as u32,
                        o: o_gu_c as u32,
                        k_blk: kb_gu as u32,
                        flags: W8A8_F_FWHT64 | W8A8_F_2PASS | W8A8_F_X_TILES | W8A8_F_SWIGLU,
                        ..Default::default()
                    }));
                }
                // Match NpuCtx's full Gate/Up group before Down projections.
                for c in 0..nchunks {
                    cmds.push(BatchCmd::gemm_w8a8(&GemmW8a8Args {
                        x_slot: midb.slot,
                        x_off: (c * t * ff_c * 2) as u32,
                        w_slot: wdnb.slot,
                        y_slot: yb.slot,
                        y_off: (c * t * k * 2) as u32,
                        t: t as u32,
                        k: ff_c as u32,
                        o: k as u32,
                        k_blk: kb_dn as u32,
                        flags: W8A8_F_FWHT64 | W8A8_F_2PASS | W8A8_F_X_TILES | W8A8_F_YCOL,
                        ..Default::default()
                    }));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        cmds.as_ptr() as *const u8,
                        cmdb.ptr,
                        cmds.len() * std::mem::size_of::<BatchCmd>(),
                    );
                }
                let ba = BatchArgs {
                    cmd_slot: cmdb.slot,
                    cmd_off: 0,
                    count: cmds.len() as u32,
                    flags: 0,
                };
                let _ = dev.batch(0, &ba).expect("W8A8+SwiGLU large-kblk warmup");
                let mut ms = Vec::new();
                let mut st_last = GemmStats::default();
                for _ in 0..5 {
                    st_last = dev.batch(0, &ba).unwrap();
                    ms.push(st_last.dsp_us as f64 / 1000.0);
                }
                ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = ms[ms.len() / 2];
                let tops = flops / (med * 1e9);
                eprintln!(
                    "[Wave11-FFN] {:32} | W8A8_SW_KB{}/{} | dsp={:.3}ms (min {:.3}ms) | {:.2} TOPS   | HMX={:.1}% DEQ={:.1}% WAIT={:.1}%",
                    name, kb_gu, kb_dn, med, ms[0], tops,
                    100.0 * st_last.hmx_pcycles as f64 / st_last.pcycles.max(1) as f64,
                    100.0 * st_last.deq_pcycles as f64 / st_last.pcycles.max(1) as f64,
                    100.0 * st_last.wait_pcycles as f64 / st_last.pcycles.max(1) as f64,
                );
                dev.free_last(wdnb).unwrap();
                dev.free_last(wgub).unwrap();
            }

            dev.free_last(cmdb).unwrap();
            dev.free_last(yb).unwrap();
            dev.free_last(midb).unwrap();
            dev.free_last(xb).unwrap();
        }
    }

    /// Wave 12 live Hexagon v73 silicon microbenchmark & parity proof:
    /// compares Wave 11A `Q4_K_8x8` FP16-HMX MoE vs Wave 12 Coarse-Scale `W4A8` INT8-HMX MoE
    /// on MiniCPM5 (`160E`, `T=2048`, `K=2560, FF=640` & `K=2560, FF=1024`) and Qwen4 (`256E`, `T=2048`, `K=2048, FF=512`).
    #[test]
    #[ignore]
    #[expect(clippy::needless_range_loop)]
    fn v0516_wave12_w4a8_moe_live_bench() {
        use crate::emu::Emu;
        use crate::wfmt::pack_moe_w4a8_from_f32;
        use crate::{
            moe_matrix_bytes, MoeDesc, MoeFfnArgs, CAPS_ALL, MOE_F_GATHER_ROWS,
            MOE_F_PER_EXPERT_WSLOT, MOE_KIND_Q4K_8X8, MOE_KIND_W4A8,
        };

        let mut dev = Device::open(1).expect("open Hexagon v73 device");
        assert!(
            dev.supports_moe_ffn_w4a8(),
            "loaded liboxn_skel_v73.so missing CAP_W4A8_MOE (bit 15)!"
        );

        let round_4k = |n: usize| n.div_ceil(4096) * 4096;
        let tile_idx = |m: usize, k: usize| (m / 2) * 64 + 2 * k + (m & 1);
        let mut seed = 0x5160_cafeu32;
        let mut rand_bell = || -> f32 {
            let mut s = 0f32;
            for _ in 0..3 {
                s += rand_f(&mut seed, 1.0);
            }
            s * 0.25
        };

        // --- Part 1: Exact DSP vs Emu + FP32 reference cosine parity across shapes ---
        for &(label, k, ff, r_tiles, gather) in &[
            ("MiniCPM5_640_tiled", 2560usize, 640usize, 3usize, false),
            ("MiniCPM5_640_gather", 2560usize, 640usize, 3usize, true),
            ("MiniCPM5_1024_gather", 2560usize, 1024usize, 4usize, true),
            ("Qwen4_512_gather", 2048usize, 512usize, 2usize, true),
        ] {
            let t_rows = r_tiles * 32;
            let x_f32: Vec<f32> = (0..t_rows * k).map(|_| rand_bell()).collect();
            let wg_f32: Vec<f32> = (0..ff * k).map(|_| rand_bell()).collect();
            let wu_f32: Vec<f32> = (0..ff * k).map(|_| rand_bell()).collect();
            let wd_f32: Vec<f32> = (0..k * ff).map(|_| rand_bell()).collect();

            let gb = moe_matrix_bytes(MOE_KIND_W4A8, ff as u32, k as u32);
            let db = moe_matrix_bytes(MOE_KIND_W4A8, k as u32, ff as u32);
            let mut wg_p = vec![0u8; gb];
            let mut wu_p = vec![0u8; gb];
            let mut wd_p = vec![0u8; db];
            pack_moe_w4a8_from_f32(&mut wg_p, &wg_f32, ff, k);
            pack_moe_w4a8_from_f32(&mut wu_p, &wu_f32, ff, k);
            pack_moe_w4a8_from_f32(&mut wd_p, &wd_f32, k, ff);

            let xb = dev.alloc(0, round_4k(t_rows * k * 2)).unwrap();
            let wb = dev.alloc(0, round_4k(2 * gb + db)).unwrap();
            let yb = dev.alloc(0, round_4k(t_rows * k * 2)).unwrap();
            let dbuf = dev.alloc(0, 4096).unwrap();

            let mut emu = Emu::with_moe_caps(8 << 20, 1, CAPS_ALL);
            let exb = emu.alloc(0, round_4k(t_rows * k * 2)).unwrap();
            let ewb = emu.alloc(0, round_4k(2 * gb + db)).unwrap();
            let eyb = emu.alloc(0, round_4k(t_rows * k * 2)).unwrap();
            let edbuf = emu.alloc(0, 4096).unwrap();

            let fill_pair = |xptr: *mut u8, wptr: *mut u8, dptr: *mut u8, w_slot: u32| unsafe {
                std::ptr::copy_nonoverlapping(wg_p.as_ptr(), wptr, gb);
                std::ptr::copy_nonoverlapping(wu_p.as_ptr(), wptr.add(gb), gb);
                std::ptr::copy_nonoverlapping(wd_p.as_ptr(), wptr.add(2 * gb), db);
                if gather {
                    let x_u16 = std::slice::from_raw_parts_mut(xptr as *mut u16, t_rows * k);
                    for (i, &v) in x_f32.iter().enumerate() {
                        x_u16[i] = f32_to_f16(v);
                    }
                    let idx_off = 64usize;
                    let idx_u16 =
                        std::slice::from_raw_parts_mut(dptr.add(idx_off) as *mut u16, t_rows);
                    for r in 0..t_rows {
                        idx_u16[r] = ((r * 7) % t_rows) as u16;
                    }
                    *(dptr as *mut MoeDesc) =
                        MoeDesc::with_wslot(idx_off as u32, w_slot, 0, 0, r_tiles as u32);
                } else {
                    let nkt = k / 32;
                    let x_u16 = std::slice::from_raw_parts_mut(xptr as *mut u16, t_rows * k);
                    for m in 0..t_rows {
                        for kk in 0..k {
                            let tile = (m / 32) * nkt + kk / 32;
                            x_u16[tile * 1024 + tile_idx(m % 32, kk % 32)] =
                                f32_to_f16(x_f32[m * k + kk]);
                        }
                    }
                    *(dptr as *mut MoeDesc) = MoeDesc::with_wslot(0, w_slot, 0, 0, r_tiles as u32);
                }
            };
            fill_pair(xb.ptr, wb.ptr, dbuf.ptr, wb.slot);
            fill_pair(exb.ptr, ewb.ptr, edbuf.ptr, ewb.slot);

            let flags = MOE_F_PER_EXPERT_WSLOT | if gather { MOE_F_GATHER_ROWS } else { 0 };
            dev.moe_ffn(
                0,
                &MoeFfnArgs {
                    x_slot: xb.slot,
                    w_slot: wb.slot,
                    y_slot: yb.slot,
                    d_slot: dbuf.slot,
                    k: k as u32,
                    ff: ff as u32,
                    experts: 1,
                    gate_kind: MOE_KIND_W4A8,
                    down_kind: MOE_KIND_W4A8,
                    flags,
                    ..Default::default()
                },
            )
            .expect("live W4A8 parity call");
            emu.moe_ffn(
                0,
                &MoeFfnArgs {
                    x_slot: exb.slot,
                    w_slot: ewb.slot,
                    y_slot: eyb.slot,
                    d_slot: edbuf.slot,
                    k: k as u32,
                    ff: ff as u32,
                    experts: 1,
                    gate_kind: MOE_KIND_W4A8,
                    down_kind: MOE_KIND_W4A8,
                    flags,
                    ..Default::default()
                },
            )
            .expect("emu W4A8 parity call");

            let dy = unsafe { std::slice::from_raw_parts(yb.ptr as *const u16, t_rows * k) };
            let ey = unsafe { std::slice::from_raw_parts(eyb.ptr as *const u16, t_rows * k) };
            let (mut dot_de, mut nd, mut ne) = (0f64, 0f64, 0f64);
            for (&a, &b) in dy.iter().zip(ey) {
                let fa = f16_to_f32(a) as f64;
                let fb = f16_to_f32(b) as f64;
                dot_de += fa * fb;
                nd += fa * fa;
                ne += fb * fb;
            }
            let cos_de = dot_de / (nd.sqrt() * ne.sqrt());

            // Also compute exact FP32 reference cosine on first 8 rows (fast & representative)
            let nkt_k = k / 32;
            let (mut dot_ref, mut n_got, mut n_ref) = (0f64, 0f64, 0f64);
            for r in 0..8usize {
                let sr = if gather { (r * 7) % t_rows } else { r };
                let xr = &x_f32[sr * k..(sr + 1) * k];
                let mid: Vec<f32> = (0..ff)
                    .map(|fi| {
                        let g: f32 = xr
                            .iter()
                            .zip(&wg_f32[fi * k..(fi + 1) * k])
                            .map(|(&a, &b)| a * b)
                            .sum();
                        let u: f32 = xr
                            .iter()
                            .zip(&wu_f32[fi * k..(fi + 1) * k])
                            .map(|(&a, &b)| a * b)
                            .sum();
                        (g / (1.0f32 + (-g).exp())) * u
                    })
                    .collect();
                for kk in 0..k {
                    let exp: f32 = mid
                        .iter()
                        .zip(&wd_f32[kk * ff..(kk + 1) * ff])
                        .map(|(&a, &b)| a * b)
                        .sum();
                    let tile = (r / 32) * nkt_k + kk / 32;
                    let got = f16_to_f32(dy[tile * 1024 + tile_idx(r % 32, kk % 32)]);
                    dot_ref += got as f64 * exp as f64;
                    n_got += (got as f64).powi(2);
                    n_ref += (exp as f64).powi(2);
                }
            }
            let cos_fp32 = dot_ref / (n_got.sqrt() * n_ref.sqrt());
            eprintln!(
                "[Wave12-PARITY] {:22} | DSP↔Emu cos={:.7} | DSP↔FP32 cos={:.6}",
                label, cos_de, cos_fp32
            );
            assert!(
                cos_de > 0.9999,
                "{label}: DSP vs Emu cosine mismatch: {cos_de:.7}"
            );
            assert!(
                cos_fp32 > 0.98,
                "{label}: DSP vs FP32 cosine too low: {cos_fp32:.6}"
            );

            dev.free_last(dbuf).unwrap();
            dev.free_last(yb).unwrap();
            dev.free_last(wb).unwrap();
            dev.free_last(xb).unwrap();
        }

        // --- Part 2: Live Hexagon v73 Microbenchmark (Wave 11A Q4_K vs Wave 12 W4A8) ---
        // Realistic T=2048 top-8 routed MoE shapes:
        //   MiniCPM5 (160E, K=2560, FF=640):  160E * 102.4 tok/E -> R_e = 4 (128 padded rows/E)
        //   MiniCPM5 (160E, K=2560, FF=1024): 160E * 102.4 tok/E -> R_e = 4 (128 padded rows/E)
        //   Qwen4    (256E, K=2048, FF=512):  256E *  64.0 tok/E -> R_e = 2 (64 padded rows/E)
        struct Case {
            name: &'static str,
            k: usize,
            ff: usize,
            experts: usize,
            r_e: usize,
            has_q4k: bool,
        }
        let cases = [
            Case {
                name: "MiniCPM5_160E_T2048_2560x640",
                k: 2560,
                ff: 640,
                experts: 160,
                r_e: 4,
                has_q4k: false, // 640 % 256 != 0 (Q4_K cannot run 640 directly; W4A8 handles it!)
            },
            Case {
                name: "MiniCPM5_160E_T2048_2560x1024",
                k: 2560,
                ff: 1024,
                experts: 160,
                r_e: 4,
                has_q4k: true,
            },
            Case {
                name: "Qwen4_256E_T2048_2048x512",
                k: 2048,
                ff: 512,
                experts: 256,
                r_e: 2,
                has_q4k: true,
            },
        ];

        for c in &cases {
            let t_tok = 2048usize;
            let total_r = c.experts * c.r_e;
            let padded_rows = total_r * 32;
            let flops = 6.0 * (padded_rows as f64) * (c.k as f64) * (c.ff as f64);

            // Use 16 distinct cold expert weight slots cycled across E experts (38–70 MiB,
            // exceeds LLC/L2 so every expert exercises real LPDDR5x DDR bandwidth!).
            let n_unique = 16usize;

            let xb = dev.alloc(0, round_4k(t_tok * c.k * 2)).unwrap();
            // Fill realistic non-zero FP16 activations
            unsafe {
                let x_u16 = std::slice::from_raw_parts_mut(xb.ptr as *mut u16, t_tok * c.k);
                for (i, v) in x_u16.iter_mut().enumerate() {
                    *v = f32_to_f16((((i * 37) & 255) as f32 - 128.0) * 0.005);
                }
            }
            // Output buffer capped cleanly by reusing Y slots modulo 32 experts (within 32 MiB)
            let y_stride = c.r_e * (c.k / 32) * 2048;
            let y_slots = 32usize.min(c.experts);
            let yb = dev.alloc(0, round_4k(y_slots * y_stride)).unwrap();
            let desc_b = c.experts * std::mem::size_of::<MoeDesc>();
            let idx_base = (desc_b + 63) & !63;
            let dbuf = dev.alloc(0, round_4k(idx_base + total_r * 64)).unwrap();

            let run_kind = |dev: &mut Device, kind: u32| -> (f64, f64, GemmStats, usize) {
                let gb = moe_matrix_bytes(kind, c.ff as u32, c.k as u32);
                let db = moe_matrix_bytes(kind, c.k as u32, c.ff as u32);
                let exp_w = (2 * gb + db).div_ceil(128) * 128;
                let wb = dev.alloc(0, round_4k(n_unique * exp_w)).unwrap();
                // Populate valid finite weights (0x00 for Q4K, valid packed W4A8 with scale=0.05 & bias=0)
                if kind == MOE_KIND_W4A8 {
                    let mut one_exp = vec![0x88u8; exp_w]; // q=0 nibbles (0x88 -> lo=8, hi=8 -> q=0)
                    let fill_scales = |buf: &mut [u8], o: usize, k: usize| {
                        let nkt = k / 32;
                        let nib_b = nkt * 512;
                        let strip_b = nib_b + 256;
                        for ot in 0..o / 32 {
                            let s = &mut buf[ot * strip_b..(ot + 1) * strip_b];
                            for nl in 0..32 {
                                s[nib_b + nl * 4..nib_b + (nl + 1) * 4]
                                    .copy_from_slice(&0.05f32.to_le_bytes());
                                s[nib_b + 128 + nl * 4..nib_b + 128 + (nl + 1) * 4]
                                    .copy_from_slice(&0i32.to_le_bytes());
                            }
                        }
                    };
                    fill_scales(&mut one_exp[..gb], c.ff, c.k);
                    fill_scales(&mut one_exp[gb..2 * gb], c.ff, c.k);
                    fill_scales(&mut one_exp[2 * gb..2 * gb + db], c.k, c.ff);
                    for u in 0..n_unique {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                one_exp.as_ptr(),
                                wb.ptr.add(u * exp_w),
                                exp_w,
                            );
                        }
                    }
                } else {
                    unsafe {
                        std::ptr::write_bytes(wb.ptr, 0x38, n_unique * exp_w);
                    }
                }
                // Populate descriptors + tok_idx for MOE_F_GATHER_ROWS
                unsafe {
                    let descs = std::slice::from_raw_parts_mut(dbuf.ptr as *mut MoeDesc, c.experts);
                    for e in 0..c.experts {
                        let ioff = idx_base + e * c.r_e * 64;
                        let idx_u16 = std::slice::from_raw_parts_mut(
                            dbuf.ptr.add(ioff) as *mut u16,
                            c.r_e * 32,
                        );
                        for r in 0..c.r_e * 32 {
                            idx_u16[r] = ((e * 13 + r) % t_tok) as u16;
                        }
                        descs[e] = MoeDesc::with_wslot(
                            ioff as u32,
                            wb.slot,
                            ((e % n_unique) * exp_w) as u32,
                            ((e % y_slots) * y_stride) as u32,
                            c.r_e as u32,
                        );
                    }
                }
                let args = MoeFfnArgs {
                    x_slot: xb.slot,
                    w_slot: wb.slot,
                    y_slot: yb.slot,
                    d_slot: dbuf.slot,
                    k: c.k as u32,
                    ff: c.ff as u32,
                    experts: c.experts as u32,
                    gate_kind: kind,
                    down_kind: kind,
                    flags: MOE_F_PER_EXPERT_WSLOT | MOE_F_GATHER_ROWS,
                    ..Default::default()
                };
                let _ = dev.moe_ffn(0, &args).expect("warmup moe_ffn");
                let mut dsp_ms = Vec::new();
                let mut wall_ms = Vec::new();
                let mut st = GemmStats::default();
                for _ in 0..5 {
                    st = dev.moe_ffn(0, &args).expect("bench moe_ffn");
                    dsp_ms.push(st.dsp_us as f64 / 1000.0);
                    wall_ms.push(st.wall_s * 1000.0);
                }
                dsp_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                wall_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                dev.free_last(wb).unwrap();
                (
                    dsp_ms[dsp_ms.len() / 2],
                    wall_ms[wall_ms.len() / 2],
                    st,
                    exp_w,
                )
            };

            let q4k_res = if c.has_q4k {
                Some(run_kind(&mut dev, MOE_KIND_Q4K_8X8))
            } else {
                None
            };
            let w4_res = run_kind(&mut dev, MOE_KIND_W4A8);

            if let Some((q_ms, q_wall, q_st, q_exp_w)) = q4k_res {
                let q_tops = flops / (q_ms * 1e9);
                eprintln!(
                    "[Wave12-BENCH] {:30} | Q4K_8x8 (W11A) | dsp={:6.2}ms wall={:6.2}ms | {:5.2} TFLOPS | HMX={:4.1}% DEQ={:4.1}% WAIT={:4.1}% | exp={:.2} MiB",
                    c.name,
                    q_ms,
                    q_wall,
                    q_tops,
                    100.0 * q_st.hmx_pcycles as f64 / q_st.pcycles.max(1) as f64,
                    100.0 * q_st.deq_pcycles as f64 / q_st.pcycles.max(1) as f64,
                    100.0 * q_st.wait_pcycles as f64 / q_st.pcycles.max(1) as f64,
                    q_exp_w as f64 / (1024.0 * 1024.0),
                );
            }
            let (w_ms, w_wall, w_st, w_exp_w) = w4_res;
            let w_tops = flops / (w_ms * 1e9);
            let speedup = q4k_res.map(|(q_ms, ..)| q_ms / w_ms).unwrap_or(0.0);
            eprintln!(
                "[Wave12-BENCH] {:30} | W4A8    (W12)  | dsp={:6.2}ms wall={:6.2}ms | {:5.2} TOPS   | HMX={:4.1}% DEQ={:4.1}% WAIT={:4.1}% | r={} c={} st={} pc={:.1}M | exp={:.2} MiB | speedup={:.2}x",
                c.name,
                w_ms,
                w_wall,
                w_tops,
                100.0 * w_st.hmx_pcycles as f64 / w_st.pcycles.max(1) as f64,
                100.0 * w_st.deq_pcycles as f64 / w_st.pcycles.max(1) as f64,
                100.0 * w_st.wait_pcycles as f64 / w_st.pcycles.max(1) as f64,
                w_st.r,
                w_st.c,
                w_st.steps,
                w_st.pcycles as f64 / 1e6,
                w_exp_w as f64 / (1024.0 * 1024.0),
                speedup,
            );

            dev.free_last(dbuf).unwrap();
            dev.free_last(yb).unwrap();
            dev.free_last(xb).unwrap();
        }
    }

    /// Wave 13A live Hexagon v73 silicon microbenchmark & exact parity matrix:
    /// tests MiniCPM5 (`2048x512`, `2560x1024`, `R=1..16`) and Qwen4 (`2048x512`, `R=1..4`)
    /// with full DSP cycle breakdown (HMX%, DEQ%, WAIT%, GB/s, TOPS, R_cap, C_gu, VTCM).
    #[test]
    #[ignore]
    fn v0519_wave13a_w4a8_moe_live_bench() {
        use crate::emu::Emu;
        use crate::wfmt::pack_moe_w4a8_from_f32;
        use crate::{
            moe_matrix_bytes, MoeDesc, MoeFfnArgs, CAPS_ALL, MOE_F_GATHER_ROWS,
            MOE_F_PER_EXPERT_WSLOT, MOE_KIND_W4A8,
        };

        let mut dev = Device::open(1).expect("open Hexagon v73 device");
        assert!(dev.supports_moe_ffn_w4a8(), "missing CAP_W4A8_MOE");

        let round_4k = |n: usize| n.div_ceil(4096) * 4096;
        let tile_idx = |m: usize, k: usize| (m / 2) * 64 + 2 * k + (m & 1);
        let mut seed = 0x5190_cafeu32;
        let mut rand_bell = || -> f32 {
            let mut s = 0f32;
            for _ in 0..3 {
                s += rand_f(&mut seed, 1.0);
            }
            s * 0.25
        };

        // --- Part 1: Exact DSP vs Emu parity across R=1,2,3,4,8 and multi-expert batches ---
        for &(label, k, ff, r_tiles, experts, gather) in &[
            (
                "MiniCPM5_2048x512_R1_E2",
                2048usize,
                512usize,
                1usize,
                2usize,
                true,
            ),
            (
                "MiniCPM5_2048x512_R2_E2",
                2048usize,
                512usize,
                2usize,
                2usize,
                true,
            ),
            (
                "MiniCPM5_2048x512_R3_E2",
                2048usize,
                512usize,
                3usize,
                2usize,
                true,
            ),
            (
                "MiniCPM5_2048x512_R4_E2",
                2048usize,
                512usize,
                4usize,
                2usize,
                true,
            ),
            (
                "MiniCPM5_2048x512_R8_E1",
                2048usize,
                512usize,
                8usize,
                1usize,
                true,
            ),
            (
                "MiniCPM5_2048x512_tiled",
                2048usize,
                512usize,
                3usize,
                2usize,
                false,
            ),
            (
                "MiniCPM5_2560x1024_R3_E2",
                2560usize,
                1024usize,
                3usize,
                2usize,
                true,
            ),
            (
                "MiniCPM5_2560x1024_R4_E2",
                2560usize,
                1024usize,
                4usize,
                2usize,
                true,
            ),
            (
                "MiniCPM5_2560x640_R3_E1",
                2560usize,
                640usize,
                3usize,
                1usize,
                true,
            ),
            // Wave 14 wide Gate/Up and Down strips, including the final 16-tile tail.
            (
                "MiniCPM5_2560x1024_R2_E2",
                2560usize,
                1024usize,
                2usize,
                2usize,
                true,
            ),
        ] {
            let t_rows = r_tiles * 32;
            let x_f32: Vec<f32> = (0..t_rows * k).map(|_| rand_bell()).collect();
            let gb = moe_matrix_bytes(MOE_KIND_W4A8, ff as u32, k as u32);
            let db = moe_matrix_bytes(MOE_KIND_W4A8, k as u32, ff as u32);
            let exp_w = (2 * gb + db).div_ceil(128) * 128;
            let mut all_w = vec![0u8; experts * exp_w];
            for e in 0..experts {
                let wg_f32: Vec<f32> = (0..ff * k).map(|_| rand_bell()).collect();
                let wu_f32: Vec<f32> = (0..ff * k).map(|_| rand_bell()).collect();
                let wd_f32: Vec<f32> = (0..k * ff).map(|_| rand_bell()).collect();
                let dst = &mut all_w[e * exp_w..];
                pack_moe_w4a8_from_f32(&mut dst[..gb], &wg_f32, ff, k);
                pack_moe_w4a8_from_f32(&mut dst[gb..2 * gb], &wu_f32, ff, k);
                pack_moe_w4a8_from_f32(&mut dst[2 * gb..2 * gb + db], &wd_f32, k, ff);
            }

            let y_stride = t_rows * k * 2;
            let xb = dev.alloc(0, round_4k(t_rows * k * 2)).unwrap();
            let wb = dev.alloc(0, round_4k(experts * exp_w)).unwrap();
            let yb = dev.alloc(0, round_4k(experts * y_stride)).unwrap();
            let desc_b = experts * std::mem::size_of::<MoeDesc>();
            let idx_base = (desc_b + 63) & !63;
            let dbuf = dev
                .alloc(0, round_4k(idx_base + experts * r_tiles * 64))
                .unwrap();

            let mut emu = Emu::with_moe_caps(8 << 20, 1, CAPS_ALL);
            let exb = emu.alloc(0, round_4k(t_rows * k * 2)).unwrap();
            let ewb = emu.alloc(0, round_4k(experts * exp_w)).unwrap();
            let eyb = emu.alloc(0, round_4k(experts * y_stride)).unwrap();
            let edbuf = emu
                .alloc(0, round_4k(idx_base + experts * r_tiles * 64))
                .unwrap();

            let fill_pair = |xptr: *mut u8, wptr: *mut u8, dptr: *mut u8, w_slot: u32| unsafe {
                std::ptr::copy_nonoverlapping(all_w.as_ptr(), wptr, all_w.len());
                if gather {
                    let x_u16 = std::slice::from_raw_parts_mut(xptr as *mut u16, t_rows * k);
                    for (i, &v) in x_f32.iter().enumerate() {
                        x_u16[i] = f32_to_f16(v);
                    }
                    let descs = std::slice::from_raw_parts_mut(dptr as *mut MoeDesc, experts);
                    for (e, desc) in descs.iter_mut().enumerate() {
                        let ioff = idx_base + e * r_tiles * 64;
                        let idx_u16 =
                            std::slice::from_raw_parts_mut(dptr.add(ioff) as *mut u16, t_rows);
                        for (r, slot) in idx_u16.iter_mut().enumerate() {
                            // Include some padding rows to exercise GATHER_PAD paths too
                            *slot = if r + 2 >= t_rows {
                                0xffffu16
                            } else {
                                ((r * 7 + e * 3) % t_rows) as u16
                            };
                        }
                        *desc = MoeDesc::with_wslot(
                            ioff as u32,
                            w_slot,
                            (e * exp_w) as u32,
                            (e * y_stride) as u32,
                            r_tiles as u32,
                        );
                    }
                } else {
                    let nkt = k / 32;
                    let x_u16 = std::slice::from_raw_parts_mut(xptr as *mut u16, t_rows * k);
                    for m in 0..t_rows {
                        for kk in 0..k {
                            let tile = (m / 32) * nkt + kk / 32;
                            x_u16[tile * 1024 + tile_idx(m % 32, kk % 32)] =
                                f32_to_f16(x_f32[m * k + kk]);
                        }
                    }
                    let descs = std::slice::from_raw_parts_mut(dptr as *mut MoeDesc, experts);
                    for (e, desc) in descs.iter_mut().enumerate() {
                        *desc = MoeDesc::with_wslot(
                            0,
                            w_slot,
                            (e * exp_w) as u32,
                            (e * y_stride) as u32,
                            r_tiles as u32,
                        );
                    }
                }
            };
            fill_pair(xb.ptr, wb.ptr, dbuf.ptr, wb.slot);
            fill_pair(exb.ptr, ewb.ptr, edbuf.ptr, ewb.slot);

            let flags = MOE_F_PER_EXPERT_WSLOT | if gather { MOE_F_GATHER_ROWS } else { 0 };
            let st_d = dev
                .moe_ffn(
                    0,
                    &MoeFfnArgs {
                        x_slot: xb.slot,
                        w_slot: wb.slot,
                        y_slot: yb.slot,
                        d_slot: dbuf.slot,
                        k: k as u32,
                        ff: ff as u32,
                        experts: experts as u32,
                        gate_kind: MOE_KIND_W4A8,
                        down_kind: MOE_KIND_W4A8,
                        flags,
                        ..Default::default()
                    },
                )
                .expect("live W4A8 parity call");
            emu.moe_ffn(
                0,
                &MoeFfnArgs {
                    x_slot: exb.slot,
                    w_slot: ewb.slot,
                    y_slot: eyb.slot,
                    d_slot: edbuf.slot,
                    k: k as u32,
                    ff: ff as u32,
                    experts: experts as u32,
                    gate_kind: MOE_KIND_W4A8,
                    down_kind: MOE_KIND_W4A8,
                    flags,
                    ..Default::default()
                },
            )
            .expect("emu W4A8 parity call");

            let dy =
                unsafe { std::slice::from_raw_parts(yb.ptr as *const u16, experts * t_rows * k) };
            let ey =
                unsafe { std::slice::from_raw_parts(eyb.ptr as *const u16, experts * t_rows * k) };
            let (mut dot_de, mut nd, mut ne, mut max_diff) = (0f64, 0f64, 0f64, 0f64);
            for (&a, &b) in dy.iter().zip(ey) {
                let fa = f16_to_f32(a) as f64;
                let fb = f16_to_f32(b) as f64;
                dot_de += fa * fb;
                nd += fa * fa;
                ne += fb * fb;
                max_diff = max_diff.max((fa - fb).abs());
            }
            let cos_de = dot_de / (nd.sqrt() * ne.sqrt());
            eprintln!(
                "[W13A-PARITY] {:26} | DSP↔Emu cos={:.7} max_diff={:.5} | r_cap={} c_gu={}",
                label, cos_de, max_diff, st_d.r, st_d.c
            );
            assert!(
                cos_de > 0.9998,
                "{label}: DSP vs Emu cosine mismatch: {cos_de:.7}"
            );
            if std::env::var("OXN_W13A_DUMP_REF").is_ok() {
                let path = format!("/tmp/wave12b_ref_{label}.bin");
                let bytes = unsafe {
                    std::slice::from_raw_parts(yb.ptr as *const u8, experts * t_rows * k * 2)
                };
                std::fs::write(&path, bytes).expect("write wave12b ref");
            } else if std::env::var("OXN_W13A_CHECK_REF").is_ok() {
                let path = format!("/tmp/wave12b_ref_{label}.bin");
                if let Ok(ref_bytes) = std::fs::read(&path) {
                    let ry: &[u16] = unsafe {
                        std::slice::from_raw_parts(ref_bytes.as_ptr() as *const u16, dy.len())
                    };
                    let (mut dot_r, mut nd_r, mut nr_r, mut max_r) = (0f64, 0f64, 0f64, 0f64);
                    for (&a, &b) in dy.iter().zip(ry) {
                        let fa = f16_to_f32(a) as f64;
                        let fb = f16_to_f32(b) as f64;
                        dot_r += fa * fb;
                        nd_r += fa * fa;
                        nr_r += fb * fb;
                        max_r = max_r.max((fa - fb).abs());
                    }
                    let cos_ref = dot_r / (nd_r.sqrt() * nr_r.sqrt());
                    eprintln!(
                        "[W13A-VS-W12B] {:26} | W13A↔W12B cos={:.8} max_diff={:.5}",
                        label, cos_ref, max_r
                    );
                    assert!(
                        cos_ref >= 0.99999,
                        "{label}: Wave 13A vs Wave 12B cosine below 0.99999: {cos_ref:.8}"
                    );
                }
            }

            dev.free_last(dbuf).unwrap();
            dev.free_last(yb).unwrap();
            dev.free_last(wb).unwrap();
            dev.free_last(xb).unwrap();
        }

        // --- Part 2: Live Hexagon v73 Microbenchmark across R=1..16 ---
        struct Case {
            name: &'static str,
            k: usize,
            ff: usize,
            experts: usize,
            r_e: usize,
        }
        let cases = [
            Case {
                name: "MiniCPM5_2048x512_R1_E160",
                k: 2048,
                ff: 512,
                experts: 160,
                r_e: 1,
            },
            Case {
                name: "MiniCPM5_2048x512_R2_E160",
                k: 2048,
                ff: 512,
                experts: 160,
                r_e: 2,
            },
            Case {
                name: "MiniCPM5_2048x512_R4_E160",
                k: 2048,
                ff: 512,
                experts: 160,
                r_e: 4,
            },
            Case {
                name: "MiniCPM5_2048x512_R7_E160",
                k: 2048,
                ff: 512,
                experts: 160,
                r_e: 7,
            },
            Case {
                name: "MiniCPM5_2048x512_R8_E160",
                k: 2048,
                ff: 512,
                experts: 160,
                r_e: 8,
            },
            Case {
                name: "MiniCPM5_2048x512_R16_E16",
                k: 2048,
                ff: 512,
                experts: 16,
                r_e: 16,
            },
            Case {
                name: "MiniCPM5_2560x1024_R1_E160",
                k: 2560,
                ff: 1024,
                experts: 160,
                r_e: 1,
            },
            Case {
                name: "MiniCPM5_2560x1024_R2_E160",
                k: 2560,
                ff: 1024,
                experts: 160,
                r_e: 2,
            },
            Case {
                name: "MiniCPM5_2560x1024_R4_E160",
                k: 2560,
                ff: 1024,
                experts: 160,
                r_e: 4,
            },
            Case {
                name: "Qwen4_2048x512_R2_E256",
                k: 2048,
                ff: 512,
                experts: 256,
                r_e: 2,
            },
            Case {
                name: "Qwen4_2048x512_R4_E256",
                k: 2048,
                ff: 512,
                experts: 256,
                r_e: 4,
            },
        ];

        for c in &cases {
            let t_tok = 2048usize;
            let total_r = c.experts * c.r_e;
            let padded_rows = total_r * 32;
            let flops = 6.0 * (padded_rows as f64) * (c.k as f64) * (c.ff as f64);

            let xb = dev.alloc(0, round_4k(t_tok * c.k * 2)).unwrap();
            unsafe {
                let x_u16 = std::slice::from_raw_parts_mut(xb.ptr as *mut u16, t_tok * c.k);
                for (i, v) in x_u16.iter_mut().enumerate() {
                    *v = f32_to_f16((((i * 37) & 255) as f32 - 128.0) * 0.005);
                }
            }
            let y_stride = c.r_e * (c.k / 32) * 2048;
            let y_slots = 32usize.min(c.experts).max(1);
            let yb = dev.alloc(0, round_4k(y_slots * y_stride)).unwrap();
            let desc_b = c.experts * std::mem::size_of::<MoeDesc>();
            let idx_base = (desc_b + 63) & !63;
            let dbuf = dev.alloc(0, round_4k(idx_base + total_r * 64)).unwrap();

            let gb = moe_matrix_bytes(MOE_KIND_W4A8, c.ff as u32, c.k as u32);
            let db = moe_matrix_bytes(MOE_KIND_W4A8, c.k as u32, c.ff as u32);
            let exp_w = (2 * gb + db).div_ceil(128) * 128;
            let n_unique = if exp_w > 2_500_000 { 8usize } else { 16usize };
            let wb = dev.alloc(0, round_4k(n_unique * exp_w)).unwrap();
            let mut one_exp = vec![0x88u8; exp_w];
            let fill_scales = |buf: &mut [u8], o: usize, k: usize| {
                let nkt = k / 32;
                let nib_b = nkt * 512;
                let strip_b = nib_b + 256;
                for ot in 0..o / 32 {
                    let s = &mut buf[ot * strip_b..(ot + 1) * strip_b];
                    for nl in 0..32 {
                        s[nib_b + nl * 4..nib_b + (nl + 1) * 4]
                            .copy_from_slice(&0.05f32.to_le_bytes());
                        s[nib_b + 128 + nl * 4..nib_b + 128 + (nl + 1) * 4]
                            .copy_from_slice(&0i32.to_le_bytes());
                    }
                }
            };
            fill_scales(&mut one_exp[..gb], c.ff, c.k);
            fill_scales(&mut one_exp[gb..2 * gb], c.ff, c.k);
            fill_scales(&mut one_exp[2 * gb..2 * gb + db], c.k, c.ff);
            for u in 0..n_unique {
                unsafe {
                    std::ptr::copy_nonoverlapping(one_exp.as_ptr(), wb.ptr.add(u * exp_w), exp_w);
                }
            }
            unsafe {
                let descs = std::slice::from_raw_parts_mut(dbuf.ptr as *mut MoeDesc, c.experts);
                for (e, desc) in descs.iter_mut().enumerate() {
                    let ioff = idx_base + e * c.r_e * 64;
                    let idx_u16 =
                        std::slice::from_raw_parts_mut(dbuf.ptr.add(ioff) as *mut u16, c.r_e * 32);
                    for (r, slot) in idx_u16.iter_mut().enumerate() {
                        *slot = ((e * 13 + r) % t_tok) as u16;
                    }
                    *desc = MoeDesc::with_wslot(
                        ioff as u32,
                        wb.slot,
                        ((e % n_unique) * exp_w) as u32,
                        ((e % y_slots) * y_stride) as u32,
                        c.r_e as u32,
                    );
                }
            }
            let args = MoeFfnArgs {
                x_slot: xb.slot,
                w_slot: wb.slot,
                y_slot: yb.slot,
                d_slot: dbuf.slot,
                k: c.k as u32,
                ff: c.ff as u32,
                experts: c.experts as u32,
                gate_kind: MOE_KIND_W4A8,
                down_kind: MOE_KIND_W4A8,
                flags: MOE_F_PER_EXPERT_WSLOT | MOE_F_GATHER_ROWS,
                ..Default::default()
            };
            let _ = dev.moe_ffn(0, &args).expect("warmup moe_ffn");
            let mut dsp_ms = Vec::new();
            let mut wall_ms = Vec::new();
            let mut st = GemmStats::default();
            for _ in 0..5 {
                st = dev.moe_ffn(0, &args).expect("bench moe_ffn");
                dsp_ms.push(st.dsp_us as f64 / 1000.0);
                wall_ms.push(st.wall_s * 1000.0);
            }
            dsp_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            wall_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_ms = dsp_ms[dsp_ms.len() / 2];
            let med_wall = wall_ms[wall_ms.len() / 2];
            let tops = flops / (med_ms * 1e9);
            let total_w_bytes = (c.experts * exp_w) as f64;
            let total_xy_bytes = (padded_rows * c.k * 2 * 2) as f64; // X read + Y write
            let eff_gbs = (total_w_bytes + total_xy_bytes) / (med_ms * 1e6);
            let hmx_pct = 100.0 * st.hmx_pcycles as f64 / st.pcycles.max(1) as f64;
            let deq_pct = 100.0 * st.deq_pcycles as f64 / st.pcycles.max(1) as f64;
            let wait_pct = 100.0 * st.wait_pcycles as f64 / st.pcycles.max(1) as f64;
            eprintln!(
                "[W13A-BENCH] {:27} | dsp={:6.2}ms wall={:6.2}ms | {:5.2} TOPS | {:5.1} GB/s | HMX={:4.1}% DEQ={:4.1}% WAIT={:4.1}% | r_cap={:2} c_gu={} st={:4} pc={:5.1}M",
                c.name, med_ms, med_wall, tops, eff_gbs, hmx_pct, deq_pct, wait_pct,
                st.r, st.c, st.steps, st.pcycles as f64 / 1e6
            );

            dev.free_last(wb).unwrap();
            dev.free_last(dbuf).unwrap();
            dev.free_last(yb).unwrap();
            dev.free_last(xb).unwrap();
        }
    }

    /// Wave 13B live Hexagon v73 silicon cliff-bracketing (`447/448/449`, `511/512/513`),
    /// skewed real-routing (`1 tall + 159 short`, `2 shexp + 160 routed`, interleaved tall/short),
    /// and partial-cache pre-quantization (`2560x1024 R=4 T=2048`) bit-exact parity + microbench.
    #[test]
    #[ignore]
    fn v0519_wave13b_w4a8_cliff_and_prequant_live_bench() {
        use crate::emu::Emu;
        use crate::wfmt::pack_moe_w4a8_from_f32;
        use crate::{
            moe_matrix_bytes, MoeDesc, MoeFfnArgs, CAPS_ALL, MOE_F_GATHER_ROWS,
            MOE_F_PER_EXPERT_WSLOT, MOE_GATHER_PAD, MOE_KIND_W4A8,
        };

        let mut dev = Device::open(1).expect("open Hexagon v73 device");
        assert!(dev.supports_moe_ffn_w4a8(), "missing CAP_W4A8_MOE");
        let round_4k = |n: usize| n.div_ceil(4096) * 4096;
        let mut seed = 0x519b_beefu32;
        let mut rand_bell = || -> f32 {
            let mut s = 0f32;
            for _ in 0..3 {
                s += rand_f(&mut seed, 1.0);
            }
            s * 0.25
        };

        // Part 1: Bit-exact parity across cliff-bracketing, interleaved tall/short, and partial-cache shapes
        let parity_cases: &[(&str, usize, usize, usize, &[usize])] = &[
            ("w13b_cliff_447_2048x512", 2048, 512, 512, &[447, 60, 30]),
            ("w13b_cliff_448_2048x512", 2048, 512, 512, &[448, 60, 30]),
            ("w13b_cliff_449_2048x512", 2048, 512, 512, &[449, 60, 30]),
            ("w13b_cliff_511_2048x512", 2048, 512, 512, &[511, 60, 30]),
            ("w13b_cliff_512_2048x512", 2048, 512, 512, &[512, 60, 30]),
            ("w13b_cliff_513_2048x512", 2048, 512, 513, &[512, 1, 60, 30]),
            (
                "w13b_interleaved_2048x512",
                2048,
                512,
                512,
                &[64, 512, 96, 480, 32],
            ),
            (
                "w13b_partial_2560x1024",
                2560,
                1024,
                2048,
                &[128, 128, 128, 128],
            ),
        ];

        for &(label, k, ff, t_tok, row_counts) in parity_cases {
            let experts = row_counts.len();
            let r_list: Vec<usize> = row_counts.iter().map(|&r| r.div_ceil(32)).collect();
            let total_r: usize = r_list.iter().sum();
            let x_f32: Vec<f32> = (0..t_tok * k).map(|_| rand_bell()).collect();
            let gb = moe_matrix_bytes(MOE_KIND_W4A8, ff as u32, k as u32);
            let db = moe_matrix_bytes(MOE_KIND_W4A8, k as u32, ff as u32);
            let exp_w = (2 * gb + db).div_ceil(128) * 128;
            let mut all_w = vec![0u8; experts * exp_w];
            for e in 0..experts {
                let wg: Vec<f32> = (0..ff * k).map(|_| rand_bell()).collect();
                let wu: Vec<f32> = (0..ff * k).map(|_| rand_bell()).collect();
                let wd: Vec<f32> = (0..k * ff).map(|_| rand_bell()).collect();
                let dst = &mut all_w[e * exp_w..];
                pack_moe_w4a8_from_f32(&mut dst[..gb], &wg, ff, k);
                pack_moe_w4a8_from_f32(&mut dst[gb..2 * gb], &wu, ff, k);
                pack_moe_w4a8_from_f32(&mut dst[2 * gb..2 * gb + db], &wd, k, ff);
            }

            let y_total_bytes = total_r * (k / 32) * 2048;
            let desc_b = experts * std::mem::size_of::<MoeDesc>();
            let idx_base = (desc_b + 63) & !63;
            let xb = dev.alloc(0, round_4k(t_tok * k * 2)).unwrap();
            let wb = dev.alloc(0, round_4k(experts * exp_w)).unwrap();
            let yb = dev.alloc(0, round_4k(y_total_bytes)).unwrap();
            let dbuf = dev.alloc(0, round_4k(idx_base + total_r * 64)).unwrap();

            let mut emu = Emu::with_moe_caps(8 << 20, 1, CAPS_ALL);
            let exb = emu.alloc(0, round_4k(t_tok * k * 2)).unwrap();
            let ewb = emu.alloc(0, round_4k(experts * exp_w)).unwrap();
            let eyb = emu.alloc(0, round_4k(y_total_bytes)).unwrap();
            let edbuf = emu.alloc(0, round_4k(idx_base + total_r * 64)).unwrap();

            let fill = |xptr: *mut u8, wptr: *mut u8, dptr: *mut u8, w_slot: u32| unsafe {
                std::ptr::copy_nonoverlapping(all_w.as_ptr(), wptr, all_w.len());
                let x_u16 = std::slice::from_raw_parts_mut(xptr as *mut u16, t_tok * k);
                for (i, &v) in x_f32.iter().enumerate() {
                    x_u16[i] = f32_to_f16(v);
                }
                let descs = std::slice::from_raw_parts_mut(dptr as *mut MoeDesc, experts);
                let mut ioff = idx_base;
                let mut yoff = 0usize;
                for e in 0..experts {
                    let rt = r_list[e];
                    let valid_rows = row_counts[e];
                    let idx_u16 =
                        std::slice::from_raw_parts_mut(dptr.add(ioff) as *mut u16, rt * 32);
                    for (r, slot) in idx_u16.iter_mut().enumerate() {
                        *slot = if r < valid_rows {
                            ((r * 17 + e * 31) % t_tok) as u16
                        } else {
                            MOE_GATHER_PAD
                        };
                    }
                    descs[e] = MoeDesc::with_wslot(
                        ioff as u32,
                        w_slot,
                        (e * exp_w) as u32,
                        yoff as u32,
                        rt as u32,
                    );
                    ioff += rt * 64;
                    yoff += rt * (k / 32) * 2048;
                }
            };
            fill(xb.ptr, wb.ptr, dbuf.ptr, wb.slot);
            fill(exb.ptr, ewb.ptr, edbuf.ptr, ewb.slot);

            let flags = MOE_F_PER_EXPERT_WSLOT | MOE_F_GATHER_ROWS;
            let st_d = dev
                .moe_ffn(
                    0,
                    &MoeFfnArgs {
                        x_slot: xb.slot,
                        w_slot: wb.slot,
                        y_slot: yb.slot,
                        d_slot: dbuf.slot,
                        k: k as u32,
                        ff: ff as u32,
                        experts: experts as u32,
                        gate_kind: MOE_KIND_W4A8,
                        down_kind: MOE_KIND_W4A8,
                        flags,
                        ..Default::default()
                    },
                )
                .expect("live W13B parity call");
            emu.moe_ffn(
                0,
                &MoeFfnArgs {
                    x_slot: exb.slot,
                    w_slot: ewb.slot,
                    y_slot: eyb.slot,
                    d_slot: edbuf.slot,
                    k: k as u32,
                    ff: ff as u32,
                    experts: experts as u32,
                    gate_kind: MOE_KIND_W4A8,
                    down_kind: MOE_KIND_W4A8,
                    flags,
                    ..Default::default()
                },
            )
            .expect("emu W13B parity call");

            let dy = unsafe { std::slice::from_raw_parts(yb.ptr as *const u16, total_r * 32 * k) };
            let ey = unsafe { std::slice::from_raw_parts(eyb.ptr as *const u16, total_r * 32 * k) };
            let (mut dot, mut nd, mut ne, mut max_d) = (0f64, 0f64, 0f64, 0f64);
            for (&a, &b) in dy.iter().zip(ey) {
                let fa = f16_to_f32(a) as f64;
                let fb = f16_to_f32(b) as f64;
                dot += fa * fb;
                nd += fa * fa;
                ne += fb * fb;
                max_d = max_d.max((fa - fb).abs());
            }
            let cos = dot / (nd.sqrt() * ne.sqrt());
            eprintln!(
                "[W13B-PARITY] {:26} | DSP↔Emu cos={:.7} max_diff={:.5} | r_cap={} c_gu={} st={}",
                label, cos, max_d, st_d.r, st_d.c, st_d.steps
            );
            assert!(
                cos > 0.9998,
                "{label}: DSP vs Emu cosine mismatch: {cos:.7}"
            );

            if std::env::var("OXN_W13A_DUMP_REF").is_ok() {
                let path = format!("/tmp/wave12b_ref_{label}.bin");
                let bytes =
                    unsafe { std::slice::from_raw_parts(yb.ptr as *const u8, y_total_bytes) };
                std::fs::write(&path, bytes).expect("write ref");
            } else if std::env::var("OXN_W13A_CHECK_REF").is_ok() {
                let path = format!("/tmp/wave12b_ref_{label}.bin");
                if let Ok(ref_bytes) = std::fs::read(&path) {
                    let ry = unsafe {
                        std::slice::from_raw_parts(ref_bytes.as_ptr() as *const u16, dy.len())
                    };
                    let (mut dr, mut ndr, mut nrr, mut mr) = (0f64, 0f64, 0f64, 0f64);
                    for (&a, &b) in dy.iter().zip(ry) {
                        let fa = f16_to_f32(a) as f64;
                        let fb = f16_to_f32(b) as f64;
                        dr += fa * fb;
                        ndr += fa * fa;
                        nrr += fb * fb;
                        mr = mr.max((fa - fb).abs());
                    }
                    let cos_r = dr / (ndr.sqrt() * nrr.sqrt());
                    eprintln!(
                        "[W13B-VS-W13A] {:26} | W13B↔W13A cos={:.8} max_diff={:.5}",
                        label, cos_r, mr
                    );
                    assert!(
                        cos_r >= 0.9999999 && mr == 0.0,
                        "{label}: Wave 13B not bit-exact vs Wave 13A: cos={cos_r:.8} max_diff={mr:.5}"
                    );
                }
            }

            dev.free_last(dbuf).unwrap();
            dev.free_last(yb).unwrap();
            dev.free_last(wb).unwrap();
            dev.free_last(xb).unwrap();
        }

        // Part 2: Live Hexagon v73 cliff + skewed real-routing microbenchmark
        struct SkewCase {
            name: &'static str,
            k: usize,
            ff: usize,
            t_tok: usize,
            tall_n: usize,
            tall_r: usize,
            short_n: usize,
            short_r: usize,
        }
        let skew_cases = [
            SkewCase {
                name: "Cliff_2048x512_R14_E16",
                k: 2048,
                ff: 512,
                t_tok: 1024,
                tall_n: 16,
                tall_r: 14,
                short_n: 0,
                short_r: 0,
            },
            SkewCase {
                name: "Cliff_2048x512_R15_E16",
                k: 2048,
                ff: 512,
                t_tok: 1024,
                tall_n: 16,
                tall_r: 15,
                short_n: 0,
                short_r: 0,
            },
            SkewCase {
                name: "Cliff_2048x512_R16_E16",
                k: 2048,
                ff: 512,
                t_tok: 1024,
                tall_n: 16,
                tall_r: 16,
                short_n: 0,
                short_r: 0,
            },
            SkewCase {
                name: "Skew_1xR16_159xR2_2048",
                k: 2048,
                ff: 512,
                t_tok: 1024,
                tall_n: 1,
                tall_r: 16,
                short_n: 159,
                short_r: 2,
            },
            SkewCase {
                name: "Skew_2xR16_160xR3_2048",
                k: 2048,
                ff: 512,
                t_tok: 1024,
                tall_n: 2,
                tall_r: 16,
                short_n: 160,
                short_r: 3,
            },
            SkewCase {
                name: "Skew_1xR16_159xR4_2048",
                k: 2048,
                ff: 512,
                t_tok: 2048,
                tall_n: 1,
                tall_r: 16,
                short_n: 159,
                short_r: 4,
            },
            SkewCase {
                name: "Skew_1xR16_159xR2_2560",
                k: 2560,
                ff: 1024,
                t_tok: 1024,
                tall_n: 1,
                tall_r: 16,
                short_n: 159,
                short_r: 2,
            },
        ];

        for c in &skew_cases {
            let experts = c.tall_n + c.short_n;
            let total_r = c.tall_n * c.tall_r + c.short_n * c.short_r;
            let padded_rows = total_r * 32;
            let flops = 6.0 * (padded_rows as f64) * (c.k as f64) * (c.ff as f64);

            let xb = dev.alloc(0, round_4k(c.t_tok * c.k * 2)).unwrap();
            unsafe {
                let x_u16 = std::slice::from_raw_parts_mut(xb.ptr as *mut u16, c.t_tok * c.k);
                for (i, v) in x_u16.iter_mut().enumerate() {
                    *v = f32_to_f16((((i * 37) & 255) as f32 - 128.0) * 0.005);
                }
            }
            let max_r_e = c.tall_r.max(c.short_r);
            let y_stride = max_r_e * (c.k / 32) * 2048;
            let y_slots = 16usize.min(experts).max(1);
            let yb = dev.alloc(0, round_4k(y_slots * y_stride)).unwrap();
            let desc_b = experts * std::mem::size_of::<MoeDesc>();
            let idx_base = (desc_b + 63) & !63;
            let dbuf = dev.alloc(0, round_4k(idx_base + total_r * 64)).unwrap();

            let gb = moe_matrix_bytes(MOE_KIND_W4A8, c.ff as u32, c.k as u32);
            let db = moe_matrix_bytes(MOE_KIND_W4A8, c.k as u32, c.ff as u32);
            let exp_w = (2 * gb + db).div_ceil(128) * 128;
            let n_unique = if exp_w > 2_500_000 { 8usize } else { 16usize };
            let wb = dev.alloc(0, round_4k(n_unique * exp_w)).unwrap();
            let mut one_exp = vec![0x88u8; exp_w];
            let fill_scales = |buf: &mut [u8], o: usize, k: usize| {
                let nkt = k / 32;
                let nib_b = nkt * 512;
                let strip_b = nib_b + 256;
                for ot in 0..o / 32 {
                    let s = &mut buf[ot * strip_b..(ot + 1) * strip_b];
                    for nl in 0..32 {
                        s[nib_b + nl * 4..nib_b + (nl + 1) * 4]
                            .copy_from_slice(&0.05f32.to_le_bytes());
                        s[nib_b + 128 + nl * 4..nib_b + 128 + (nl + 1) * 4]
                            .copy_from_slice(&0i32.to_le_bytes());
                    }
                }
            };
            fill_scales(&mut one_exp[..gb], c.ff, c.k);
            fill_scales(&mut one_exp[gb..2 * gb], c.ff, c.k);
            fill_scales(&mut one_exp[2 * gb..2 * gb + db], c.k, c.ff);
            for u in 0..n_unique {
                unsafe {
                    std::ptr::copy_nonoverlapping(one_exp.as_ptr(), wb.ptr.add(u * exp_w), exp_w);
                }
            }
            unsafe {
                let descs = std::slice::from_raw_parts_mut(dbuf.ptr as *mut MoeDesc, experts);
                let mut ioff = idx_base;
                for (e, desc) in descs.iter_mut().enumerate() {
                    let re = if e < c.tall_n { c.tall_r } else { c.short_r };
                    let idx_u16 =
                        std::slice::from_raw_parts_mut(dbuf.ptr.add(ioff) as *mut u16, re * 32);
                    for (r, slot) in idx_u16.iter_mut().enumerate() {
                        *slot = ((e * 13 + r) % c.t_tok) as u16;
                    }
                    *desc = MoeDesc::with_wslot(
                        ioff as u32,
                        wb.slot,
                        ((e % n_unique) * exp_w) as u32,
                        ((e % y_slots) * y_stride) as u32,
                        re as u32,
                    );
                    ioff += re * 64;
                }
            }
            let args = MoeFfnArgs {
                x_slot: xb.slot,
                w_slot: wb.slot,
                y_slot: yb.slot,
                d_slot: dbuf.slot,
                k: c.k as u32,
                ff: c.ff as u32,
                experts: experts as u32,
                gate_kind: MOE_KIND_W4A8,
                down_kind: MOE_KIND_W4A8,
                flags: MOE_F_PER_EXPERT_WSLOT | MOE_F_GATHER_ROWS,
                ..Default::default()
            };
            let _ = dev.moe_ffn(0, &args).expect("warmup skew moe_ffn");
            let mut dsp_ms = Vec::new();
            let mut wall_ms = Vec::new();
            let mut st = GemmStats::default();
            for _ in 0..5 {
                st = dev.moe_ffn(0, &args).expect("bench skew moe_ffn");
                dsp_ms.push(st.dsp_us as f64 / 1000.0);
                wall_ms.push(st.wall_s * 1000.0);
            }
            dsp_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            wall_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_ms = dsp_ms[dsp_ms.len() / 2];
            let med_wall = wall_ms[wall_ms.len() / 2];
            let tops = flops / (med_ms * 1e9);
            let hmx_pct = 100.0 * st.hmx_pcycles as f64 / st.pcycles.max(1) as f64;
            let deq_pct = 100.0 * st.deq_pcycles as f64 / st.pcycles.max(1) as f64;
            let wait_pct = 100.0 * st.wait_pcycles as f64 / st.pcycles.max(1) as f64;
            eprintln!(
                "[W13B-SKEW] {:27} | dsp={:6.2}ms wall={:6.2}ms | {:5.2} TOPS | HMX={:4.1}% DEQ={:4.1}% WAIT={:4.1}% | r_cap={:2} c_gu={} st={:4} pc={:5.1}M",
                c.name, med_ms, med_wall, tops, hmx_pct, deq_pct, wait_pct,
                st.r, st.c, st.steps, st.pcycles as f64 / 1e6
            );

            dev.free_last(wb).unwrap();
            dev.free_last(dbuf).unwrap();
            dev.free_last(yb).unwrap();
            dev.free_last(xb).unwrap();
        }
    }
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
mod probes;

#[cfg(test)]
mod jit_lab;

#[cfg(all(test, target_os = "linux"))]
mod vdraft_host_recovery_tests {
    use std::path::Path;
    use std::process::Command;

    #[test]
    fn vdraft_args_rejection_keeps_host_healthy_and_fatal_errors_poison() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../npu/oxn");
        let inc = std::env::var("FASTRPC_INC").unwrap_or_else(|_| "/usr/include/fastrpc".into());
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("test_vdraft_recovery.c");
        let bin = dir.path().join("test_vdraft_recovery");
        std::fs::write(
            &src,
            r#"
#define dlopen fake_dlopen
#define dlclose fake_dlclose
#define dlsym fake_dlsym
#include "oxn_host.c"
#include <assert.h>

static int mode;
void *fake_dlopen(const char *p, int f) { (void)p; (void)f; return &mode; }
int fake_dlclose(void *p) { (void)p; return 0; }
void *fake_dlsym(void *p, const char *n) { (void)p; (void)n; return NULL; }
static int fake_close(remote_handle64 h) { (void)h; return 0; }
static int fake_invoke(remote_handle64 h, uint32_t sc, remote_arg *ra) {
    (void)h; (void)sc;
    const struct oxn_cmd *cmd = (const struct oxn_cmd *)ra[0].buf.pv;
    struct oxn_rsp *rsp = (struct oxn_rsp *)ra[1].buf.pv;
    rsp->op = cmd->op;
    rsp->magic = OXN_MAGIC;
    if (mode >= 5) {
        rsp->status = mode == 6 ? OXN_E_GEMM_KERNEL : OXN_E_BATCH_ARGS;
        if (mode == 7) rsp->op = OXN_OP_GEMM;
        return mode == 8 ? -1 : rsp->status;
    }
    if (mode == 1) {
        rsp->status = OXN_E_VDRAFT_ARGS;
        rsp->v[OXN_V_DETAIL] = cmd->a[OXN_VDRAFT_NEW_POS];
        return OXN_E_VDRAFT_ARGS;
    }
    if (mode == 2) {
        rsp->status = OXN_E_VDRAFT_ARGS;
        rsp->magic = 0;
        return OXN_E_VDRAFT_ARGS;
    }
    if (mode == 3) {
        rsp->status = OXN_E_VDRAFT_ARGS;
        return -1;
    }
    if (mode == 4) {
        rsp->status = OXN_E_VDRAFT_KERNEL;
        return OXN_E_VDRAFT_KERNEL;
    }
    rsp->status = 0;
    return 0;
}

static struct oxn_host *make_host(void) {
    struct oxn_host *h = calloc(1, sizeof *h);
    assert(h);
    h->n = 1;
    h->s[0].handle_open = 1;
    h->s[0].caps = OXN_CAP_VTCM_DRAFT;
    h->s[0].vtcm = OXN_VDRAFT_VTCM_MIN_BYTES;
    h->s[0].sv[0].bytes = OXN_VDRAFT_TARGET_H_BYTES;
    h->invoke = fake_invoke;
    h->close_ = fake_close;
    g_host = h;
    return h;
}

int main(void) {
    struct oxn_rsp rsp;
    char err[256];
    uint32_t rewind[9] = { OXN_VDRAFT_REWIND_KV, 0, 0, 0, 0, 0, 511, 0, 0 };
    uint32_t crc[9]    = { OXN_VDRAFT_CRC, 0, 0, 0, 0, 0, 0, 0, 0 };
    uint32_t reset[9]  = { OXN_VDRAFT_RESET_KV, 0, 0, 0, 0, 0, 0, 0, 0 };
    uint32_t step[9]   = { OXN_VDRAFT_STEP, 0, 0, OXN_VDRAFT_TARGET_H_BYTES, 1, 3, 0, 0, 0 };

    /* Recoverable OXN_E_VDRAFT_ARGS on REWIND_KV must not poison h->failed. */
    struct oxn_host *h = make_host();
    mode = 1;
    assert(oxn_host_cmd(h, 0, OXN_OP_VTCM_DRAFT, rewind, 9, &rsp, NULL, err, sizeof err) == -1);
    assert(oxn_host_failed(h) == 0);
    assert(rsp.status == OXN_E_VDRAFT_ARGS);
    mode = 0;
    assert(oxn_host_cmd(h, 0, OXN_OP_VTCM_DRAFT, crc, 9, &rsp, NULL, err, sizeof err) == 0);
    assert(oxn_host_cmd(h, 0, OXN_OP_VTCM_DRAFT, reset, 9, &rsp, NULL, err, sizeof err) == 0);
    assert(oxn_host_cmd(h, 0, OXN_OP_VTCM_DRAFT, step, 9, &rsp, NULL, err, sizeof err) == 0);
    assert(oxn_host_close_device(h, -1, 0) == 0);

    /* Only a confirmed pre-execution rejection permits the next batch. */
    struct oxn_cmd list = { .op = OXN_OP_ECHO, .ver = OXN_PROTO_VER };
    uint32_t batch[] = {0, 0, 1, 0};
    for (int m = 5; m <= 8; ++m) {
        h = make_host();
        h->s[0].caps |= OXN_CAP_BATCH;
        h->s[0].bufs[0].p = &list;
        mode = m;
        assert(oxn_host_cmd(h, 0, OXN_OP_BATCH, batch, 4, &rsp, NULL, err, sizeof err) == -1);
        assert(oxn_host_failed(h) == (m != 5));
        mode = 0;
        assert(oxn_host_cmd(h, 0, OXN_OP_BATCH, batch, 4, &rsp, NULL, err, sizeof err) == (m == 5 ? 0 : -1));
        h->s[0].bufs[0].p = NULL;
        assert(oxn_host_close_device(h, -1, 0) == 0);
    }

    /* Bad magic, transport error, and OXN_E_VDRAFT_KERNEL must still poison h->failed. */
    for (int m = 2; m <= 4; ++m) {
        h = make_host();
        mode = m;
        assert(oxn_host_cmd(h, 0, OXN_OP_VTCM_DRAFT, rewind, 9, &rsp, NULL, err, sizeof err) == -1);
        assert(oxn_host_failed(h) == 1);
        assert(oxn_host_close_device(h, -1, 0) == 0);
    }
    return 0;
}
"#,
        )
        .unwrap();
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
        let status = Command::new(&cc)
            .arg("-std=gnu11")
            .arg("-Wall")
            .arg("-Wextra")
            .arg(format!("-I{}", root.join("host").display()))
            .arg(format!("-I{}", root.join("common").display()))
            .arg(format!("-I{inc}"))
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .arg("-ldl")
            .arg("-pthread")
            .status()
            .expect("compile fake-transport oxn_host recovery test");
        assert!(status.success(), "cc failed: {status}");
        let status = Command::new(&bin)
            .status()
            .expect("run fake-transport oxn_host recovery test");
        assert!(status.success(), "test binary failed: {status}");
    }
}
