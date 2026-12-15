//! CPU indices are scheduling hints. Darwin chooses the actual core.
use std::{
    io,
    sync::{atomic::AtomicU32, OnceLock},
};

pub fn is_apple_silicon() -> bool {
    cfg!(target_arch = "aarch64")
}

/// Size compute teams to the performance cores. Darwin controls placement.
pub fn performance_cpus() -> usize {
    topology().0.max(1)
}

pub(super) fn topology() -> (usize, usize) {
    static LEVELS: OnceLock<(usize, usize)> = OnceLock::new();
    *LEVELS.get_or_init(|| {
        fn count(name: &std::ffi::CStr) -> usize {
            let mut n = 0u32;
            let mut len = size_of::<u32>();
            // SAFETY: name is terminated and the output buffer holds one integer.
            let rc = unsafe {
                libc::sysctlbyname(
                    name.as_ptr(),
                    (&raw mut n).cast(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 {
                n as usize
            } else {
                0
            }
        }
        let p = count(c"hw.perflevel0.physicalcpu");
        let e = count(c"hw.perflevel1.physicalcpu");
        if p == 0 {
            (
                std::thread::available_parallelism().map_or(1, usize::from),
                0,
            )
        } else {
            (p, e)
        }
    })
}
pub fn allowed_cpus() -> usize {
    let (p, e) = topology();
    p + e
}
pub fn online_allowed_cpus() -> Vec<usize> {
    (0..allowed_cpus()).collect()
}
pub(super) fn in_mask(cpu: usize, _: &Affinity) -> bool {
    cpu < allowed_cpus()
}
pub fn gettid() -> u32 {
    // SAFETY: the calling thread remains live.
    unsafe { libc::pthread_mach_thread_np(libc::pthread_self()) }
}
unsafe extern "C" {
    fn mach_port_deallocate(task: libc::mach_port_t, port: libc::mach_port_t) -> i32;
    fn pthread_set_qos_class_self_np(class: u32, priority: i32) -> i32;
    fn pthread_get_qos_class_np(
        thread: libc::pthread_t,
        class: *mut u32,
        priority: *mut i32,
    ) -> i32;
}
#[derive(Default, Copy, Clone)]
pub struct Affinity {
    class: u32,
    priority: i32,
}
fn result(rc: i32) -> io::Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(rc))
    }
}
pub fn thread_affinity(tid: u32) -> io::Result<Affinity> {
    if tid != 0 && tid != gettid() {
        return Err(io::ErrorKind::Unsupported.into());
    }
    let mut a = Affinity::default();
    // SAFETY: live thread and writable outputs.
    result(unsafe {
        pthread_get_qos_class_np(libc::pthread_self(), &mut a.class, &mut a.priority)
    })?;
    Ok(a)
}
pub fn set_thread_affinity(tid: u32, a: &Affinity) -> io::Result<()> {
    if tid != 0 && tid != gettid() {
        return Err(io::ErrorKind::Unsupported.into());
    }
    // SAFETY: affects only this thread, with a saved or constant QoS.
    result(unsafe { pthread_set_qos_class_self_np(a.class, a.priority) })
}
pub fn pin_current_thread(cpu: usize) -> io::Result<()> {
    const USER_INTERACTIVE: u32 = 0x21;
    const USER_INITIATED: u32 = 0x19;
    set_thread_affinity(
        0,
        &Affinity {
            class: if cpu < topology().0 {
                USER_INTERACTIVE
            } else {
                USER_INITIATED
            },
            priority: 0,
        },
    )
}
// SAFETY: both calls use the same live, aligned, process-private epoch word.
pub(super) fn futex_wait(addr: &AtomicU32, expected: u32) {
    unsafe {
        libc::os_sync_wait_on_address(addr.as_ptr().cast(), expected.into(), 4, 0);
    }
}
pub(super) fn futex_wake_all(addr: &AtomicU32) {
    unsafe {
        libc::os_sync_wake_by_address_all(addr.as_ptr().cast(), 4, 0);
    }
}

/// Conservative estimate. Do not count compressed pages or swap as available.
#[allow(deprecated)] // libc still exposes both Mach port accessors.
pub fn available_memory() -> io::Result<u64> {
    // SAFETY: SDK-sized VM buffer and word count. Release the host send right
    // on every path, including sampling errors during repeated health polls.
    unsafe {
        let mut stats: libc::vm_statistics64 = std::mem::zeroed();
        let mut words = libc::HOST_VM_INFO64_COUNT;
        let host = libc::mach_host_self();
        let rc = libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&raw mut stats).cast(),
            &mut words,
        );
        mach_port_deallocate(libc::mach_task_self(), host);
        let page = libc::sysconf(libc::_SC_PAGESIZE);
        let min_words = ((std::mem::offset_of!(libc::vm_statistics64, inactive_count)
            + size_of::<u32>())
            / size_of::<libc::integer_t>()) as libc::mach_msg_type_number_t;
        if rc != 0 || page <= 0 || words < min_words {
            return Err(io::Error::other(format!(
                "VM statistics unavailable (rc={rc}, words={words}, page={page})"
            )));
        }
        Ok((u64::from(stats.free_count) + u64::from(stats.inactive_count)) * page as u64)
    }
}
pub fn process_rss_bytes(pid: u32) -> Option<u64> {
    // SAFETY: flavor and output structure match, no pointer escapes the call.
    unsafe {
        let mut usage: libc::rusage_info_v2 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(
            pid.try_into().ok()?,
            libc::RUSAGE_INFO_V2,
            (&raw mut usage).cast(),
        );
        (rc == 0).then_some(usage.ri_resident_size)
    }
}
pub fn peak_rss_bytes() -> Option<u64> {
    // SAFETY: writable rusage output. Darwin reports bytes.
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        (libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0).then_some(usage.ru_maxrss as u64)
    }
}

pub fn physical_memory() -> Option<u64> {
    let mut bytes = 0u64;
    let mut len = size_of::<u64>();
    // SAFETY: static terminated key, output size matches the VM counter.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len == size_of::<u64>()).then_some(bytes)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_topology_and_memory() {
        assert!(is_apple_silicon());
        let (p, e) = topology();
        assert!(p > 0);
        assert_eq!(p + e, online_allowed_cpus().len());
        let data = crate::placement::read_cpu_tree(std::path::Path::new("/sys/devices/system/cpu"))
            .unwrap();
        assert_eq!(data.iter().filter(|c| c.capacity == Some(2)).count(), p);
        assert!(available_memory().unwrap() <= physical_memory().unwrap());
        assert!(process_rss_bytes(std::process::id()).unwrap() > 0);
    }
}
