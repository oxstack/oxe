//! One synchronous CPU task between submission and wait on the encoding thread.
//! No Metal completion handler, worker thread or GPU-visible pointer is involved.
use std::cell::Cell;

type Job = (*mut (), unsafe fn(*mut ()));
thread_local! {
    static JOB: Cell<Option<Job>> = const { Cell::new(None) };
}

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        JOB.set(None);
    }
}

/// Run at most once. CPU fallback and early errors can skip the task entirely.
pub fn during_verify<F: FnOnce(), R>(task: F, verify: impl FnOnce() -> R) -> R {
    unsafe fn invoke<F: FnOnce()>(ptr: *mut ()) {
        // SAFETY: JOB is accessible only on this thread, removed before invocation
        // and cleared by Reset before the stack slot dies, including on unwind.
        let task = unsafe { &mut *ptr.cast::<Option<F>>() };
        if let Some(f) = task.take() {
            f();
        }
    }
    let mut slot = Some(task);
    let _reset = Reset;
    JOB.set(Some((std::ptr::from_mut(&mut slot).cast(), invoke::<F>)));
    verify()
}

#[no_mangle]
extern "C" fn oxe_qwen4_after_commit() {
    if let Some((ptr, invoke)) = JOB.take() {
        // SAFETY: only during_verify installs paired slots and monomorphized functions.
        // Never unwind into Objective-C or skip the command buffer wait.
        let _ = std::panic::catch_unwind(|| unsafe { invoke(ptr) });
    }
}

#[test]
fn once_and_cancel() {
    let mut count = 0;
    during_verify(
        || count += 1,
        || {
            std::thread::spawn(|| {
                oxe_qwen4_after_commit();
            })
            .join()
            .unwrap();
            oxe_qwen4_after_commit();
            oxe_qwen4_after_commit();
        },
    );
    assert_eq!(count, 1);
    during_verify(|| count += 1, || ());
    oxe_qwen4_after_commit();
    assert_eq!(count, 1);
}
