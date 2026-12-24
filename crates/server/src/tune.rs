// SPDX-License-Identifier: MIT
use crate::cpu_pools::default_oxe_cpu_pools;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
static WIDTH: AtomicUsize = AtomicUsize::new(0);
pub(crate) fn installed_width() -> Option<usize> {
    let n = WIDTH.load(Ordering::Relaxed);
    (n > 0).then_some(n)
}
pub type Pools = (Vec<usize>, Option<Vec<usize>>);
pub fn tune(path: &Path) -> Result<(Pools, usize, bool), Box<dyn std::error::Error>> {
    let (mut decode, pre) = default_oxe_cpu_pools();
    let mut pre = pre.unwrap_or_else(|| decode.clone());
    let [a, b, cap, forge] = model::tune::pools(path, &decode, &pre)?;
    decode.truncate(a);
    pre.truncate(b);
    let distinct = decode != pre;
    Ok(((decode, distinct.then_some(pre)), cap, forge == 1))
}
pub fn automatic(path: &Path, cap: &mut Option<usize>) -> Pools {
    automatic_for(path, cap, None)
}

pub fn automatic_for(
    path: &Path,
    cap: &mut Option<usize>,
    arch: Option<model::desc::Arch>,
) -> Pools {
    WIDTH.store(0, Ordering::Relaxed);
    if std::env::var("OXE_AUTO_TUNE").as_deref() == Ok("auto") {
        match tune(path) {
            Ok((p, width, forge)) => {
                *cap = Some(width);
                model::tune::install_forge(forge);
                WIDTH.store(width, Ordering::Relaxed);
                return p;
            }
            Err(e) => eprintln!("CPU tuning unavailable ({e})"),
        }
    }
    crate::cpu_pools::default_oxe_cpu_pools_for(arch)
}
