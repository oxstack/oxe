//! Launch defaults shared by direct server startup and the CLI.
use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
};

/// Cap the team at eight for Qwen4 + DFlash2 on M4 Pro. Leave LLVM's wait policy alone.
pub fn darwin_omp_threads(env: &BTreeMap<OsString, OsString>, p_cores: usize) -> Option<OsString> {
    (!env.contains_key(OsStr::new("OMP_NUM_THREADS")))
        .then(|| p_cores.clamp(1, 8).to_string().into())
}

pub fn default_qwen4_ubatch(npu_active: bool, is_macos_arm64: bool) -> usize {
    if npu_active || is_macos_arm64 {
        2048
    } else {
        256
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openmp_caps_only_the_default_team() {
        let mut env = BTreeMap::new();
        for (cores, threads) in [(0, "1"), (4, "4"), (8, "8"), (10, "8")] {
            assert_eq!(
                darwin_omp_threads(&env, cores).as_deref(),
                Some(OsStr::new(threads))
            );
        }
        env.insert("OMP_NUM_THREADS".into(), "12".into());
        assert_eq!(darwin_omp_threads(&env, 10), None);
    }

    #[test]
    fn qwen4_batch_depends_on_platform_and_npu() {
        assert_eq!(default_qwen4_ubatch(false, false), 256);
        assert_eq!(default_qwen4_ubatch(true, false), 2048);
        assert_eq!(default_qwen4_ubatch(false, true), 2048);
        assert_eq!(default_qwen4_ubatch(true, true), 2048);
    }
}
