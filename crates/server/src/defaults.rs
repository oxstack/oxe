//! Launch defaults shared by direct server startup and the CLI.
use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
};

/// Limit team size and avoid spinning between parallel regions on busy Macs.
pub fn darwin_omp_defaults(
    env: &BTreeMap<OsString, OsString>,
    p_cores: usize,
) -> BTreeMap<OsString, OsString> {
    let mut defaults = BTreeMap::new();
    if !env.contains_key(OsStr::new("OMP_NUM_THREADS")) {
        defaults.insert(
            "OMP_NUM_THREADS".into(),
            p_cores.clamp(1, 8).to_string().into(),
        );
    }
    if !env.contains_key(OsStr::new("KMP_BLOCKTIME"))
        && !env.contains_key(OsStr::new("OMP_WAIT_POLICY"))
    {
        defaults.insert("KMP_BLOCKTIME".into(), "0".into());
    }
    defaults
}

/// Larger CPU submissions on the qualified mixed M2 team. Keep explicit
/// batch sizes, smaller CPU sets and unmeasured contexts on their own policy.
pub fn oxe_cpu_ubatch(
    arch: Option<model::desc::Arch>,
    decode: &[usize],
    prefill: Option<&[usize]>,
    context: usize,
) -> usize {
    if sched::is_linux_m2()
        && m2_wide_prompt(arch, decode, prefill, context)
        && crate::cow_pool::headroom().is_some_and(|bytes| bytes >> 30 >= 8)
    {
        1024
    } else {
        model::engine::UBATCH
    }
}

fn m2_wide_prompt(
    arch: Option<model::desc::Arch>,
    decode: &[usize],
    prefill: Option<&[usize]>,
    context: usize,
) -> bool {
    use model::desc::Arch;
    matches!(arch, Some(Arch::Nanbeige | Arch::MiniCpm5Moe))
        && context <= 16_384
        && decode == [4, 5, 6, 7]
        && prefill == Some(&[4, 5, 6, 7, 0, 1, 2, 3][..])
}

/// DualPipe prompt batch for the oxe engine after successful offload setup.
pub const OXE_NPU_UBATCH: usize = 1024;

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
    fn m2_wide_prompt_requires_the_qualified_team_and_context() {
        use model::desc::Arch;
        let dec = &[4, 5, 6, 7];
        let all = &[4, 5, 6, 7, 0, 1, 2, 3][..];
        for arch in [Some(Arch::Nanbeige), Some(Arch::MiniCpm5Moe)] {
            assert!(m2_wide_prompt(arch, dec, Some(all), 4352));
            assert!(!m2_wide_prompt(arch, dec, Some(all), 32_768));
            assert!(!m2_wide_prompt(arch, dec, None, 4352));
            assert!(!m2_wide_prompt(arch, dec, Some(&all[..6]), 4352));
            assert!(!m2_wide_prompt(arch, &dec[..3], Some(all), 4352));
        }
        assert!(!m2_wide_prompt(None, dec, Some(all), 4352));
    }

    #[test]
    fn openmp_defaults_cap_threads_and_disable_spinning() {
        for (cores, threads) in [(0, "1"), (4, "4"), (8, "8"), (10, "8")] {
            let defaults = darwin_omp_defaults(&BTreeMap::new(), cores);
            assert_eq!(defaults[OsStr::new("OMP_NUM_THREADS")], threads);
            assert_eq!(defaults[OsStr::new("KMP_BLOCKTIME")], "0");
        }
    }

    #[test]
    fn openmp_respects_explicit_threads_independently() {
        let env = BTreeMap::from([("OMP_NUM_THREADS".into(), "12".into())]);
        let defaults = darwin_omp_defaults(&env, 10);
        assert!(!defaults.contains_key(OsStr::new("OMP_NUM_THREADS")));
        assert_eq!(defaults[OsStr::new("KMP_BLOCKTIME")], "0");
    }

    #[test]
    fn openmp_preserves_explicit_blocktime_or_wait_policy() {
        for (key, value) in [
            ("KMP_BLOCKTIME", "50"),
            ("OMP_WAIT_POLICY", "ACTIVE"),
            ("OMP_WAIT_POLICY", ""),
            ("KMP_BLOCKTIME", ""),
        ] {
            let env = BTreeMap::from([(key.into(), value.into())]);
            let defaults = darwin_omp_defaults(&env, 10);
            assert!(!defaults.contains_key(OsStr::new("KMP_BLOCKTIME")));
            assert_eq!(defaults[OsStr::new("OMP_NUM_THREADS")], "8");
        }
    }

    #[test]
    fn qwen4_batch_depends_on_platform_and_npu() {
        assert_eq!(default_qwen4_ubatch(false, false), 256);
        assert_eq!(default_qwen4_ubatch(true, false), 2048);
        assert_eq!(default_qwen4_ubatch(false, true), 2048);
        assert_eq!(default_qwen4_ubatch(true, true), 2048);
    }
}
