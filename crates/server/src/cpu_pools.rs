/// Only widen the homogeneous 12-core tier. Explicit pools bypass this policy.
pub fn batch_width(available: usize, default: usize) -> usize {
    elastic_width(
        available,
        default,
        cfg!(all(target_os = "linux", target_arch = "aarch64"))
            && std::env::var("OXE_ELASTIC_TEAM").as_deref() == Ok("1"),
    )
}

fn elastic_width(available: usize, default: usize, enabled: bool) -> usize {
    if enabled && available == 12 {
        12
    } else {
        default
    }
}

#[test]
fn wide_batch_is_opt_in_and_respects_smaller_quotas() {
    for default in [8, 10] {
        assert_eq!(elastic_width(12, default, false), default);
        assert_eq!(elastic_width(12, default, true), 12);
        assert_eq!(elastic_width(11, default, true), default);
    }
}

/// Default CPU pools for `--engine oxe` when `--oxe-cpus` is not explicitly set:
/// - Queries `sched::placement::select_with_stride` over `sysfs_cpu_root` so heterogeneous hosts
///   (e.g. Snapdragon X2 Elite with Prime + Performance cores) filter automatically to the highest
///   `cpu_capacity` Prime class (exact no-op on homogeneous X1 Elite / X Plus).
/// - On `> 8`-core homogeneous hosts (e.g. 12-core X Elite): decode defaults to 8
///   L2-cluster-strided cores (`[0, 4, 8, 1, 5, 9, 2, 6]` on 3x4 Oryon clusters) and prefill
///   leaves room for desktop and FastRPC work.
/// - On `<= 8`-core homogeneous hosts (e.g. 8-core IdeaCentre Mini): decode uses `0..n` (`0-7`)
///   and prefill shares the decode pool.
pub fn default_oxe_cpu_pools_from(
    all_cpus: &[usize],
    sysfs_cpu_root: &std::path::Path,
    cluster_stride: bool,
    apple: bool,
) -> (Vec<usize>, Option<Vec<usize>>) {
    const DEFAULT_DECODE_MAX: usize = 8;
    const DEFAULT_PREFILL_MAX: usize = 12;
    let desktop_prefill = batch_width(
        all_cpus.len(),
        all_cpus
            .len()
            .saturating_sub(2)
            .clamp(DEFAULT_DECODE_MAX, 10),
    );
    if let Ok(data) = sched::placement::read_cpu_tree(sysfs_cpu_root) {
        if !data.is_empty() {
            if let Ok(placed) = sched::placement::select_with_stride(
                &data,
                None,
                Some(all_cpus),
                all_cpus.len(),
                cluster_stride,
            ) {
                let heterogeneous = placed.cpus.len() < all_cpus.len();
                if apple {
                    return (placed.cpus, heterogeneous.then(|| all_cpus.to_vec()));
                }
                if heterogeneous {
                    // Heterogeneous host (e.g. X2 Elite): keep decode & prefill on Prime cores.
                    let prime = placed.cpus;
                    if prime.len() > DEFAULT_DECODE_MAX {
                        let decode = prime[..DEFAULT_DECODE_MAX].to_vec();
                        let prefill = prime[..prime.len().min(DEFAULT_PREFILL_MAX)].to_vec();
                        return (decode, Some(prefill));
                    } else {
                        return (prime, None);
                    }
                }
                // Leave headroom for desktop tasks during spin barriers.
                if all_cpus.len() > DEFAULT_DECODE_MAX {
                    let decode = placed.cpus[..DEFAULT_DECODE_MAX].to_vec();
                    let prefill = all_cpus[..desktop_prefill].to_vec();
                    return (decode, Some(prefill));
                } else {
                    return (all_cpus.to_vec(), None);
                }
            }
        }
    }
    if all_cpus.len() > DEFAULT_DECODE_MAX {
        let mut decode =
            sched::placement::cluster_strided_cpus_from(sysfs_cpu_root, all_cpus, cluster_stride);
        decode.truncate(DEFAULT_DECODE_MAX);
        let prefill = all_cpus[..desktop_prefill].to_vec();
        (decode, Some(prefill))
    } else {
        (all_cpus.to_vec(), None)
    }
}

/// Resolve the same default pools for server launch and CLI memory planning.
pub fn default_oxe_cpu_pools() -> (Vec<usize>, Option<Vec<usize>>) {
    let mut all = sched::online_allowed_cpus();
    if !sched::is_apple_silicon() {
        // Respect CPU quotas without assuming that allowed IDs start at zero.
        let n = std::thread::available_parallelism()
            .map_or(8, usize::from)
            .min(32);
        all.truncate(n);
    }
    default_oxe_cpu_pools_from(
        &all,
        std::path::Path::new("/sys/devices/system/cpu"),
        sched::placement::cluster_stride_enabled(),
        sched::is_apple_silicon(),
    )
}
