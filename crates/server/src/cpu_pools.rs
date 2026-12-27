/// Base policy for Apple Silicon, heterogeneous hosts and machines with
/// IRQ avoidance disabled. The runtime wrapper also handles explicit lists.
pub fn default_oxe_cpu_pools_from(
    all_cpus: &[usize],
    sysfs_cpu_root: &std::path::Path,
    cluster_stride: bool,
    apple: bool,
) -> (Vec<usize>, Option<Vec<usize>>) {
    select_pools(all_cpus, sysfs_cpu_root, cluster_stride, apple, None)
}

fn homogeneous_three_clusters(data: &[sched::placement::CpuData], allowed: &[usize]) -> bool {
    if allowed.len() != 12 {
        return false;
    }
    let mut capacity = None;
    let mut clusters = std::collections::BTreeMap::new();
    for id in allowed {
        let Some(cpu) = data.iter().find(|cpu| cpu.online && cpu.id == *id) else {
            return false;
        };
        let (Some(cap), Some(l2)) = (cpu.capacity, cpu.l2_cluster) else {
            return false;
        };
        if cap == 0 || *capacity.get_or_insert(cap) != cap {
            return false;
        }
        *clusters.entry(l2).or_insert(0) += 1;
    }
    clusters.len() == 3 && clusters.values().all(|&size| size == 4)
}

fn select_pools(
    all_cpus: &[usize],
    sysfs_cpu_root: &std::path::Path,
    cluster_stride: bool,
    apple: bool,
    interrupts: Option<&str>,
) -> (Vec<usize>, Option<Vec<usize>>) {
    const DEFAULT_DECODE_MAX: usize = 8;
    const DEFAULT_PREFILL_MAX: usize = 12;
    let desktop_prefill = all_cpus
        .len()
        .saturating_sub(2)
        .clamp(DEFAULT_DECODE_MAX, 10);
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
                if let Some(irq) = interrupts.filter(|_| cluster_stride) {
                    if let Some(mut quiet) =
                        sched::placement::quiet_decode_pool(&data, all_cpus, irq)
                    {
                        let decode = if all_cpus.len() == 8 {
                            6
                        } else {
                            DEFAULT_DECODE_MAX
                        };
                        let prefill = (quiet.len() > decode)
                            .then(|| quiet[..quiet.len().min(DEFAULT_PREFILL_MAX)].to_vec());
                        quiet.truncate(decode);
                        return (quiet, prefill);
                    }
                }
                // Leave headroom for desktop tasks during spin barriers.
                if all_cpus.len() > DEFAULT_DECODE_MAX {
                    let decode = placed.cpus[..DEFAULT_DECODE_MAX].to_vec();
                    // On a confirmed homogeneous 3 x 4 host keep the same
                    // L2 rotation for both teams even when CPU 0 is allowed.
                    // Keep the generic desktop policy for incomplete topology.
                    let prefill_order =
                        if cluster_stride && homogeneous_three_clusters(&data, all_cpus) {
                            &placed.cpus[..]
                        } else {
                            all_cpus
                        };
                    let prefill = prefill_order[..desktop_prefill].to_vec();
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

/// On the quiet eight-core profile MiniCPM5 and Nanbeige decode benefit from
/// keeping the seventh quiet prefill worker (avoiding CPU 0 IRQ contention).
/// This does not apply to explicit or tuned teams.
fn model_pools(
    arch: Option<model::desc::Arch>,
    pools: (Vec<usize>, Option<Vec<usize>>),
) -> (Vec<usize>, Option<Vec<usize>>) {
    match pools {
        (decode, Some(wide))
            if matches!(
                arch,
                Some(model::desc::Arch::MiniCpm5Moe | model::desc::Arch::Nanbeige)
            ) && decode.len() == 6
                && wide.len() == 7
                && wide.starts_with(&decode)
                && !wide.contains(&0) =>
        {
            (wide, None)
        }
        other => other,
    }
}

/// The NPU uses the spare core for RPC during prefill. During CPU decode
/// and verification that core can instead work on the target. Keep the
/// same leader and order in both pools, and never widen a restricted team.
#[cfg(any(feature = "npu-device", test))]
pub fn mini_device_pools(
    pools: crate::tune::Pools,
    allowed: &[usize],
    parallelism: usize,
) -> crate::tune::Pools {
    let (mut decode, prefill) = pools;
    if prefill.is_none()
        && parallelism >= 8
        && allowed.len() == 8
        && allowed.contains(&0)
        && decode.len() == 7
        && !decode.contains(&0)
        && decode.iter().all(|id| allowed.contains(id))
    {
        let quiet = decode.clone();
        decode.push(0);
        (decode, Some(quiet))
    } else {
        (decode, prefill)
    }
}

#[test]
fn mini_device_preserves_the_rpc_core_during_prefill() {
    let all: Vec<_> = (0..8).collect();
    let quiet = vec![7, 1, 5, 2, 6, 3, 4];
    let pools = (quiet.clone(), None);
    let (decode, prefill) = mini_device_pools(pools.clone(), &all, 8);
    assert_eq!(decode, [7, 1, 5, 2, 6, 3, 4, 0]);
    assert_eq!(prefill, Some(quiet.clone()));
    assert_eq!(mini_device_pools(pools.clone(), &all, 7), pools);
    assert_eq!(mini_device_pools(pools.clone(), &all[1..], 8), pools);
    assert_eq!(
        mini_device_pools(pools.clone(), &(0..12).collect::<Vec<_>>(), 12),
        pools
    );
    let separate = (quiet, Some(all.clone()));
    assert_eq!(mini_device_pools(separate.clone(), &all, 8), separate);
}

#[test]
fn mini_uses_all_quiet_cores_only_on_the_split_profile() {
    use model::desc::Arch;
    let wide = vec![4, 1, 5, 2, 6, 3, 7];
    let split = (wide[..6].to_vec(), Some(wide.clone()));
    assert_eq!(model_pools(None, split.clone()), split);
    assert_eq!(model_pools(Some(Arch::Qwen3), split.clone()), split);
    assert_eq!(
        model_pools(Some(Arch::Nanbeige), split.clone()),
        (wide.clone(), None)
    );
    assert_eq!(
        model_pools(Some(Arch::MiniCpm5Moe), split),
        (wide.clone(), None)
    );
    let narrow = (wide[..6].to_vec(), None);
    assert_eq!(model_pools(Some(Arch::MiniCpm5Moe), narrow.clone()), narrow);
    assert_eq!(model_pools(Some(Arch::Nanbeige), narrow.clone()), narrow);
}

// Keep the performance team as a prefix so the PI controller can park
// efficiency cores in pairs. Never add a CPU outside the allowed set.
fn order_m2_prefill(decode: &[usize], prefill: &mut [usize]) {
    if decode == [4, 5, 6, 7] && prefill == [0, 1, 2, 3, 4, 5, 6, 7] {
        prefill.rotate_left(4);
    }
}

#[test]
fn m2_order_requires_full_allowed_teams() {
    let mut team = [0, 1, 2, 3, 4, 5, 6, 7];
    order_m2_prefill(&[4, 5, 6], &mut team);
    order_m2_prefill(&[4, 5, 6, 7], &mut team[1..]);
    assert_eq!(team, [0, 1, 2, 3, 4, 5, 6, 7]);
    order_m2_prefill(&[4, 5, 6, 7], &mut team);
    assert_eq!(team, [4, 5, 6, 7, 0, 1, 2, 3]);
}

fn elite_compatible(dt: &[u8]) -> bool {
    dt.split(|&b| b == 0).any(|id| id == b"qcom,x1e80100")
}

pub fn x1_elite() -> bool {
    static ELITE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ELITE.get_or_init(|| {
        std::fs::read("/proc/device-tree/compatible")
            .or_else(|_| std::fs::read("/sys/firmware/devicetree/base/compatible"))
            .is_ok_and(|dt| elite_compatible(&dt))
    })
}

#[test]
fn elite_requires_exact_device_id() {
    assert!(elite_compatible(b"board\0qcom,x1e80100\0"));
    assert!(!elite_compatible(b"qcom,x1p42100\0qcom,x1e801001"));
}

fn collapse_x1_elite_prefill(
    all_len: usize,
    decode_len: usize,
    avoid_irq0: bool,
    elite: bool,
) -> bool {
    all_len == 12 && decode_len == 8 && avoid_irq0 && elite
}

fn elite_x1_pools(
    arch: Option<model::desc::Arch>,
    decode: Vec<usize>,
    prefill: Option<Vec<usize>>,
) -> (Vec<usize>, Option<Vec<usize>>) {
    if matches!(arch, Some(model::desc::Arch::MiniCpm5Moe)) {
        if let Some(wide) = prefill {
            if wide.len() == 11 && wide.starts_with(&decode) && !wide.contains(&0) {
                // Use 10 quiet cores for decode/verify so BOTH CPU 0 (IRQs/OS) and
                // the remaining spare core (dedicated `oxe-npu-rpc` service thread)
                // stay completely free of spin-barrier contention.
                return (wide[..10].to_vec(), Some(decode));
            }
        }
    }
    (decode, None)
}

#[test]
fn elite_x1_mini_uses_10_decode_and_8_prefill() {
    use model::desc::Arch;
    let dec8 = vec![11, 1, 5, 9, 2, 6, 10, 3];
    let wide11 = vec![11, 1, 5, 9, 2, 6, 10, 3, 7, 8, 4];
    let dec10 = vec![11, 1, 5, 9, 2, 6, 10, 3, 7, 8];
    assert_eq!(
        elite_x1_pools(Some(Arch::MiniCpm5Moe), dec8.clone(), Some(wide11.clone())),
        (dec10, Some(dec8.clone()))
    );
    assert_eq!(
        elite_x1_pools(None, dec8.clone(), Some(wide11.clone())),
        (dec8.clone(), None)
    );
    assert_eq!(
        elite_x1_pools(Some(Arch::Nanbeige), dec8.clone(), Some(wide11)),
        (dec8, None)
    );
}

/// Resolve the same default pools for server launch and CLI memory planning.
pub fn default_oxe_cpu_pools() -> (Vec<usize>, Option<Vec<usize>>) {
    default_oxe_cpu_pools_for(None)
}

/// Resolve the same default pools for server launch and CLI memory planning.
pub fn default_oxe_cpu_pools_for(
    arch: Option<model::desc::Arch>,
) -> (Vec<usize>, Option<Vec<usize>>) {
    if let Ok(spec) = std::env::var("OXE_DECODE_CPUS") {
        if let Ok(ids) = sched::parse_cpu_list(&spec) {
            let (allowed, _) = sched::clamp_to_allowed(&ids);
            if !allowed.is_empty() {
                return (allowed, None);
            }
        }
    }
    let mut all = sched::online_allowed_cpus();
    if !sched::is_apple_silicon() {
        // Respect CPU quotas without assuming that allowed IDs start at zero.
        let n = std::thread::available_parallelism()
            .map_or(8, usize::from)
            .min(32);
        all.truncate(n);
    }
    let root = std::path::Path::new("/sys/devices/system/cpu");
    let stride = sched::placement::cluster_stride_enabled();
    let apple = sched::is_apple_silicon();
    let interrupts = if cfg!(all(target_os = "linux", target_arch = "aarch64"))
        && !apple
        && stride
        && all.len() >= 8
        && !matches!(
            std::env::var("OXE_CPU_AVOID_IRQ0").as_deref(),
            Ok("off" | "0")
        )
        && std::env::var("OXE_ALLOW_CPU0").as_deref() != Ok("1")
        && std::fs::read_to_string("/proc/cpuinfo").is_ok_and(|s| {
            s.lines().any(|line| {
                line.split_once(':')
                    .is_some_and(|(k, v)| k.trim() == "CPU implementer" && v.trim() == "0x51")
            })
        }) {
        Some(std::fs::read_to_string("/proc/interrupts").unwrap_or_default())
    } else {
        None
    };
    let (decode, prefill) = select_pools(&all, root, stride, apple, interrupts.as_deref());
    // On 12-core X Elite:
    // - MiniCPM5 decode & verify scale +15%..+29% across all 10 quiet cores while
    //   Hexagon NPU prefill runs fastest on the 8-core quiet team (avoiding cross-cluster
    //   contention with the DMA pack/RPC cores).
    // - Other models sustain higher device prefill on the shared 8-core team unless
    //   the caller opted out of CPU 0 avoidance / automatic quiet placement.
    if collapse_x1_elite_prefill(all.len(), decode.len(), interrupts.is_some(), x1_elite()) {
        return elite_x1_pools(arch, decode, prefill);
    }
    // Keep the wider team for dynamic prefill only. An explicit static
    // kernel mask reuses the high-capacity decode team.
    #[cfg(target_os = "linux")]
    if apple && model::engine::pf_tiles() & model::engine::PF_DYN_SPLIT == 0 {
        return (decode, None);
    }
    if apple && sched::is_linux_m2() {
        let mut prefill = prefill;
        if let Some(wide) = &mut prefill {
            order_m2_prefill(&decode, wide);
        }
        return (decode, prefill);
    }
    if all.len() == 8 && interrupts.is_some() {
        return model_pools(arch, (decode, prefill));
    }
    (decode, prefill)
}

#[test]
fn quiet_pools_keep_wider_verification_on_two_and_three_clusters() {
    let dir = tempfile::tempdir().unwrap();
    let all: Vec<_> = (0..12).collect();
    for cpu in &all {
        let p = dir.path().join(format!("cpu{cpu}/cache/index2"));
        std::fs::create_dir_all(&p).unwrap();
        let start = cpu / 4 * 4;
        std::fs::write(p.join("shared_cpu_list"), format!("{start}-{}", start + 3)).unwrap();
    }
    for cpu in &all {
        std::fs::write(dir.path().join(format!("cpu{cpu}/cpu_capacity")), "1024").unwrap();
    }
    let (decode, prefill) = select_pools(&all, dir.path(), true, false, None);
    assert_eq!(decode, [0, 4, 8, 1, 5, 9, 2, 6]);
    assert_eq!(prefill.unwrap(), [0, 4, 8, 1, 5, 9, 2, 6, 10, 3]);
    let (_, prefill) = select_pools(&all, dir.path(), false, false, None);
    assert_eq!(prefill.unwrap(), all[..10]);
    let irq =
        "CPU0 CPU1 CPU2 CPU3 CPU4 CPU5 CPU6 CPU7 CPU8 CPU9 CPU10 CPU11\n1: 9 7 6 8 9 8 9 7 8 9 1 7";
    for counters in ["", irq] {
        let (decode, prefill) = select_pools(&all, dir.path(), true, false, Some(counters));
        let prefill = prefill.unwrap();
        assert_eq!((decode.len(), prefill.len()), (8, 11));
        assert!(prefill.starts_with(&decode));
        assert!(!prefill.contains(&0));
        assert!(prefill.len() > decode.len());
        assert_eq!(16 % decode.len(), 0);
        assert_eq!(decode[0], if counters.is_empty() { 4 } else { 10 });
        for cluster in 0..3 {
            assert!((2..=3).contains(&decode.iter().filter(|&&id| id / 4 == cluster).count()));
        }
    }
    let (decode, prefill) = select_pools(&all[..8], dir.path(), true, false, Some(""));
    assert_eq!(decode, [4, 1, 5, 2, 6, 3]);
    assert_eq!(prefill.unwrap(), [4, 1, 5, 2, 6, 3, 7]);
    // Opting out via OXE_ALLOW_CPU0=1 / OXE_CPU_AVOID_IRQ0=0 sets interrupts = None,
    // which must not collapse the 12-core X Elite prefill pool to 8/8.
    assert!(collapse_x1_elite_prefill(12, 8, true, true));
    assert!(!collapse_x1_elite_prefill(12, 8, false, true));
    assert!(!collapse_x1_elite_prefill(12, 8, true, false));
}
