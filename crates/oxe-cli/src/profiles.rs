//! Resolve public routes and cold-launch identities once per catalogue generation.
use super::*;
use oxe_control::advertise::*;

#[derive(Clone)]
pub(crate) struct Route {
    pub alias: String,
    pub base: String,
    pub child: String,
    pub mode: &'static str,
    pub launch: LaunchProfile,
    pub bank_bytes: u64,
    pub vision: bool,
    pub fitq_weights: Option<u64>,
    pub fitq_format: Option<String>,
}

impl Route {
    pub(crate) fn reload_on_switch(&self) -> bool {
        self.child != self.base
    }
}

#[derive(Default)]
pub(super) struct Hardware {
    pub qwen4: bool,
    pub nemo: bool,
    pub fitq: Option<oxe_control::checkpoint::Checkpoint>,
    pub moe: bool,
    pub trained: u32,
    pub npu: bool,
    pub quant: bool,
    pub w4_bytes: usize,
    pub dense_bytes: usize,
    pub expert_bytes: u64,
}

// INFO is process-local. Probe once in an isolated process before a device
// launch, then reap it before preparing any children. Never hold a parent PD.
#[cfg(all(target_os = "linux", feature = "npu-device"))]
pub(super) fn probe_caps() -> ! {
    let caps = oxn::device::Device::open(1)
        .ok()
        .and_then(|_device| oxn::device::live_caps());
    println!("{}", caps.unwrap_or(0));
    std::process::exit(0)
}

#[cfg(all(target_os = "linux", feature = "npu-device"))]
fn device_caps(cfg: &Config) -> u32 {
    static CAPS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    if cfg!(test)
        || !cfg.models.values().any(|m| {
            let explicit_npu = m.arguments.windows(2).any(|a| {
                a[0] == "--oxe-npu-prefill"
                    && matches!(
                        a[1].as_str(),
                        "auto" | "device" | "device:w8" | "device:fp16"
                    )
            });
            let fitq_auto = m.arguments.windows(2).any(|a| a == ["--engine", "fitq2"])
                && !m
                    .arguments
                    .windows(2)
                    .any(|a| a == ["--oxe-npu-prefill", "off"]);
            (explicit_npu || fitq_auto)
                && !m.arguments.windows(2).any(|a| a == ["--engine", "stub"])
        })
    {
        return CAPS.get().copied().unwrap_or(0);
    }
    *CAPS.get_or_init(|| {
        let mut env = BTreeMap::new();
        for k in ["OXN_ATTENDED", "FASTRPC_LIB", "DSP_LIBRARY_PATH"] {
            if let Some(value) = cfg
                .environment
                .get(k)
                .cloned()
                .or_else(|| std::env::var(k).ok())
            {
                env.insert(OsString::from(k), OsString::from(value));
            }
        }
        inject_npu_env_if_needed(
            false,
            &["--oxe-npu-prefill".into(), "auto".into()],
            &mut env,
            model::dflash::probe_npu_device,
        );
        std::env::current_exe()
            .ok()
            .and_then(|exe| {
                std::process::Command::new(exe)
                    .args(["serve", "--probe-npu-caps"])
                    .env_clear()
                    .envs(env)
                    .output()
                    .ok()
            })
            .filter(|r| r.status.success())
            .and_then(|r| String::from_utf8(r.stdout).ok()?.trim().parse().ok())
            .unwrap_or(0)
    })
}

pub(super) fn adreno_vulkan() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        use ash::vk;
        static DEVICE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        // SAFETY: the loader outlives the instance. Only query devices enumerated
        // by this instance and destroy it before returning the owned name.
        DEVICE
            .get_or_init(|| unsafe {
                let entry = ash::Entry::load().ok()?;
                let instance = entry
                    .create_instance(&vk::InstanceCreateInfo::default(), None)
                    .ok()?;
                let name = instance
                    .enumerate_physical_devices()
                    .ok()
                    .and_then(|devices| {
                        devices.into_iter().find_map(|device| {
                            let props = instance.get_physical_device_properties(device);
                            if props.vendor_id != 0x5143
                                || !instance
                                    .get_physical_device_queue_family_properties(device)
                                    .iter()
                                    .any(|q| {
                                        q.queue_count > 0
                                            && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                                    })
                            {
                                return None;
                            }
                            Some(
                                props
                                    .device_name_as_c_str()
                                    .ok()?
                                    .to_string_lossy()
                                    .into_owned(),
                            )
                        })
                    });
                instance.destroy_instance(None);
                name
            })
            .clone()
    }
    #[cfg(not(target_os = "linux"))]
    None
}

pub(crate) fn capabilities(cfg: &Config) -> HostCapabilities {
    let npu = cfg!(all(target_os = "linux", feature = "npu-device"))
        && model::dflash::probe_npu_device().is_some();
    #[cfg(all(target_os = "linux", feature = "npu-device"))]
    let (w4, w8, fitq) = {
        let caps = if npu { device_caps(cfg) } else { 0 };
        let w4 = oxn::MOE_CAP_FFN | oxn::CAP_W4A8_MOE;
        (
            caps & w4 == w4,
            caps & oxn::CAP_GEMM_W8A8 != 0,
            caps & oxn::CAP_FITQ2_GEMM != 0,
        )
    };
    #[cfg(not(all(target_os = "linux", feature = "npu-device")))]
    let (w4, w8, fitq) = {
        let _ = cfg;
        (false, false, false)
    };
    HostCapabilities {
        npu_available: npu,
        npu_fitq_supported: fitq,
        w4a8_moe_supported: w4,
        w8a8_supported: w8,
        adreno_vulkan: adreno_vulkan(),
        kv_quant_supported: true,
        nvme_kv_supported: cfg!(target_os = "linux"),
    }
}

impl Hardware {
    pub fn inspect(m: &ModelConfig, caps: &HostCapabilities) -> Result<Self, String> {
        if !m.image()
            && m.audio_kind().is_none()
            && !m.arguments.windows(2).any(|a| a == ["--engine", "stub"])
        {
            if let Some(target) =
                crate::admission_cmd::inspect_fitq(&m.model).map_err(|e| format!("FITQ: {e}"))?
            {
                return Ok(Self {
                    qwen4: target.architecture.starts_with("qwen4"),
                    npu: caps.npu_available && caps.npu_fitq_supported && target.format == "fitq2",
                    moe: target.experts_bytes > 0 || target.architecture.contains("moe"),
                    trained: if target.native_family()
                        == Some(oxe_control::checkpoint::NativeFamily::Mini)
                    {
                        524288
                    } else {
                        1_048_576
                    },
                    // Each native graph fixes its KV layout.
                    quant: target.format != "fitq2" && target.ple_bytes == 0,
                    fitq: Some(target),
                    ..Default::default()
                });
            }
        }
        Ok(Self::legacy(m, caps))
    }
    fn legacy(m: &ModelConfig, caps: &HostCapabilities) -> Self {
        let engine = m
            .arguments
            .windows(2)
            .rfind(|a| a[0] == "--engine")
            .map_or("oxe", |a| a[1].as_str());
        if engine == "stub" {
            return Self {
                trained: 65536,
                ..Self::default()
            };
        }
        let nano = || Self {
            nemo: true,
            trained: 1_048_576,
            moe: true,
            npu: caps.npu_available,
            quant: true,
            ..Default::default()
        };
        if engine == "nemochonk" || nemoexp::is_directory(&m.model) {
            return nano();
        }
        if !matches!(engine, "oxe" | "qwen4") {
            return Self::default();
        }
        let Ok(g) = gguf::Gguf::open(&m.model) else {
            return Self::default();
        };
        if g.header.architecture() == Some("nemochonk") {
            return nano();
        }
        if gguf::qwen4::is_35b(&g.header) {
            return Self {
                qwen4: true,
                moe: true,
                trained: 1_048_576,
                npu: caps.npu_available,
                quant: true,
                ..Self::default()
            };
        }
        let Ok(d) = model::desc::ModelDesc::from_header(&g.header) else {
            return Self::default();
        };
        let mut hw = Self {
            trained: u32::try_from(d.n_ctx_train).unwrap_or(u32::MAX),
            moe: d.has_moe_ffn(),
            npu: caps.npu_available
                && !matches!(g.header.architecture(), Some("gemma2" | "gemma3")),
            quant: true,
            ..Self::default()
        };
        if hw.npu {
            hw.expert_bytes = g
                .header
                .tensors
                .iter()
                .filter(|t| t.name.contains("_exps."))
                .fold(0u64, |n, t| n.saturating_add(t.bytes()));
            #[cfg(feature = "npu-prefill")]
            if let Ok(plan) = model::plan::Plan::build(&g.header, &d, 1, 1) {
                hw.w4_bytes = model::npu_prefill::estimate_moe_w4a8_weight_bytes(&plan);
                hw.dense_bytes =
                    model::npu_prefill::estimate_dense_weight_bytes(&plan, &g, oxn::wfmt::WFmt::W8);
            }
        }
        hw
    }

    pub fn can_pack_w4a8(&self) -> bool {
        // Qwen4 uses its fixed 2048 x 512 expert layout and a bounded
        // on-demand arena instead of a whole-model prepacked bank.
        self.fitq.is_none() && (self.qwen4 || self.w4_bytes > 0)
    }

    pub fn automatic(&self, m: &ModelConfig, caps: &HostCapabilities) -> bool {
        self.npu
            && caps.w4a8_moe_supported
            && self.can_pack_w4a8()
            && m.arguments
                .windows(2)
                .rfind(|a| a[0] == "--oxe-npu-prefill")
                .is_some_and(|a| matches!(a[1].as_str(), "auto" | "device" | "device:w8"))
    }

    pub fn dma(&self, launch: LaunchProfile, m: &ModelConfig) -> Option<u64> {
        if self.dense_bytes == 0
            || launch.prefill == PrefillMode::CpuOnly
            || (launch.prefill == PrefillMode::Auto && !npu_active(&m.arguments))
        {
            return None;
        }
        (self.dense_bytes as u64).checked_add(if launch.prefill.w4a8() {
            self.w4_bytes as u64
        } else {
            self.expert_bytes
        })
    }

    fn bank_bytes(&self, launch: LaunchProfile) -> u64 {
        // Only device initialization can confirm 95% hot-slot coverage.
        // Even a multi-session plan can fall back and build the full bank.
        if launch.prefill.w4a8() {
            self.w4_bytes as u64
        } else {
            0
        }
    }
}

fn configure(m: &mut ModelConfig, launch: LaunchProfile, hw: &Hardware) -> Result<(), String> {
    let had_placement = m.arguments.iter().any(|a| a == "--oxe-placement");
    let hybrid =
        hw.fitq.is_some() && !matches!(launch.prefill, PrefillMode::Auto | PrefillMode::CpuOnly);
    let changed = hybrid
        || m.context_window != launch.context_window
        || matches!(launch.kv_mode, KvMode::Q4 | KvMode::Q8)
        || launch.placement != CpuPlacement::Auto
        || had_placement;
    let args = &mut m.arguments;
    remove_flags(args, &["--fast-alias", "--no-fast-alias", "--turbo-alias"]);
    launch.configure(args);
    if launch.prefill == PrefillMode::CpuOnly && (hw.nemo || hw.fitq.is_some()) {
        args.extend(["--oxe-npu-prefill".into(), "off".into()]);
    }

    if changed {
        remove_flags(args, &["-c", "--ctx-size"]);
        let ctx = launch.context_window;
        if launch.kv_mode == KvMode::NvmePaged && ctx == 1_048_576 {
            let extra = ctx.saturating_sub(m.context_window);
            m.allocation_budget.scratch_bytes = m
                .allocation_budget
                .scratch_bytes
                .checked_add(u64::from(extra) * 2048)
                .ok_or("1M workspace overflow")?;
        } else if !args.windows(2).any(|p| p == ["--engine", "stub"]) {
            // Use the same physical ceiling for all FITQ catalogue variants.
            // Only the supervisor knows how much an active child can release.
            let report = if let Some(target) = &hw.fitq {
                crate::admission_cmd::fitq_profile(&m.model, target, ctx, args)?
            } else {
                let mut opts = crate::admission_cmd::profile_args(args, hw.qwen4)?;
                opts.extend([
                    "--model".into(),
                    m.model.display().to_string(),
                    "--ctx".into(),
                    ctx.to_string(),
                ]);
                crate::admission_cmd::report_json(&opts)?
            };
            let mut budget = models_cmd::model_from_admission(&m.model, &report)?.allocation_budget;
            budget.margin_bytes = budget.margin_bytes.max(m.allocation_budget.margin_bytes);
            m.allocation_budget = budget;
        }
        m.context_window = ctx;
    }
    Ok(())
}

pub(crate) fn expand(cfg: &mut Config, caps: &HostCapabilities) -> Result<Vec<Route>, String> {
    let mut routes = Vec::new();
    let mut sisters = Vec::new();
    for (id, m) in &mut cfg.models {
        if !m.advertised {
            continue;
        }
        let hw = Hardware::inspect(m, caps)?;
        let fitq_weights = if let Some(target) = hw.fitq.as_ref() {
            if m.long_ctx_1m
                || [&m.strict_profile, &m.fast_profile, &m.turbo_profile]
                    .iter()
                    .any(|p| {
                        p.prefill.is_some_and(|v| {
                            matches!(v, PrefillMode::W4a8Hmx | PrefillMode::W4a8W8a8Hmx)
                                || (!matches!(v, PrefillMode::Auto | PrefillMode::CpuOnly)
                                    && !hw.npu)
                        }) || (target.format != "fitq2"
                            && p.placement.is_some_and(|v| v != CpuPlacement::Auto))
                            || p.kv_mode == Some(KvMode::NvmePaged)
                            || (target.format == "fitq2" && p.kv_mode == Some(KvMode::Q8))
                            || (!hw.quant && p.kv_mode == Some(KvMode::Q4))
                    })
            {
                return Err(
                    "This model or device cannot use the selected prompt or chat memory setting"
                        .into(),
                );
            }
            let report = crate::admission_cmd::fitq_profile(
                &m.model,
                target,
                m.context_window,
                &m.arguments,
            )?;
            let resolved = models_cmd::model_from_admission(&m.model, &report)?;
            if report["speculative"] == false {
                m.fast_profile.enabled = Some(false);
                m.turbo_profile.enabled = Some(false);
            }
            m.allocation_budget.margin_bytes = m
                .allocation_budget
                .margin_bytes
                .max(resolved.allocation_budget.margin_bytes);
            m.allocation_budget.kv_bytes_per_position =
                resolved.allocation_budget.kv_bytes_per_position;
            m.allocation_budget.scratch_bytes = m
                .allocation_budget
                .scratch_bytes
                .max(resolved.allocation_budget.scratch_bytes);
            // Freeze automatic pairing across all variants and child launches.
            for flag in [
                "--draft-model",
                "--spec-type",
                "--session-ram-bytes",
                "--oxe-kv-quant",
            ] {
                if let Some(pair) = resolved.arguments.windows(2).find(|w| w[0] == flag) {
                    remove_flags(&mut m.arguments, &[flag]);
                    if flag == "--draft-model" {
                        remove_flags(&mut m.arguments, &["-md"]);
                    }
                    m.arguments.extend_from_slice(pair);
                }
            }
            Some(
                report["model"]["resident_weight_bytes"]
                    .as_u64()
                    .ok_or("missing FITQ weights")?,
            )
        } else {
            None
        };
        let auto = hw.automatic(m, caps);
        let base = m.strict_profile.resolve(m.context_window, false);
        let chat = m.audio_kind().is_none() && !m.image();
        let mut variants = m.routes(id);
        if m.long_ctx_1m {
            variants.push((format!("{id}:1m"), "1m"));
        }
        for (alias, mode) in variants {
            let launch = match mode {
                "fast" => m.fast_profile.resolve(m.context_window, auto),
                "turbo" => m.turbo_profile.resolve_turbo(m.context_window, auto, caps),
                "1m" => LaunchProfile {
                    context_window: 1_048_576,
                    kv_mode: KvMode::NvmePaged,
                    ..base
                },
                _ => base,
            };
            let separate = chat && (mode == "1m" || launch != base);
            let child = if separate && alias == *id {
                format!("{id}:profile-{mode}")
            } else if separate {
                alias.clone()
            } else {
                id.clone()
            };
            if separate {
                let mut sister = m.clone();
                sister.long_ctx_1m = false;
                sister.strict_profile = Default::default();
                sister.fast_profile = Default::default();
                sister.turbo_profile = Default::default();
                sister.fast_alias = None;
                sister.turbo_alias = None;
                sister.fast_mode = false;
                sister.turbo_mode = false;
                configure(&mut sister, launch, &hw)?;
                if alias == *id {
                    sister.strict_profile.alias = Some(alias.clone());
                }
                sisters.push((child.clone(), sister));
                match mode {
                    "fast" => m.fast_profile.enabled = Some(false),
                    "turbo" => m.turbo_profile.enabled = Some(false),
                    _ => (),
                }
            }

            routes.push(Route {
                alias,
                base: id.clone(),
                child,
                mode,
                launch,
                bank_bytes: hw.bank_bytes(launch),
                vision: hw.fitq.as_ref().is_some_and(|c| c.vision_bytes > 0)
                    || m.arguments
                        .iter()
                        .any(|a| matches!(a.as_str(), "--mmproj" | "--multimodal")),
                fitq_weights,
                fitq_format: hw.fitq.as_ref().map(|c| c.format.clone()),
            });
        }
        if chat {
            configure(m, base, &hw)?;
        }
    }
    for (alias, sister) in sisters {
        if cfg.models.insert(alias.clone(), sister).is_some() {
            return Err(format!("duplicate model {alias}"));
        }
    }
    Ok(routes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_session_plan_still_reserves_the_w4a8_host_bank() {
        let hw = Hardware {
            dense_bytes: 480 << 20,
            w4_bytes: 27 * 161 * 1_597_440,
            ..Default::default()
        };
        #[cfg(feature = "npu-prefill")]
        for (available_gib, expected) in [(12, 3), (11, 2)] {
            let sessions = model::npu_prefill::initial_device_session_count_with_w4a8(
                true,
                hw.dense_bytes,
                hw.w4_bytes,
                oxn::wfmt::W4a8MoeMode::Auto,
                Some(available_gib << 30),
                3,
            );
            assert_eq!(sessions, expected);
        }
        let mut launch = VariantProfile::default().resolve(4096, false);
        assert_eq!(hw.bank_bytes(launch), 0);
        for mode in [PrefillMode::W4a8Hmx, PrefillMode::W4a8W8a8Hmx] {
            launch.prefill = mode;
            assert_eq!(hw.bank_bytes(launch), hw.w4_bytes as u64);
        }
    }

    #[test]
    fn placement_resolves_explicit_cpus_for_native_admission() {
        let all = sched::online_allowed_cpus();
        let expected_all = all
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let args: Vec<String> = [
            "--engine",
            "oxe",
            "--oxe-placement",
            "all",
            "--chat-template-kwargs",
            "{}",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let native = crate::admission_cmd::profile_args(&args, false).unwrap();
        assert!(native
            .windows(2)
            .any(|w| w == ["--oxe-cpus", &expected_all]));
        assert!(!native.iter().any(|a| a == "--oxe-placement"));

        let explicit_args: Vec<String> = [
            "--engine",
            "oxe",
            "--oxe-cpus",
            "1,2",
            "--oxe-placement",
            "all",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let explicit = crate::admission_cmd::profile_args(&explicit_args, false).unwrap();
        assert!(explicit.windows(2).any(|w| w == ["--oxe-cpus", "1,2"]));

        let qwen = crate::admission_cmd::profile_args(&args, true).unwrap();
        assert_eq!(qwen, native);
        assert_eq!(
            crate::admission_cmd::profile_args(&explicit_args, true).unwrap(),
            explicit
        );
        let auto = [
            "--engine".into(),
            "qwen4".into(),
            "--oxe-placement".into(),
            "auto".into(),
        ];
        assert_eq!(
            crate::admission_cmd::profile_args(&auto, true).unwrap(),
            &auto[..2]
        );
    }
}
