//! Resolve public routes and cold-launch identities once per catalogue generation.
use super::*;
use oxe_control::advertise::*;

#[derive(Clone)]
pub(super) struct Route {
    pub alias: String,
    pub base: String,
    pub child: String,
    pub mode: &'static str,
    pub launch: LaunchProfile,
    pub bank_bytes: u64,
}

#[derive(Default)]
pub(super) struct Hardware {
    pub qwen4: bool,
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
            m.arguments.windows(2).any(|a| {
                a[0] == "--oxe-npu-prefill"
                    && matches!(a[1].as_str(), "auto" | "device" | "device:w8")
            }) && !m.arguments.windows(2).any(|a| a == ["--engine", "stub"])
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

pub(super) fn capabilities(cfg: &Config) -> HostCapabilities {
    let npu = cfg!(all(target_os = "linux", feature = "npu-device"))
        && model::dflash::probe_npu_device().is_some();
    #[cfg(all(target_os = "linux", feature = "npu-device"))]
    let (w4, w8) = {
        let caps = if npu { device_caps(cfg) } else { 0 };
        let w4 = oxn::MOE_CAP_FFN | oxn::CAP_W4A8_MOE;
        (caps & w4 == w4, caps & oxn::CAP_GEMM_W8A8 != 0)
    };
    #[cfg(not(all(target_os = "linux", feature = "npu-device")))]
    let (w4, w8) = {
        let _ = cfg;
        (false, false)
    };
    HostCapabilities {
        npu_available: npu,
        w4a8_moe_supported: w4,
        w8a8_supported: w8,
        kv_quant_supported: true,
        nvme_kv_supported: cfg!(target_os = "linux"),
    }
}

impl Hardware {
    pub fn inspect(m: &ModelConfig, caps: &HostCapabilities) -> Self {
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
        if !matches!(engine, "oxe" | "qwen4") {
            return Self::default();
        }
        let Ok(g) = gguf::Gguf::open(&m.model) else {
            return Self::default();
        };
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
        self.qwen4 || self.w4_bytes > 0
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
        if !launch.prefill.w4a8() {
            return 0;
        }
        #[cfg(feature = "npu-prefill")]
        if model::npu_prefill::initial_device_session_count_with_w4a8(
            true,
            self.dense_bytes,
            self.w4_bytes,
            oxn::wfmt::W4a8MoeMode::Auto,
            server::cache::meminfo()
                .1
                .and_then(|n| usize::try_from(n).ok()),
            3,
        ) > 1
        {
            return 0;
        }
        self.w4_bytes as u64
    }
}

pub(super) fn configure(m: &mut ModelConfig, launch: LaunchProfile) -> Result<(), String> {
    let changed = m.context_window != launch.context_window
        || matches!(launch.kv_mode, KvMode::Q4 | KvMode::Q8);
    let args = &mut m.arguments;
    remove_flags(args, &["--fast-alias", "--no-fast-alias", "--turbo-alias"]);
    launch.configure(args);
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
            // Preserve explicit reserves. Recompute geometry and workspace from
            // the same header-only admission path used for registration.
            let mut opts = args.clone();
            remove_flags(
                &mut opts,
                &[
                    "--oxe-w4a8-moe",
                    "--oxe-w8a8",
                    "--oxe-npu-attn",
                    "--oxe-placement",
                    "--fair-quantum-ms",
                    "--oxe-idle-release-secs",
                    "--prefix-cache-max-bytes",
                    "--prefix-cache-min-tokens",
                    "--prefix-cache-ttl-h",
                    "--prefix-cache-save-floor-mib",
                ],
            );
            if opts.windows(2).any(|p| p == ["--engine", "qwen4"]) {
                remove_flags(&mut opts, &["--prefix-cache", "--state-cache"]);
            }
            opts.extend([
                "--model".into(),
                m.model.display().to_string(),
                "--ctx".into(),
                ctx.to_string(),
            ]);
            let report = crate::admission_cmd::report_json(&opts)?;
            let mut budget = models_cmd::model_from_admission(&m.model, &report)?.allocation_budget;
            budget.margin_bytes = budget.margin_bytes.max(m.allocation_budget.margin_bytes);
            m.allocation_budget = budget;
        }
        m.context_window = ctx;
    }
    Ok(())
}

pub(super) fn expand(cfg: &mut Config, caps: &HostCapabilities) -> Result<Vec<Route>, String> {
    let mut routes = Vec::new();
    let mut sisters = Vec::new();
    for (id, m) in &mut cfg.models {
        if !m.advertised {
            continue;
        }
        let hw = Hardware::inspect(m, caps);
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
                "turbo" => m.turbo_profile.resolve(m.context_window, auto),
                "1m" => LaunchProfile {
                    context_window: 1_048_576,
                    kv_mode: KvMode::NvmePaged,
                    ..base
                },
                _ => base,
            };
            let separate = chat && (mode == "1m" || launch != base);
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
                configure(&mut sister, launch)?;
                sisters.push((alias.clone(), sister));
                match mode {
                    "fast" => m.fast_profile.enabled = Some(false),
                    "turbo" => m.turbo_profile.enabled = Some(false),
                    _ => (),
                }
            }
            let child = if separate { alias.clone() } else { id.clone() };
            routes.push(Route {
                alias,
                base: id.clone(),
                child,
                mode,
                launch,
                bank_bytes: hw.bank_bytes(launch),
            });
        }
        if chat {
            configure(m, base)?;
        }
    }
    for (alias, sister) in sisters {
        if cfg.models.insert(alias.clone(), sister).is_some() {
            return Err(format!("duplicate model {alias}"));
        }
    }
    Ok(routes)
}
