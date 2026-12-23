//! Parse the complete command line before committing process-lifetime choices.
use oxe_control::advertise::CpuPlacement;

#[derive(Default)]
pub(super) struct Flags {
    w4: Option<&'static str>,
    w8: Option<&'static str>,
    attention: Option<&'static str>,
    placement: CpuPlacement,
    pub placed: Option<usize>,
}

pub(super) fn invalid<T>(message: String) -> T {
    eprintln!("oxe-server: {message}");
    std::process::exit(2)
}

impl Flags {
    pub fn parse(&mut self, flag: &str, value: &str) -> Result<(), String> {
        let choice = |options: &'static [&'static str]| {
            options
                .iter()
                .copied()
                .find(|s| *s == value)
                .ok_or_else(|| format!("{flag} expects {}", options.join("|")))
        };
        match flag {
            "--oxe-w4a8-moe" => self.w4 = Some(choice(&["off", "auto", "on"])?),
            "--oxe-w8a8" => {
                self.w8 = Some(choice(&["off", "auto", "on", "2pass", "3pass", "nofwht"])?)
            }
            "--oxe-npu-attn" => self.attention = Some(choice(&["auto", "hybrid", "only", "off"])?),
            "--oxe-placement" => {
                self.placement = match choice(&["auto", "quiet", "all"])? {
                    "all" => CpuPlacement::AllCores,
                    "quiet" => CpuPlacement::Quiet,
                    _ => CpuPlacement::Auto,
                }
            }
            _ => return Err(format!("unknown argument {flag}")),
        }
        Ok(())
    }

    // FITQ pools use the allowed performance cores with CPU 0 last.
    // Quiet omits that final core. All overrides the default decode cap.
    #[cfg(any(
        test,
        all(
            feature = "flash",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )
    ))]
    pub fn fitq_threads(
        &self,
        decode: Option<usize>,
        batch: Option<usize>,
    ) -> (Option<usize>, Option<usize>) {
        let Some(n) = self.placed else {
            return (decode, batch);
        };
        let width = |limit: Option<usize>| Some(limit.unwrap_or(n).min(n));
        (width(decode), width(batch))
    }

    pub fn apply(&mut self, npu: bool, cpus: &mut Option<String>) -> Result<(), String> {
        if !npu && (self.w4.is_some() || self.w8.is_some()) {
            return Err("--oxe-w4a8-moe and --oxe-w8a8 require --oxe-npu-prefill".into());
        }
        #[cfg(feature = "npu-prefill")]
        {
            use oxn::wfmt;
            if let Some(mode) = self.w4 {
                wfmt::set_w4a8_moe_override(wfmt::parse_w4a8_moe_env(Some(mode)));
            }
            if let Some(mode) = self.w8 {
                wfmt::set_w8a8_override(wfmt::parse_w8a8_env(Some(mode)));
            }
            if let Some(mode) = self.attention {
                model::npu_prefill::set_npu_attn_override(model::npu_prefill::NpuAttnMode::parse(
                    mode,
                ));
                #[cfg(feature = "flash-npu")]
                qwen4exp::npu_prefill::set_npu_attn_override(mode);
            }
        }
        if cpus.is_none() && self.placement != CpuPlacement::Auto {
            let team = match self.placement {
                CpuPlacement::Quiet => sched::placement::quiet_profile_team(),
                _ => Some(sched::online_allowed_cpus()),
            };
            if let Some(team) = team.filter(|t| !t.is_empty()) {
                *cpus = Some(
                    team.iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(","),
                );
                self.placed = Some(team.len());
            }
        }
        Ok(())
    }
}

#[test]
fn fitq_profile_widths() {
    let mut flags = Flags::default();
    assert_eq!(flags.fitq_threads(None, None), (None, None));
    flags.parse("--oxe-placement", "all").unwrap();
    flags.apply(false, &mut None).unwrap();
    let n = sched::online_allowed_cpus().len();
    assert_eq!(flags.fitq_threads(None, Some(1)), (Some(n), Some(1)));
    let mut quiet = Flags::default();
    quiet.parse("--oxe-placement", "quiet").unwrap();
    let mut cpus = None;
    quiet.apply(false, &mut cpus).unwrap();
    let width = cpus.map(|s| s.split(',').count());
    assert_eq!(quiet.fitq_threads(None, None), (width, width));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flags_are_closed_and_quantization_requires_prefill() {
        let mut flags = Flags::default();
        for flag in [
            "--oxe-placement",
            "--oxe-npu-attn",
            "--oxe-w4a8-moe",
            "--oxe-w8a8",
        ] {
            assert!(flags.parse(flag, "bogus").is_err());
        }
        flags.parse("--oxe-placement", "all").unwrap();
        let mut cpus = Some("1,2".into());
        flags.apply(false, &mut cpus).unwrap();
        assert_eq!(cpus.as_deref(), Some("1,2"));
        flags.parse("--oxe-w4a8-moe", "auto").unwrap();
        assert!(flags.apply(false, &mut None).is_err());
        for v in ["off", "auto", "on", "2pass", "3pass", "nofwht"] {
            flags.parse("--oxe-w8a8", v).unwrap();
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn cli_isolates_persisted_arithmetic() {
        use oxn::wfmt;
        let mut flags = Flags::default();
        let strict = server::state_store::arith_env();
        flags.parse("--oxe-w4a8-moe", "auto").unwrap();
        flags.apply(true, &mut None).unwrap();
        assert_eq!(wfmt::w4a8_moe_env_mode(), wfmt::W4a8MoeMode::Auto);
        assert_ne!(strict, server::state_store::arith_env());
        flags.parse("--oxe-w8a8", "2pass").unwrap();
        flags.parse("--oxe-npu-attn", "hybrid").unwrap();
        flags.apply(true, &mut None).unwrap();
        assert!(wfmt::w8a8_env_config().two_pass);
        assert_eq!(model::npu_prefill::NpuAttnMode::from_env().name(), "hybrid");
        assert!(server::state_store::arith_env().contains("OXE_NPU_ATTN=hybrid"));
    }
}
