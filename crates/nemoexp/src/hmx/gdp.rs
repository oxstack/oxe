//! `OXN_OP_NEMO_GDP = 28` dispatch behind `OXN_NEMO_GDP_HVX=off|auto|on|prefill` (default `off`).
//!
//! Keeps the full `[H, DK, DV]` FP32 recurrent state resident in Hexagon v73 VTCM across
//! each call (`T = 1..=4096`) and reuses the runtime's existing `ACT` (32 MiB) and `OUT`
//! (48 MiB) rpcmem staging slots with zero extra allocations.
use super::*;
use oxn::NemoGdpParams;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Auto,
    On,
    Prefill,
}

impl Mode {
    pub fn read(get: impl Fn(&str) -> Option<String>) -> Result<Self> {
        match get("OXN_NEMO_GDP_HVX")
            .unwrap_or_else(|| "off".into())
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "" | "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "prefill" => Ok(Self::Prefill),
            other => Err(format!(
                "invalid OXN_NEMO_GDP_HVX={other:?} (expected off|auto|on|prefill)"
            )),
        }
    }

    // Keep decode and speculative verification on the same recurrence backend.
    pub fn use_hvx(self, rows: usize, prefilling: bool) -> bool {
        rows > 0
            && match self {
                Self::Off => false,
                Self::Prefill => prefilling,
                Self::Auto | Self::On => true,
            }
    }
}

#[inline]
fn align128(n: usize) -> usize {
    (n + 127) & !127
}

pub(crate) fn supported_shape(s: Shape, vtcm_bytes: u32) -> bool {
    if s.heads == 0
        || s.heads > oxn::NEMO_GDP_MAX_H as usize
        || s.dk == 0
        || !s.dk.is_multiple_of(32)
        || s.dk > oxn::NEMO_GDP_MAX_DK as usize
        || s.dv == 0
        || !s.dv.is_multiple_of(32)
        || s.dv > oxn::NEMO_GDP_MAX_DV as usize
    {
        return false;
    }
    let state_bytes = s.heads as u64 * s.dk as u64 * s.dv as u64 * 4;
    state_bytes <= oxn::NEMO_GDP_MAX_STATE_BYTES
        && oxn::nemo_gdp_vtcm_min_bytes(s.heads as u32, s.dk as u32, s.dv as u32)
            <= vtcm_bytes as u64
}

impl HmxRuntime {
    /// Run `OXN_OP_NEMO_GDP = 28` over `rows` tokens using the runtime's reusable `ACT`/`OUT` slots.
    /// When `state_in` differs from `state_out`, performs a non-destructive read from `state_in`
    /// and writes the updated state solely to `state_out` (safe for speculative verify windows).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdp_scan_impl(
        &mut self,
        s: Shape,
        rows: usize,
        mixed: &[f32],
        alpha: &[&[f32]],
        beta: &[&[f32]],
        state_in: Option<&[f32]>,
        state_out: &mut [f32],
        out_heads: &mut [f32],
        pre_norm: bool,
        stats: &mut Stats,
    ) -> Result<()> {
        let vtcm = self.ctx.vtcm_bytes()?;
        if self.gdp_hvx == Mode::Off || rows == 0 || !supported_shape(s, vtcm) {
            return Err("invalid Nano GDP HVX geometry or disabled".into());
        }
        let h = s.heads;
        let dk = s.dk;
        let dv = s.dv;
        let n_tok = h * (4 * dk + 3 * dv);
        let state_elems = h * dk * dv;
        let src_state = state_in.unwrap_or(&*state_out);
        if mixed.len() != rows * n_tok
            || alpha.len() != rows
            || beta.len() != rows
            || src_state.len() != state_elems
            || state_out.len() != state_elems
            || out_heads.len() != rows * h * dv
        {
            return Err("mismatched Nano GDP HVX buffer lengths".into());
        }

        let start = Instant::now();
        let a = self.ctx.act_buf_info(0, 0)?;
        let o = self.ctx.out_buf_info(0)?;
        let state_bytes = align128(state_elems * 4);
        let per_tok_act = n_tok * 4 + h * 4 + 3 * h * 4;
        let per_tok_out = h * dv * 4;
        if state_bytes + 512 >= a.len || per_tok_out == 0 {
            return Err("short GDP HVX staging buffer".into());
        }
        let max_t_act = (a.len - state_bytes - 512) / per_tok_act;
        let max_t_out = o.len / per_tok_out;
        let max_t = max_t_act.min(max_t_out).min(oxn::NEMO_GDP_MAX_T as usize);
        if max_t == 0 {
            return Err("GDP HVX chunk capacity is zero".into());
        }

        // Stage initial [H, DK, DV] state once at offset 0 of ACT.
        // SAFETY: exclusive borrow of HmxRuntime on the submit thread; bounds checked above.
        unsafe {
            std::ptr::copy_nonoverlapping(src_state.as_ptr().cast::<u8>(), a.ptr, state_elems * 4);
            oxn::cache::dcache_clean_invalidate(a.ptr, state_elems * 4);
        }

        let flags = if pre_norm {
            oxn::NEMO_GDP_F_PRE_NORM
        } else {
            0
        };
        let mut t0 = 0usize;
        while t0 < rows {
            let ct = (rows - t0).min(max_t);
            let off_state = 0usize;
            let off_mixed = align128(off_state + state_bytes);
            let mixed_bytes = align128(ct * n_tok * 4);
            let off_alpha = off_mixed + mixed_bytes;
            let alpha_bytes = align128(ct * h * 4);
            let off_beta = off_alpha + alpha_bytes;
            let beta_bytes = align128(ct * 3 * h * 4);
            if off_beta + beta_bytes > a.len || ct * h * dv * 4 > o.len {
                return Err("GDP HVX chunk staging overflow".into());
            }

            // Copy mixed, alpha, beta into ACT.
            // SAFETY: offsets and lengths validated against a.len above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    mixed[t0 * n_tok..][..ct * n_tok].as_ptr().cast::<u8>(),
                    a.ptr.add(off_mixed),
                    ct * n_tok * 4,
                );
                let dst_a = std::slice::from_raw_parts_mut(
                    a.ptr.add(off_alpha).cast::<f32>(),
                    alpha_bytes / 4,
                );
                for (i, row) in alpha[t0..t0 + ct].iter().enumerate() {
                    if row.len() != h {
                        return Err("invalid GDP alpha row width".into());
                    }
                    dst_a[i * h..(i + 1) * h].copy_from_slice(row);
                }
                if ct * h < dst_a.len() {
                    dst_a[ct * h..].fill(0.0);
                }
                let dst_b = std::slice::from_raw_parts_mut(
                    a.ptr.add(off_beta).cast::<f32>(),
                    beta_bytes / 4,
                );
                for (i, row) in beta[t0..t0 + ct].iter().enumerate() {
                    if row.len() != 3 * h {
                        return Err("invalid GDP beta row width".into());
                    }
                    dst_b[i * 3 * h..(i + 1) * 3 * h].copy_from_slice(row);
                }
                if ct * 3 * h < dst_b.len() {
                    dst_b[ct * 3 * h..].fill(0.0);
                }
                oxn::cache::dcache_clean(a.ptr.add(off_mixed), (off_beta + beta_bytes) - off_mixed);
            }

            let params = NemoGdpParams {
                mixed_slot: a.slot,
                mixed_off: off_mixed as u32,
                ab_slot: a.slot,
                alpha_off: off_alpha as u32,
                beta_off: off_beta as u32,
                state_in_slot: a.slot,
                state_in_off: off_state as u32,
                state_out_slot: a.slot,
                state_out_off: off_state as u32,
                out_slot: o.slot,
                out_off: 0,
                t: ct as u32,
                h: h as u32,
                dk: dk as u32,
                dv: dv as u32,
                flags,
            };
            let ctx = &mut self.ctx;
            let timing = self.submit.install(move || ctx.nemo_gdp(&params))?;

            // SAFETY: OUT holds [H, ct, DV] f32 and RPC has finished.
            let out_slice = unsafe {
                oxn::cache::dcache_clean_invalidate(o.ptr, h * ct * dv * size_of::<f32>());
                std::slice::from_raw_parts(o.ptr.cast::<f32>(), h * ct * dv)
            };
            if out_slice.iter().any(|v| !v.is_finite()) {
                FAILED.store(true, Ordering::Release);
                return Err("nonfinite GDP HVX output".into());
            }
            if t0 == 0 && ct == rows {
                out_heads.copy_from_slice(out_slice);
            } else {
                for hi in 0..h {
                    out_heads[(hi * rows + t0) * dv..][..ct * dv]
                        .copy_from_slice(&out_slice[hi * ct * dv..][..ct * dv]);
                }
            }
            stats.hmx_gdp_dsp_us += u64::from(timing.dsp_us);
            t0 += ct;
        }

        // SAFETY: state slab at ACT+0 holds final [H, DK, DV] f32 after all chunks complete.
        let st_slice = unsafe {
            oxn::cache::dcache_clean_invalidate(a.ptr, state_elems * size_of::<f32>());
            std::slice::from_raw_parts(a.ptr.cast::<f32>(), state_elems)
        };
        if st_slice.iter().any(|v| !v.is_finite()) {
            FAILED.store(true, Ordering::Release);
            return Err("nonfinite GDP HVX state".into());
        }
        state_out.copy_from_slice(st_slice);
        stats.gdp_scan_ns += start.elapsed().as_nanos();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hvx_dispatch_by_window_width() {
        for rows in 1..=4096 {
            assert!(Mode::Auto.use_hvx(rows, true), "prefill rows={rows}");
            assert!(Mode::Auto.use_hvx(rows, false), "decode/verify rows={rows}");
            assert!(Mode::Prefill.use_hvx(rows, true));
            assert!(!Mode::Prefill.use_hvx(rows, false));
            assert!(Mode::On.use_hvx(rows, true));
            assert!(Mode::On.use_hvx(rows, false));
            assert!(!Mode::Off.use_hvx(rows, true));
            assert!(!Mode::Off.use_hvx(rows, false));
        }
        for mode in [Mode::Off, Mode::Auto, Mode::On, Mode::Prefill] {
            assert!(!mode.use_hvx(0, true));
            assert!(!mode.use_hvx(0, false));
        }
    }

    #[test]
    fn mode_parses_off_auto_on_and_rejects_invalid() {
        assert_eq!(Mode::read(|_| None).unwrap(), Mode::Off);
        assert_eq!(Mode::read(|_| Some("".into())).unwrap(), Mode::Off);
        assert_eq!(Mode::read(|_| Some("off".into())).unwrap(), Mode::Off);
        assert_eq!(Mode::read(|_| Some("AUTO".into())).unwrap(), Mode::Auto);
        assert_eq!(Mode::read(|_| Some(" on ".into())).unwrap(), Mode::On);
        assert!(Mode::read(|_| Some("1".into())).is_err());
        assert!(Mode::read(|_| Some("bogus".into())).is_err());
    }
}
