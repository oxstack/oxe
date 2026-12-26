//! OXQSTQ1 and OXQSTQ2 routed projections. The four-row codec and dot schedule are
//! adapted from NeMo E17. Qwen uses SwiGLU with paired gate/up rows in v2.
use crate::qwen4_experts::{EXPERTS, FF_EXP, LAYERS, N_EMBD, TOP_K};
use half::f16;
mod calibration;
#[path = "../../stq_fisher.rs"]
mod fisher;
mod kernel;
use kernel::{dot, Rate};
mod store {

    #[cfg(target_os = "linux")]
    impl Sidecar {
        pub(crate) fn advise_expert(&self, layer: usize, expert: usize) -> bool {
            use std::os::fd::AsRawFd;
            if let Some(store) = self.ox.get() {
                return store.advise_expert(layer, expert);
            }
            let Some(bank) = self.bank.get() else {
                return false;
            };
            if layer >= LAYERS || expert >= EXPERTS {
                return false;
            }
            let key = layer * EXPERTS + expert;
            let start = HEADER + bank.plan.index(key).1;
            let end = HEADER + bank.plan.index(key + 1).1;
            if end > bank.data.len() - 32 || start >= end {
                return false;
            }
            // SAFETY: validated record bounds fit off_t, the fd remains
            // owned throughout this call and no mapping contents change.
            unsafe {
                libc::posix_fadvise(
                    bank.file.as_raw_fd(),
                    start as _,
                    (end - start) as _,
                    libc::POSIX_FADV_WILLNEED,
                ) == 0
            }
        }

        #[cfg(test)]
        pub(crate) fn advice_fixture(format: Format) -> Self {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            let id = fingerprint(std::iter::empty()).unwrap();
            let plan = Plan::Mixed;
            let mut bytes = vec![0; HEADER + plan.index(TOP_K).1];
            bytes[..8].copy_from_slice(if format == Format::V1 {
                b"OXQSTQ1\0"
            } else {
                b"OXQSTQ2\0"
            });
            bytes[8] = format as u8;
            bytes[9] = 9;
            bytes[16..HEADER].copy_from_slice(&id);
            bytes[HEADER..].fill(0x10); // finite nonzero FP16 scales in both codecs
            let mut digest = Checksum::new(format);
            digest.update(&bytes);
            bytes.extend_from_slice(&digest.finalize());
            file.write_all(&bytes).unwrap();
            let side = Self {
                discovery: Discovery::On,
                files: Some(Ok(Vec::new())),
                ..Default::default()
            };
            side.load(file.path(), 1, TOP_K, || Ok(())).unwrap();
            side
        }
    }
    include!("stq/store.rs");
}

#[cfg(test)]
pub(crate) fn allocations() -> usize {
    tests::ALLOCS.with(|n| n.get())
}

pub(crate) use store::checkpoint;
pub(crate) use store::Sidecar;
pub use store::{check_mapped_fallback, pack, pack_calibrated, pack_format, pack_profile, Format};

const MATRIX: usize = N_EMBD * FF_EXP;

// Orthonormal signed Walsh-Hadamard, independent of thread and row order.
fn rotate(row: &mut [f32]) {
    #[cfg(qsa_asm)]
    if matches!(row.len(), N_EMBD | FF_EXP) && row.len().is_power_of_two() && row.len() >= 16 {
        unsafe extern "C" {
            fn oxe_qwen4_rotate(x: *mut f32, signs: *const f32, n: usize);
        }
        fn signs<const N: usize>() -> [f32; N] {
            let mut values = [1.; N];
            normalize(&mut values);
            values
        }
        static UP: std::sync::LazyLock<[f32; N_EMBD]> = std::sync::LazyLock::new(signs);
        static DOWN: std::sync::LazyLock<[f32; FF_EXP]> = std::sync::LazyLock::new(signs);
        let factors = if row.len() == N_EMBD {
            UP.as_ptr()
        } else {
            DOWN.as_ptr()
        };
        // SAFETY: the immutable table matches the complete power-of-two row.
        unsafe { oxe_qwen4_rotate(row.as_mut_ptr(), factors, row.len()) };
        return;
    }
    rotate_ref(row);
}

fn normalize(row: &mut [f32]) {
    let mut seed = 0x9e3779b9u32;
    let norm = (row.len() as f32).sqrt().recip();
    for v in row.iter_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        *v *= if seed & 1 == 0 { norm } else { -norm };
    }
}

fn rotate_ref(row: &mut [f32]) {
    normalize(row);
    let mut stride = 1;
    while stride < row.len() {
        for pair in row.chunks_exact_mut(2 * stride) {
            let (lo, hi) = pair.split_at_mut(stride);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        stride *= 2;
    }
}
// One survivor for each of four interleaved coordinates. Strict comparison
// preserves first-branch tie breaking on all three implementations.
#[inline(always)]
fn update(
    x: &[f32; 4],
    level: f32,
    cost: &[f32; 4],
    path: &[u32; 4],
    code: u32,
    best: &mut [f32; 4],
    next: &mut [u32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is baseline. Every slice spans exactly one unaligned vector.
        unsafe {
            let delta = _mm_sub_ps(_mm_loadu_ps(x.as_ptr()), _mm_set1_ps(level));
            let score = _mm_add_ps(_mm_loadu_ps(cost.as_ptr()), _mm_mul_ps(delta, delta));
            let old = _mm_loadu_ps(best.as_ptr());
            let mask = _mm_castps_si128(_mm_cmplt_ps(score, old));
            let candidate = _mm_or_si128(
                _mm_loadu_si128(path.as_ptr().cast()),
                _mm_set1_epi32(code as i32),
            );
            let kept = _mm_andnot_si128(mask, _mm_loadu_si128(next.as_ptr().cast()));
            _mm_storeu_si128(
                next.as_mut_ptr().cast(),
                _mm_or_si128(kept, _mm_and_si128(mask, candidate)),
            );
            _mm_storeu_ps(best.as_mut_ptr(), _mm_min_ps(score, old));
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline. Each input and destination has four lanes.
        unsafe {
            let delta = vsubq_f32(vld1q_f32(x.as_ptr()), vdupq_n_f32(level));
            let score = vaddq_f32(vld1q_f32(cost.as_ptr()), vmulq_f32(delta, delta));
            let old = vld1q_f32(best.as_ptr());
            let mask = vcltq_f32(score, old);
            let candidate = vorrq_u32(vld1q_u32(path.as_ptr()), vdupq_n_u32(code));
            vst1q_u32(
                next.as_mut_ptr(),
                vbslq_u32(mask, candidate, vld1q_u32(next.as_ptr())),
            );
            vst1q_f32(best.as_mut_ptr(), vbslq_f32(mask, score, old));
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for i in 0..4 {
        let delta = x[i] - level;
        let score = cost[i] + delta * delta;
        if score < best[i] {
            best[i] = score;
            next[i] = path[i] | code;
        }
    }
}

// Four independent paths in parallel. The low bit of each branch selects
// the destination state. Store both survivor paths as eight packed nibbles.
fn search(rate: Rate, x: &[f32; 32], scale: f32, w: &mut [u8], row: usize) -> [u32; 4] {
    let lut = rate.levels().map(|v| v as f32 * scale);
    let mut cost = [[0.; 4], [f32::INFINITY; 4]];
    let mut path = [[0u32; 4]; 2];
    for t in 0..8 {
        let mut best = [[f32::INFINITY; 4]; 2];
        let mut next = [[0u32; 4]; 2];
        for q in 0..rate.branches(t) {
            for prev in 0..2 {
                let d = q & 1;
                update(
                    &x.as_chunks::<4>().0[t],
                    lut[2 * q + prev],
                    &cost[prev],
                    &path[prev],
                    (q as u32) << (4 * t),
                    &mut best[d],
                    &mut next[d],
                );
            }
        }
        cost = best;
        path = next;
    }
    let paths = std::array::from_fn(|lane| path[usize::from(cost[1][lane] < cost[0][lane])][lane]);
    for (lane, &p) in paths.iter().enumerate() {
        let i = row * 4 + lane;
        for t in 0..8 {
            let q = (p >> (4 * t)) as u8 & 15;
            w[i + 16 * (t / 4)] |= (q & 3) << (2 * (t % 4));
            match rate {
                Rate::TwoAndHalf if t % 2 == 1 => {
                    w[32 + i % 8] |= (q >> 2) << (t / 2 + 4 * (i / 8))
                }
                Rate::Three | Rate::ThreeAndHalf => {
                    w[32 + i] |= ((q >> 2) & 1) << t;
                    if rate == Rate::ThreeAndHalf && t % 2 == 1 {
                        w[48 + i % 8] |= (q >> 3) << (t / 2 + 4 * (i / 8));
                    }
                }
                _ => {}
            }
        }
    }
    paths
}

// Fit the signed scale to the selected paths. This offline least-squares
// step matters for symmetric inputs where mirroring alone need not help.
fn fit(values: &[f32; 32], paths: [u32; 4], rate: Rate, stats: &mut [f32; 2]) {
    let lut = rate.levels();
    for (lane, path) in paths.into_iter().enumerate() {
        let mut state = 0;
        for t in 0..8 {
            let q = ((path >> (4 * t)) & 15) as usize;
            let level = lut[2 * q + state] as f32;
            stats[0] += values[t * 4 + lane] * level;
            stats[1] += level * level;
            state = q & 1;
        }
    }
}

// In v2 zip gate and up so each four-row dot produces two SwiGLU
// channels from the same Q8 activation loads. Down remains row-major.
fn pack_matrix(
    format: Format,
    rate: Rate,
    src: &mut [f32],
    cols: usize,
    up: Option<&mut [f32]>,
) -> Result<Vec<u8>, String> {
    pack_weighted(format, rate, src, cols, up, None)
}

fn pack_weighted(
    format: Format,
    rate: Rate,
    src: &mut [f32],
    cols: usize,
    up: Option<&mut [f32]>,
    importance: Option<&[f64]>,
) -> Result<Vec<u8>, String> {
    let paired = up.is_some();
    if !cols.is_power_of_two()
        || cols < 128
        || src.is_empty()
        || !src.len().is_multiple_of(cols)
        || !(src.len() / cols).is_multiple_of(if paired { 2 } else { 4 })
        || up.as_ref().is_some_and(|x| x.len() != src.len())
        || importance.is_some_and(|x| x.len() != src.len() / cols)
    {
        return Err("invalid STQ matrix shape".into());
    }
    let len = (src.len() / if paired { 256 } else { 512 })
        .checked_mul(rate.tile())
        .ok_or("STQ matrix too large")?;
    let mut result = vec![0; len];
    let mut extra = up.unwrap_or_default().chunks_exact_mut(cols);
    let rows = src
        .chunks_exact_mut(cols)
        .flat_map(|row| std::iter::once(row).chain(extra.next()));
    for (i, x) in rows.enumerate() {
        let r = i % 4;
        let stride = cols / 128 * rate.tile();
        let tiles = &mut result[i / 4 * stride..][..stride];
        let channel = if paired { i / 2 } else { i };
        rotate(x);
        for (tile, values) in tiles
            .chunks_exact_mut(rate.tile())
            .zip(x.as_chunks::<128>().0)
        {
            let rms = (values.iter().map(|v| v * v).sum::<f32>() / 128.).sqrt();
            let mut scale = f16::from_f32(rms / 42.);
            if !scale.is_finite() {
                return Err("invalid STQ weight scale".into());
            }
            if format == Format::V2 {
                // Even a zero row needs a nonzero scale in v2.
                scale = scale.max(f16::from_bits(1));
                if channel % 2 == 1 {
                    scale = -scale;
                }
            }
            if let Some(weights) = importance {
                fisher::pack_row(rate, values, scale, weights[channel], tile, r);
                continue;
            }
            let mut stats = [0.; 2];
            for (block, v) in tile[8..]
                .chunks_exact_mut(rate.bytes())
                .zip(values.as_chunks::<32>().0)
            {
                let paths = search(rate, v, scale.to_f32(), block, r);
                if format == Format::V2 {
                    fit(v, paths, rate, &mut stats);
                }
            }
            if format == Format::V2 && stats[1] > 0. {
                let fitted = f16::from_f32(stats[0] / stats[1]);
                if fitted.is_finite() && fitted.to_f32() * scale.to_f32() > 0. {
                    scale = fitted;
                }
            }
            tile[2 * r..2 * r + 2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    Ok(result)
}

const MAX_BATCH: usize = 64;

// Match the native kernels without padding or changing reduction order.
fn panels(m: usize, mut visit: impl FnMut(usize, usize)) {
    // Portable decoding can apply each reconstructed level to all
    // hits at once, without the register limits of the SDOT kernels.
    #[cfg(qsa_asm)]
    let native = std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(qsa_asm))]
    let native = false;
    if !native {
        visit(0, m);
        return;
    }
    let mut start = 0;
    while start < m {
        let width = (m - start).min(8);
        visit(start, width);
        start += width;
    }
}

struct Scratch {
    rows: Vec<f32>,
    q: Vec<[i8; 32]>,
    factors: Vec<f32>,
}
impl Scratch {
    fn new() -> Self {
        let n = MAX_BATCH * N_EMBD;
        Self {
            rows: vec![0.; n],
            q: vec![[0; 32]; n / 32],
            factors: vec![0.; n / 32],
        }
    }
    fn prepare(&mut self, cols: usize, m: usize) {
        panels(m, |start, width| {
            for a in start..start + width {
                let x = &mut self.rows[a * cols..][..cols];
                rotate(x);
                for (j, v) in x.as_chunks::<32>().0.iter().enumerate() {
                    let k = start * (cols / 32) + j * width + a - start;
                    let scale = v.iter().fold(0f32, |p, x| p.max(x.abs())) / 127.;
                    self.factors[k] = scale;
                    let inv = if scale == 0. { 0. } else { scale.recip() };
                    self.q[k] = v.map(|x| (x * inv).round_ties_even() as i8);
                }
            }
        });
    }
    fn project<const REF: bool>(&mut self, rate: Rate, w: &[u8], cols: usize, m: usize) {
        self.project_groups::<REF, false>(rate, w, cols, m)
    }
    fn project_groups<const REF: bool, const PAIRED: bool>(
        &mut self,
        rate: Rate,
        w: &[u8],
        cols: usize,
        m: usize,
    ) {
        // Keep the weight group (at most 3.2 KiB) in L1 across all
        // panels before advancing, even for 64 hits on one expert.
        for (i, group) in w.chunks_exact(cols / 128 * rate.tile()).enumerate() {
            panels(m, |start, width| match width {
                1 => self.group::<1, REF, PAIRED>(rate, group, cols, i, start, width),
                2 => self.group::<2, REF, PAIRED>(rate, group, cols, i, start, width),
                3 => self.group::<3, REF, PAIRED>(rate, group, cols, i, start, width),
                4 => self.group::<4, REF, PAIRED>(rate, group, cols, i, start, width),
                5 => self.group::<5, REF, PAIRED>(rate, group, cols, i, start, width),
                6 => self.group::<6, REF, PAIRED>(rate, group, cols, i, start, width),
                7 => self.group::<7, REF, PAIRED>(rate, group, cols, i, start, width),
                8 => self.group::<8, REF, PAIRED>(rate, group, cols, i, start, width),
                _ => self.group::<MAX_BATCH, true, PAIRED>(rate, group, cols, i, start, width),
            });
        }
    }
    fn group<const M: usize, const REF: bool, const PAIRED: bool>(
        &mut self,
        rate: Rate,
        group: &[u8],
        cols: usize,
        i: usize,
        start: usize,
        width: usize,
    ) {
        let q = &self.q[start * (cols / 32)..];
        let factors = &self.factors[start * (cols / 32)..];
        let sum = Self::dots::<M, REF>(rate, group, q, factors, width);
        let rows = MATRIX / cols;
        for (a, v) in sum[..width].iter().enumerate() {
            let dst = &mut self.rows[(start + a) * rows..][..rows];
            if PAIRED {
                for (j, &[g, u]) in v.as_chunks::<2>().0.iter().enumerate() {
                    dst[2 * i + j] = u * (g / (1. + (-g).exp()));
                }
            } else {
                dst[4 * i..][..4].copy_from_slice(v);
            }
        }
    }
    fn dots<const M: usize, const REF: bool>(
        rate: Rate,
        group: &[u8],
        q: &[[i8; 32]],
        factors: &[f32],
        width: usize,
    ) -> [[f32; 4]; M] {
        let mut sum = [[0.; 4]; M];
        #[cfg(qsa_asm)]
        if !REF && std::arch::is_aarch64_feature_detected!("dotprod") {
            kernel::rows(rate, group, q, factors, &mut sum);
            return sum;
        }
        for (j, tile) in group.chunks_exact(rate.tile()).enumerate() {
            let scales: [f32; 4] = std::array::from_fn(|r| {
                f16::from_le_bytes([tile[2 * r], tile[2 * r + 1]]).to_f32()
            });
            for (b, block) in tile[8..].chunks_exact(rate.bytes()).enumerate() {
                let mut dots = [[0; 4]; M];
                let offset = (j * 4 + b) * width;
                if REF || !matches!(width, 1 | 4 | 8) {
                    kernel::reference(rate, block, &q[offset..][..width], &mut dots[..width])
                } else {
                    dot(rate, block, &q[offset..][..width], &mut dots[..width])
                }
                for a in 0..width {
                    for (r, scale) in scales.iter().enumerate() {
                        sum[a][r] += (dots[a][r] as f32 * scale) * factors[offset + a];
                    }
                }
            }
        }
        sum
    }
    fn expert(&mut self, format: Format, rate: Rate, w: &[u8], m: usize) {
        let size = w.len() / 3;
        self.prepare(N_EMBD, m);
        if format == Format::V2 {
            self.project_groups::<false, true>(rate, &w[..2 * size], N_EMBD, m);
        } else {
            self.project::<false>(rate, &w[..size], N_EMBD, m);
            let n = m * FF_EXP;
            // The input is already quantized. Reuse the spare row space.
            self.rows.copy_within(..n, n);
            self.project::<false>(rate, &w[size..2 * size], N_EMBD, m);
            let (up, gate) = self.rows.split_at_mut(n);
            for (u, g) in up.iter_mut().zip(gate.iter()) {
                *u *= g / (1. + (-g).exp());
            }
        }
        self.prepare(FF_EXP, m);
        self.project::<false>(rate, &w[2 * size..], FF_EXP, m);
    }
}

pub(crate) use store::{expand, fingerprint};
#[cfg(test)]
mod tests;

fn profile_rates(
    path: &std::path::Path,
    id: [u8; 32],
    target: Option<f64>,
) -> Result<Vec<Rate>, String> {
    let doc = crate::xray::read_json(path, 16 << 20)?;
    if doc["version"] != 1 || doc["checkpoint"] != crate::xray::hex(id) {
        return Err("unsupported xray version or checkpoint fingerprint mismatch".into());
    }
    let layers = doc["layers"]
        .as_array()
        .filter(|v| v.len() == LAYERS)
        .ok_or("xray layer count mismatch")?;
    let mut rates = vec![None; LAYERS * EXPERTS];
    let mut high = Vec::new();
    for l in layers {
        let layer = l["layer"]
            .as_u64()
            .filter(|&n| n < LAYERS as u64)
            .ok_or("invalid layer")? as usize;
        for row in l["experts"]
            .as_array()
            .filter(|v| v.len() == EXPERTS)
            .ok_or("xray expert count mismatch")?
        {
            let expert = row["expert_id"]
                .as_u64()
                .filter(|&n| n < EXPERTS as u64)
                .ok_or("invalid expert")? as usize;
            let key = layer * EXPERTS + expert;
            let rate = match (row["bucket"].as_str(), row["bpw"].as_f64()) {
                (Some("High"), Some(3.)) => Rate::Three,
                (Some("SafeUnknown"), Some(2.5)) => Rate::TwoAndHalf,
                (Some("ForeignSpecialist"), Some(2.)) => Rate::Two,
                _ => return Err(format!("invalid bucket or bpw at {layer}/{expert}")),
            };
            if rates[key].replace(rate).is_some() {
                return Err("duplicate xray expert".into());
            }
            if rate == Rate::Three && target.is_some() {
                let mass = row["keep_mass"]
                    .as_f64()
                    .filter(|m| m.is_finite() && *m >= 0.)
                    .ok_or("invalid keep_mass")?;
                high.push((
                    mass,
                    row["hits"].as_u64().ok_or("invalid hits")?,
                    row["prompts"].as_u64().ok_or("invalid prompts")?,
                    key,
                ));
            }
        }
    }
    let mut rates = rates
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or("missing expert")?;
    let bytes = budget(&mut rates, high, target)?;
    let [a, b, c] = [Rate::Three, Rate::TwoAndHalf, Rate::Two]
        .map(|r| rates.iter().filter(|&&v| v == r).count());
    eprintln!("OXQSTQ2 3.0={a} 2.5={b} 2.0={c} total_bytes={bytes}");
    Ok(rates)
}

fn budget(
    rates: &mut [Rate],
    mut high: Vec<(f64, u64, u64, usize)>,
    target: Option<f64>,
) -> Result<usize, String> {
    use store::record_bytes;
    let mut bytes = store::indexed_bytes(rates)?;
    if let Some(gb) = target {
        if !gb.is_finite() || gb <= 0. {
            return Err("expected positive finite decimal GB".into());
        }
        let step = record_bytes(Rate::Three) - record_bytes(Rate::TwoAndHalf);
        let floor = bytes - high.len() * step;
        let exceeds = |n: usize| n as f64 / 1e9 > gb;
        if exceeds(floor) {
            return Err(format!("target below protected floor of {floor} bytes"));
        }
        // Finite masses and a unique layer-major key give a total ordering.
        high.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
        for (_, _, _, key) in high {
            if !exceeds(bytes) {
                break;
            }
            rates[key] = Rate::TwoAndHalf;
            bytes -= step;
        }
    }
    Ok(bytes)
}

#[test]
fn exact_budget() {
    use Rate::*;
    let original = [Three, Three, Three, Three, Three, TwoAndHalf, Two];
    let ranking = vec![
        (1., 2, 2, 3),
        (1., 2, 2, 2),
        (1., 2, 1, 4),
        (1., 1, 5, 1),
        (2., 0, 0, 0),
    ];
    let mut rates = original;
    let full = budget(&mut rates, ranking.clone(), None).unwrap();
    assert_eq!(full, 87 + 5 * 1228800 + 1032192 + 835584);
    let gb = |b: usize| Some(b as f64 / 1e9);
    let mut expected = original;
    for (n, key) in [1, 4, 2, 3, 0].into_iter().enumerate() {
        let bytes = full - n * 196608;
        rates = original;
        assert_eq!(
            budget(&mut rates, ranking.clone(), gb(bytes)).unwrap(),
            bytes
        );
        assert_eq!(rates, expected);
        expected[key] = TwoAndHalf;
        rates = original;
        assert_eq!(
            budget(&mut rates, ranking.clone(), gb(bytes - 1)).unwrap(),
            bytes - 196608
        );
        assert_eq!(rates, expected);
    }
    rates = original;
    assert!(budget(&mut rates, ranking, gb(full - 5 * 196608 - 1)).is_err());
    assert_eq!(rates, original);
}

#[test]
fn complete_profile_validation() {
    use serde_json::json;
    let file = tempfile::NamedTempFile::new().unwrap();
    let id = [42; 32];
    let mut doc = json!({"version":1,"checkpoint":crate::xray::hex(id),"layers":(0..LAYERS).rev().map(|l|json!({
        "layer":l,"experts":(0..EXPERTS).rev().map(|i|json!({"expert_id":i,"bucket":"SafeUnknown","bpw":2.5})).collect::<Vec<_>>()
    })).collect::<Vec<_>>()});
    let parse = |v: &serde_json::Value| {
        std::fs::write(file.path(), serde_json::to_vec(v).unwrap()).unwrap();
        profile_rates(file.path(), id, Some(12.))
    };
    doc["layers"][0]["experts"][0] =
        json!({"expert_id":255,"bucket":"High","bpw":3.,"keep_mass":1.0,"hits":2,"prompts":1});
    doc["layers"][0]["experts"][1] = json!({"expert_id":254,"bucket":"ForeignSpecialist","bpw":2.});
    let rates = parse(&doc).unwrap();
    assert_eq!(rates.len(), 10240);
    assert_eq!(&rates[10237..], &[Rate::TwoAndHalf, Rate::Two, Rate::Three]);
    assert!(profile_rates(file.path(), [0; 32], None).is_err());
    for (key, bad) in [
        ("expert_id", json!(254)),
        ("bpw", json!(2.)),
        ("bucket", json!("deleted")),
        ("hits", json!(null)),
        ("keep_mass", json!(-1)),
    ] {
        let old = doc["layers"][0]["experts"][0][key].take();
        doc["layers"][0]["experts"][0][key] = bad;
        assert!(parse(&doc).is_err());
        doc["layers"][0]["experts"][0][key] = old;
    }
    doc["layers"][0]["experts"].as_array_mut().unwrap().pop();
    assert!(parse(&doc).is_err());
    doc["layers"].as_array_mut().unwrap().pop();
    assert!(parse(&doc).is_err());
}
