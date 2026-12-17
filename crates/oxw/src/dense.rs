//! Sparse OXW1 target. Calibrate against reconstruction error after rounding
//! the shared scales to binary16. Scratch space is independent of model size.
use super::*;
use half::{bf16, f16};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensePrecisionProfile {
    Q4K,
    Q6K,
}
use DensePrecisionProfile::*;
impl std::str::FromStr for DensePrecisionProfile {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "q4k" => Ok(Q4K),
            "q6k" => Ok(Q6K),
            _ => Err("expected q4k or q6k".into()),
        }
    }
}
impl DensePrecisionProfile {
    pub fn target(self) -> &'static str {
        match self {
            Q4K => "dense-q4k-v1",
            Q6K => "dense-q6k-v1",
        }
    }
    pub fn ty(self) -> GgmlType {
        match self {
            Q4K => GgmlType::Q4_K,
            Q6K => GgmlType::Q6_K,
        }
    }
}
pub(super) fn profile(s: &str) -> Option<DensePrecisionProfile> {
    [Q4K, Q6K].into_iter().find(|p| p.target() == s)
}

pub fn is_fast_dense_backbone_tensor(name: &str, dims: &[u64; 4], ty: GgmlType) -> bool {
    let Some((layer, op)) = name
        .strip_prefix("blk.")
        .and_then(|s| s.strip_suffix(".weight"))
        .and_then(|s| s.split_once('.'))
    else {
        return false;
    };
    if !matches!(
        ty,
        GgmlType::F16 | GgmlType::BF16 | GgmlType::F32 | GgmlType::Q8_0
    ) || dims[0] == 0
        || !dims[0].is_multiple_of(256)
        || dims[1] <= 1
        || dims[2..] != [1, 1]
    {
        return false;
    }
    // Qwen4-35B's optional next-token head is blk.40.
    layer
        .parse::<u8>()
        .is_ok_and(|i| i < 40 && i.to_string() == layer)
        && matches!(
            op,
            "attn_q"
                | "attn_k"
                | "attn_v"
                | "attn_output"
                | "attn_qkv_gate"
                | "attn_qkv"
                | "attn_gate"
                | "ssm_in"
                | "ssm_out"
                | "ffn_gate_shexp"
                | "ffn_up_shexp"
                | "ffn_down_shexp"
        )
}

fn unpack(b: &[u8], ty: u32) -> Result<[f32; 256]> {
    let mut x = [0.; 256];
    for (i, v) in x.iter_mut().enumerate() {
        let pair = |j| [b[j], b[j + 1]];
        *v = match ty {
            0 => f32::from_le_bytes(b[4 * i..4 * i + 4].try_into()?),
            1 => f16::from_le_bytes(pair(i * 2)).to_f32(),
            30 => bf16::from_le_bytes(pair(i * 2)).to_f32(),
            8 => {
                let j = i / 32 * 34;
                f16::from_le_bytes(pair(j)).to_f32() * b[j + 2 + i % 32] as i8 as f32
            }
            _ => return Err("unsupported dense source".into()),
        };
        ensure(v.is_finite() && v.abs() <= 65504.)?;
    }
    Ok(x)
}
fn shared(b: &mut [u8], peak: f32, levels: f32) -> f32 {
    let d = f16::from_f32(peak / levels);
    b[..2].copy_from_slice(&d.to_le_bytes());
    d.to_f32()
}
fn code(x: f32, d: f32, max: u8) -> u8 {
    if d == 0. {
        0
    } else {
        ((x / d).round() as u8).min(max)
    }
}
fn pack(x: &[f32; 256], p: DensePrecisionProfile, b: &mut [u8]) {
    b.fill(0);
    match p {
        Q4K => {
            let mut ranges = [(0., 0.); 8];
            for (r, g) in ranges.iter_mut().zip(x.as_chunks::<32>().0.iter()) {
                let m = -g.iter().copied().fold(0., f32::min);
                *r = ((g.iter().copied().fold(0., f32::max) + m) / 15., m);
            }
            let d = shared(b, ranges.iter().map(|r| r.0).fold(0., f32::max), 63.);
            let dm = shared(
                &mut b[2..],
                ranges.iter().map(|r| r.1).fold(0., f32::max),
                63.,
            );
            for (j, (&(s, m), g)) in ranges.iter().zip(x.as_chunks::<32>().0.iter()).enumerate() {
                let a = code(s, d, 63);
                let c = code(m, dm, 63);
                let mut best = (f32::INFINITY, 0, 0);
                // Joint local least-squares search on the representable scale/min grid.
                for sc in a.saturating_sub(2)..=(a + 1).min(63) {
                    for mn in c.saturating_sub(1)..=(c + 1).min(63) {
                        let step = d * sc as f32;
                        let offset = dm * mn as f32;
                        let mut err = 0.;
                        for &v in g {
                            let y = v + offset;
                            let e = y - step * code(y, step, 15) as f32;
                            err += e * e;
                        }
                        if err < best.0 {
                            best = (err, sc, mn)
                        }
                    }
                }
                let (_, sc, mn) = best;
                if j < 4 {
                    b[4 + j] = sc;
                    b[8 + j] = mn;
                } else {
                    b[j] |= (sc >> 4) << 6;
                    b[4 + j] |= (mn >> 4) << 6;
                    b[8 + j] = (sc & 15) | (mn << 4);
                }
                for (i, &v) in g.iter().enumerate() {
                    b[16 + 32 * (j / 2) + i] |=
                        code(v + dm * mn as f32, d * sc as f32, 15) << (4 * (j % 2));
                }
            }
        }
        Q6K => {
            let peak = x.iter().map(|v| v.abs()).fold(0., f32::max);
            let d = shared(&mut b[208..], peak / 31., 127.);
            for (j, g) in x.as_chunks::<16>().0.iter().enumerate() {
                let max = g.iter().map(|v| v.abs()).fold(0., f32::max);
                let a = code(max / 31., d, 127);
                let mut best = (f32::INFINITY, 0);
                let quant = |v: f32, s: f32| {
                    if s == 0. {
                        0
                    } else {
                        (v / s).round().clamp(-32., 31.) as i32
                    }
                };
                for sc in a.saturating_sub(3)..=(a + 1).min(127) {
                    let s = d * sc as f32;
                    let err = g
                        .iter()
                        .map(|&v| {
                            let e = v - s * quant(v, s) as f32;
                            e * e
                        })
                        .sum::<f32>();
                    if err < best.0 {
                        best = (err, sc)
                    }
                }
                b[192 + j] = best.1;
                for (i, &v) in g.iter().enumerate() {
                    let q = (quant(v, d * best.1 as f32) + 32) as u8;
                    b[64 * (j / 8) + 16 * (j % 4) + i] |= (q & 15) << (4 * (j / 4 % 2));
                    b[128 + 32 * (j / 8) + 16 * (j % 2) + i] |= (q >> 4) << (2 * (j / 2 % 4));
                }
            }
        }
    }
}

fn sources(files: &[&File]) -> Result<[u8; 32]> {
    if let [f] = files {
        return binding(f);
    }
    let mut h = Sha256::new();
    for f in files {
        h.update(binding(f)?)
    }
    Ok(h.finalize().into())
}
fn selected(files: &[&File]) -> Result<Vec<(usize, Entry)>> {
    let mut rows = Vec::new();
    for (i, f) in files.iter().enumerate() {
        for e in source::read(f)?.0 {
            if is_fast_dense_backbone_tensor(&e.name, &e.dims, GgmlType(e.ty)) {
                ensure(rows.len() < LIMIT as usize)?;
                rows.push((i, e));
            }
        }
    }
    ensure(!rows.is_empty())?;
    Ok(rows)
}

pub fn compile(input: &Path, output: &Path, p: DensePrecisionProfile) -> Result<[u8; 32]> {
    ensure(!output.exists())?;
    let first = gguf::Gguf::open(input)?;
    let shards = if first
        .header
        .get("split.count")
        .and_then(gguf::Value::as_u64)
        .unwrap_or(1)
        > 1
    {
        gguf::qwen4::Weights::open(input)?.files
    } else {
        vec![first]
    };
    let files: Vec<_> = shards.iter().map(|s| s.file()).collect();
    let sha = sources(&files)?;
    let rows = selected(&files)?;
    let tmp = tempfile::NamedTempFile::new_in(output.parent().unwrap_or(Path::new(".")))?;
    let mut w = BufWriter::with_capacity(1 << 20, tmp.as_file());
    let mut pos = align(PAGE as u64 + rows.len() as u64 * 256)?;
    w.seek(std::io::SeekFrom::Start(pos))?;
    let mut dir = Vec::new();
    for (i, mut e) in rows {
        let mut r = BufReader::with_capacity(1 << 20, files[i]);
        r.seek(std::io::SeekFrom::Start(e.offset))?;
        let src = e.ty;
        let (_, k, n) = GgmlType(src).info().unwrap();
        let len = (256 / k * n) as usize;
        e.ty = p.ty().0;
        e.offset = pos;
        let end = add(pos, e.bytes()?)?;
        let mut h = Sha256::new();
        let mut buf = [0; 1024];
        let mut out = [0; 210];
        let bytes = &mut out[..gguf::oxe2::Kind::of(p.ty()).unwrap().size()];
        for _ in 0..e.dims[0] / 256 * e.dims[1] {
            r.read_exact(&mut buf[..len])?;
            pack(&unpack(&buf[..len], src)?, p, bytes);
            h.update(&*bytes);
            w.write_all(bytes)?;
        }
        dir.extend(e.record(&h.finalize()));
        pos = align(end)?;
        w.write_all(&[0; PAGE][..(pos - end) as usize])?;
    }
    ensure(sources(&files)? == sha)?;
    w.rewind()?;
    let head = header(p.target(), &sha, Activity::default(), &dir);
    w.write_all(&head)?;
    w.write_all(&dir)?;
    w.flush()?;
    drop(w);
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(output)?;
    Ok(head[96..128].try_into()?)
}

/// # Safety
/// The source and cache inodes must remain immutable while mapped.
pub unsafe fn open(path: &Path, files: &[&File]) -> Result<(DensePrecisionProfile, Cache)> {
    let f = File::open(path)?;
    // SAFETY: the caller retains immutable files for the mapping lifetime.
    let map = unsafe { memmap2::Mmap::map(&f)? };
    let p = profile(name(map.get(4..32).ok_or("short header")?)?).ok_or("unknown dense profile")?;
    let (entries, used) = validate(&map, p.target(), &sources(files)?)?;
    let rows = selected(files)?;
    ensure(
        entries.len() == rows.len()
            && entries
                .iter()
                .zip(rows)
                .all(|(e, (_, s))| e.name == s.name && e.dims == s.dims && e.ty == p.ty().0),
    )?;
    Ok((p, Cache { map, entries, used }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn allowlist() {
        let ok = |name: &str| is_fast_dense_backbone_tensor(name, &[256, 8, 1, 1], GgmlType::Q8_0);
        for op in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_qkv_gate",
            "ssm_in",
            "ssm_out",
            "ffn_gate_shexp",
            "ffn_up_shexp",
            "ffn_down_shexp",
        ] {
            assert!(ok(&format!("blk.39.{op}.weight")));
        }
        for op in [
            "token_embd",
            "lm_head",
            "output",
            "per_layer_embd",
            "ple_key",
            "ffn_gate_inp",
            "ffn_gate_inp_shexp",
            "ffn_up_exps",
            "ssm_norm",
            "ssm_a",
            "hc_attn_down",
            "mtp.attn_q",
            "attn_q_norm",
        ] {
            assert!(!ok(&format!("blk.0.{op}.weight")));
        }
        for name in [
            "blk.40.attn_q.weight",
            "blk.0.attn_q.bias",
            "token_embd.weight",
            "output.weight",
            "lm_head.weight",
            "blk.01.attn_k.weight",
        ] {
            assert!(!ok(name));
        }
        for dims in [[256, 1, 1, 1], [255, 2, 1, 1], [256, 8, 2, 1]] {
            assert!(!is_fast_dense_backbone_tensor(
                "blk.0.attn_q.weight",
                &dims,
                GgmlType::F32
            ));
        }
    }
    #[test]
    fn source_formats_and_zero_blocks() {
        for (ty, word) in [
            (1, f16::from_f32(-0.25).to_le_bytes()),
            (30, bf16::from_f32(-0.25).to_le_bytes()),
        ] {
            assert_eq!(unpack(&word.repeat(256), ty).unwrap(), [-0.25; 256]);
        }
        assert_eq!(
            unpack(&0.5f32.to_le_bytes().repeat(256), 0).unwrap(),
            [0.5; 256]
        );
        assert!(unpack(&f32::NAN.to_le_bytes().repeat(256), 0).is_err());
        let mut q = [0; 34];
        q[..2].copy_from_slice(&f16::from_f32(-0.25).to_le_bytes());
        q[2..].fill(254);
        assert_eq!(unpack(&q.repeat(8), 8).unwrap(), [0.5; 256]);
        for p in [Q4K, Q6K] {
            let k = gguf::oxe2::Kind::of(p.ty()).unwrap();
            let mut out = vec![255; k.size()];
            pack(&[0.; 256], p, &mut out);
            assert_eq!(k.dequant_block(&out).unwrap(), [0.; 256]);
        }
    }
    #[test]
    fn gaussian_outliers() {
        for p in [Q4K, Q6K] {
            let mut seed = 127u32;
            let (mut xx, mut xy, mut yy, mut err) = (0., 0., 0., 0.);
            let kind = gguf::oxe2::Kind::of(p.ty()).unwrap();
            for _ in 0..256 {
                let x = std::array::from_fn(|_| {
                    let mut u = || {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        (seed as f64 + 1.) / 4294967297.
                    };
                    let z = (-2. * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
                    (z * if u() < 0.002 { 0.08 } else { 0.02 }) as f32
                });
                let mut b = vec![0; kind.size()];
                pack(&x, p, &mut b);
                let mut again = vec![255; kind.size()];
                pack(&x, p, &mut again);
                assert_eq!(b, again);
                for (a, v) in x.into_iter().zip(kind.dequant_block(&b).unwrap()) {
                    let (a, v) = (a as f64, v as f64);
                    xx += a * a;
                    xy += a * v;
                    yy += v * v;
                    err += (a - v) * (a - v);
                }
            }
            let cos = xy / (xx * yy).sqrt();
            let rmse = (err / 65536.).sqrt();
            eprintln!("{p:?} cosine={cos:.8} RMSE={rmse:.8}");
            let (min, max) = if p == Q4K {
                (0.995, 0.002)
            } else {
                (0.999, 0.0006)
            };
            assert!(cos > min && rmse < max);
        }
    }
    #[test]
    fn digest_and_source() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("input.gguf");
        let dst = dir.path().join("out.oxw");
        let mut v = b"GGUF".to_vec();
        v.extend(3u32.to_le_bytes());
        let name = b"blk.0.attn_q.weight";
        for n in [1, 0, name.len() as u64] {
            v.extend(n.to_le_bytes());
        }
        v.extend(name);
        v.extend(2u32.to_le_bytes());
        for n in [256u64, 8] {
            v.extend(n.to_le_bytes());
        }
        v.extend(8u32.to_le_bytes());
        v.extend([0; 8]);
        v.resize(v.len().next_multiple_of(32), 0);
        for _ in 0..64 {
            v.extend(f16::from_f32(0.01).to_le_bytes());
            v.extend(0..32u8);
        }
        std::fs::write(&src, &v).unwrap();
        compile(&src, &dst, Q4K).unwrap();
        assert!(compile(&src, &src, Q4K).is_err());
        assert_eq!(std::fs::read(&src).unwrap(), v);
        // SAFETY: the mapping drops before any mutation.
        let valid = || unsafe { open(&dst, &[&File::open(&src).unwrap()]) }.is_ok();
        assert!(valid());
        *v.last_mut().unwrap() ^= 1;
        std::fs::write(&src, &v).unwrap();
        assert!(!valid());
        *v.last_mut().unwrap() ^= 1;
        std::fs::write(&src, &v).unwrap();
        let mut data = std::fs::read(&dst).unwrap();
        data[2 * PAGE] ^= 1;
        std::fs::write(&dst, data).unwrap();
        assert!(!valid());
    }
}
