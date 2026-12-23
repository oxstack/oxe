//! Pass the local images root for the complete suite, or ROOT MODEL SIZE INDEX MODE OUT
//! for one request. Modes use their native text arithmetic. See the experiment report
//! for the profile and compare subcommands and the conservative veto thresholds.
use image::RgbImage;
use image_flow::images::{self, Manifest};
use serde_json::{json, Value};
use std::process::Command;
use std::{path::Path, time::Instant};

const SUITE: [(&str, &str); 6] = [
    (
        "Photograph of a storefront, large crisp sign reading exactly \"MARKET 247\", striped awning, daylight",
        "MARKET247",
    ),
    (
        "Macro photograph of a white price label printed exactly \"38.95\" in black digits, fine ruled border",
        "38.95",
    ),
    (
        "Studio portrait of an adult holding both hands near the face, natural skin texture, soft light",
        "",
    ),
    (
        "Intricate glass railway station, thin steel lattice beams and parallel railings against a bright sky",
        "",
    ),
    (
        "Misty mountain lake at sunrise, smooth pastel sky gradients reflected in still water",
        "",
    ),
    (
        "Photograph of a shop door with a bright sign reading exactly \"OPEN 24\"",
        "OPEN24",
    ),
];
fn render(
    root: &Path,
    model: &str,
    n: u32,
    i: usize,
    mode: &str,
    out: &Path,
    operation: &str,
) -> Result<(), String> {
    let start = Instant::now();
    let m = Manifest::open(&root.join(model).join("manifest.json"))?;
    let body = json!({"model":model,"size":format!("{n}x{n}"),"prompt":SUITE[i].0,"seed":1729+i});
    let job = images::parse("application/json", body.to_string().as_bytes(), false)?;
    let need = job.required(&m, mode)?;
    let mem = std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
    let available = mem
        .lines()
        .find(|s| s.starts_with("MemAvailable:"))
        .and_then(|s| s.split_whitespace().nth(1)?.parse::<u64>().ok())
        .ok_or("missing memory information")?;
    if available.saturating_mul(1024).saturating_sub(2 << 30) < need {
        return Err(format!("insufficient RAM for {need} bytes plus reserve"));
    }
    if operation == "pair" {
        let (result, reference) = job.run_vae_pair(&m, mode)?;
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let path = dir.path().join("cpu.png");
        std::fs::write(&path, reference).map_err(|e| e.to_string())?;
        std::fs::write(
            out,
            images::first_png(&serde_json::to_vec(&result).unwrap())?,
        )
        .map_err(|e| e.to_string())?;
        let mut q = compare(&path, out, i)?;
        q["veto"] = json!(veto(&q, mode)?);
        println!("{q}");
        return if q["veto"] == true {
            Err("quality veto".into())
        } else {
            Ok(())
        };
    }
    let warm = operation == "warm";
    let cache = images::ImageStageCache::default();
    let cancel = Default::default();
    let surplus = cache.http_surplus(
        (available * 1024).saturating_sub(2 << 30).min(24 << 30),
        need,
    );
    let parse = start.elapsed().as_micros();
    let start = if warm {
        let cold = cache.run(&job, &m, mode, &cancel, surplus)?;
        eprintln!(
            "cold_us={} stats={}",
            start.elapsed().as_micros(),
            cold["oxe"]
        );
        drop(cold);
        Instant::now()
    } else {
        start
    };
    let result = if warm {
        cache.run(&job, &m, mode, &cancel, surplus)?
    } else {
        job.run(&m, mode, &cancel)?
    };
    let parse = if warm { 0 } else { parse };
    let total = start.elapsed().as_micros();
    println!(
        "{}",
        json!({"model":model,"n":n,"i":i,"mode":mode,"warm_requested":warm,"parse_us":parse,"total_us":total,"stats":result["oxe"]})
    );
    std::fs::write(
        out,
        images::first_png(&serde_json::to_vec(&result).unwrap())?,
    )
    .map_err(|e| e.to_string())
}
fn index(i: &str) -> Result<usize, String> {
    i.parse()
        .ok()
        .filter(|n: &usize| *n < SUITE.len())
        .ok_or("invalid stratum".into())
}
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    match &args[1..] {
        [root] => suite(Path::new(root), false).map_err(|e| e.to_string()),
        [cmd, root] if cmd == "--scoped" => suite(Path::new(root), true).map_err(|e| e.to_string()),
        [cmd, meta, log] if cmd == "profile" => {
            let m = serde_json::from_slice(&std::fs::read(meta).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            println!(
                "{}",
                timing(
                    &m,
                    &std::fs::read_to_string(log).map_err(|e| e.to_string())?
                )?
            );
            Ok(())
        }
        [cmd, a, b, i] if cmd == "compare" => {
            println!("{}", compare(Path::new(a), Path::new(b), index(i)?)?);
            Ok(())
        }
        [cmd, a, b, i, mode] if cmd == "gate" => {
            let mut q = compare(Path::new(a), Path::new(b), index(i)?)?;
            q["veto"] = json!(veto(&q, mode)?);
            println!("{q}");
            if q["veto"] == true {
                Err("quality veto".into())
            } else {
                Ok(())
            }
        }
        [cmd, root, model, n, i, mode, out] if matches!(cmd.as_str(), "warm" | "pair") => render(
            Path::new(root),
            model,
            n.parse().map_err(|_| "size")?,
            index(i)?,
            mode,
            Path::new(out),
            cmd,
        ),
        [root, model, n, i, mode, out] => render(
            Path::new(root),
            model,
            n.parse().map_err(|_| "size")?,
            index(i)?,
            mode,
            Path::new(out),
            "cold",
        ),
        _ => Err(concat!(
            "[--scoped] ROOT | [warm|pair] ROOT MODEL SIZE INDEX MODE OUT | ",
            "profile META LOG | compare REF PNG INDEX | gate REF PNG INDEX MODE"
        )
        .into()),
    }
}

fn luma(p: &image::Rgb<u8>) -> f64 {
    0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64
}
fn sobel(im: &RgbImage, x: u32, y: u32) -> f64 {
    let p = |i, j| luma(im.get_pixel(i, j));
    let a = p(x + 1, y + 1) - p(x - 1, y - 1);
    let b = p(x + 1, y - 1) - p(x - 1, y + 1);
    (a + b + 2. * (p(x + 1, y) - p(x - 1, y))).hypot(a - b + 2. * (p(x, y + 1) - p(x, y - 1)))
}
fn psnr(mse: f64) -> Value {
    if mse == 0. {
        json!("inf")
    } else {
        json!(10. * (65025. / mse).log10())
    }
}
fn quality(a: &RgbImage, b: &RgbImage) -> Result<Value, String> {
    let (w, h) = a.dimensions();
    if b.dimensions() != (w, h) || w == 0 || h == 0 || w % 64 != 0 || h % 64 != 0 {
        return Err("expected matched dimensions divisible by 64".into());
    }
    let (mut total, mut sum, mut worst, mut low, mut edge, mut preserved) =
        (0., 0., 0_f64, 1_f64, 0., 0.);
    for y in (0..h).step_by(64) {
        for x in (0..w).step_by(64) {
            let (mut err, mut u, mut v, mut uu, mut vv, mut uv) = (0., 0., 0., 0., 0., 0.);
            for j in y..y + 64 {
                for i in x..x + 64 {
                    let (p, q) = (a.get_pixel(i, j), b.get_pixel(i, j));
                    for c in 0..3 {
                        err += (p[c] as f64 - q[c] as f64).powi(2)
                    }
                    let (l, r) = (luma(p), luma(q));
                    u += l;
                    v += r;
                    uu += l * l;
                    vv += r * r;
                    uv += l * r;
                    if i > 0 && j > 0 && i + 1 < w && j + 1 < h {
                        let s = sobel(a, i, j);
                        edge += s;
                        preserved += s.min(sobel(b, i, j));
                    }
                }
            }
            u /= 4096.;
            v /= 4096.;
            let ssim = (2. * u * v + 6.5025) * (2. * (uv / 4096. - u * v) + 58.5225)
                / ((u * u + v * v + 6.5025) * ((uu + vv) / 4096. - u * u - v * v + 58.5225));
            sum += ssim;
            low = low.min(ssim);
            worst = worst.max(err);
            total += err;
        }
    }
    let pixels = w as f64 * h as f64;
    Ok(json!({
        "psnr":psnr(total/(pixels*3.)), "worst_psnr":psnr(worst/12288.),
        "ssim":sum*4096./pixels, "worst_ssim":low, "sobel":preserved/edge
    }))
}
fn ocr(path: &Path, expected: &str) -> Option<String> {
    if expected.is_empty() {
        return None;
    }
    let out = Command::new("tesseract")
        .arg(path)
        .args(["stdout", "--psm", "11"])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim_end().to_owned())
}
fn exact(text: &str, expected: &str) -> bool {
    text.lines().any(|line| {
        line.split_whitespace()
            .collect::<String>()
            .eq_ignore_ascii_case(expected)
    })
}
fn parity(a: Option<&str>, b: Option<&str>) -> bool {
    a.is_some_and(|s| !s.trim().is_empty()) && a == b
}
fn compare(a: &Path, b: &Path, i: usize) -> Result<Value, String> {
    let read = |path| {
        image::open(path)
            .map(|im| im.into_rgb8())
            .map_err(|e| e.to_string())
    };
    let mut q = quality(&read(a)?, &read(b)?)?;
    let expected = SUITE[i].1;
    let reference = ocr(a, expected);
    let candidate = ocr(b, expected);
    q["reference_ocr"] = json!(reference.as_deref().map(|s| exact(s, expected)));
    q["ocr"] = json!(candidate.as_deref().map(|s| exact(s, expected)));
    q["reference_text"] = json!(reference);
    q["candidate_text"] = json!(candidate);
    q["ocr_parity"] = json!(parity(reference.as_deref(), candidate.as_deref()));
    // Matching empty or equally garbled transcripts do not prove the target.
    // Keep transcript parity as a diagnostic only.
    q["veto"] = json!(
        q["worst_psnr"].as_f64().is_some_and(|v| v < 20.)
            || q["worst_ssim"].as_f64().is_some_and(|v| v < 0.80)
            || (matches!(i, 0 | 1 | 3) && q["sobel"].as_f64().is_none_or(|v| v < 0.80))
            || (!expected.is_empty() && (q["reference_ocr"] != true || q["ocr"] != true))
    );
    Ok(q)
}
fn veto(q: &Value, mode: &str) -> Result<bool, String> {
    let (mean, patch) = match mode {
        "fast" => (45., 40.),
        "turbo" => (35., 30.),
        "strict" => return Ok(q["psnr"] != "inf"),
        _ => return Err("unknown mode".into()),
    };
    let below = |v: &Value, min: f64| v != "inf" && v.as_f64().is_none_or(|x| x < min);
    Ok(q["veto"] != false || below(&q["psnr"], mean) || below(&q["worst_psnr"], patch))
}

// Profile lines are timestamped at receipt. Stage-cache VAE time measures
// loader construction and must be subtracted from the Ideogram interval.
fn timing(meta: &Value, log: &str) -> Result<Value, String> {
    let mut dit = None;
    let mut end = None;
    let mut encode = false;
    let mut device = false;
    let mut steps = vec![];
    let mut forwards = vec![];
    let (mut enc_hmx, mut enc_pack, mut enc_unpack) = (0., 0., 0.);
    let (mut hmx, mut attention, mut pack, mut unpack, mut vae, mut png) = (0., 0., 0., 0., 0., 0.);
    for line in log.lines() {
        let Some((time, msg)) = line.split_once(' ') else {
            continue;
        };
        let ms = time.parse::<f64>().map_err(|_| "timestamp")? * 1000.;
        if !ms.is_finite() {
            return Err("nonfinite timestamp".into());
        }
        if msg.starts_with("oxn: Hexagon") {
            device = true;
        }
        if msg.starts_with("image stage_cache encoder_") {
            if !msg.ends_with("hit=false") {
                return Err("cached conditioning".into());
            }
            encode = true;
        }
        if !encode {
            for word in msg.split_whitespace() {
                let Some((name, n)) = word.split_once('=') else {
                    continue;
                };
                let Ok(v) = n.parse::<f64>() else { continue };
                if !v.is_finite() {
                    return Err("nonfinite profile counter".into());
                }
                match name {
                    "hmx_us" => enc_hmx += v / 1000.,
                    "pack_copy_us" => enc_pack += v / 1000.,
                    "pack_s" => enc_pack += v * 1000.,
                    "unpack_us" => enc_unpack += v / 1000.,
                    _ => {}
                }
            }
            continue;
        }
        if msg.starts_with("image stage_cache dit_") {
            dit = Some(ms)
        }
        if msg.starts_with("image stage_cache vae_") {
            end = Some(ms)
        }
        if msg.starts_with("klein step ") {
            let duration = msg.split_whitespace().last().unwrap();
            let v = [("ms", 1.), ("µs", 0.001), ("ns", 0.000001), ("s", 1000.)]
                .into_iter()
                .find_map(|(suffix, factor)| {
                    Some(duration.strip_suffix(suffix)?.parse::<f64>().ok()? * factor)
                })
                .filter(|v| v.is_finite())
                .ok_or("step duration")?;
            steps.push(v);
        }
        let before = (hmx, attention, unpack);
        let mut forward = None;
        for word in msg.split_whitespace() {
            let Some((name, n)) = word.split_once('=') else {
                continue;
            };
            let Ok(v) = n.parse::<f64>() else { continue };
            if !v.is_finite() {
                return Err("nonfinite profile counter".into());
            }
            match name {
                "forward_us" => forward = Some(v / 1000.),
                "hmx_us" => hmx += v / 1000.,
                "attention_us" | "attention_proj_us" => attention += v / 1000.,
                "pack_copy_us" => pack += v / 1000.,
                "pack_s" => pack += v * 1000.,
                "unpack_us" => unpack += v / 1000.,
                "vae_us" if !msg.contains("stage_cache") => vae += v / 1000.,
                "png_us" => png += v / 1000.,
                _ => {}
            }
        }
        if let Some(ms) = forward {
            forwards.push(json!({
                "forward":ms, "hmx":hmx-before.0,
                "attention":attention-before.1,"unpack":unpack-before.2
            }));
        }
    }
    let get = |stage: &str| {
        meta["stats"]["stage_cache"]
            .as_array()?
            .iter()
            .find(|s| s["stage"] == stage)
            .and_then(|s| s["ms"].as_f64())
    };
    let total = meta["total_us"].as_f64().ok_or("total")? / 1000.;
    let count = meta["stats"]["steps"].as_u64().ok_or("steps")?;
    let denoise = if meta["model"] == "ideogram-46" {
        end.ok_or("VAE")? - dit.ok_or("DiT")? - get("vae").ok_or("VAE load")?
    } else {
        if steps.len() as u64 != count {
            return Err("missing step".into());
        }
        steps.iter().sum()
    };
    if count == 0 || denoise <= 0. || denoise >= total || vae <= 0. || png <= 0. {
        return Err("incomplete profile".into());
    }
    let non = total - denoise;
    Ok(json!({
        "total":total, "parse":meta["parse_us"].as_f64().ok_or("parse")?/1000.,
        "text":get("encoder").ok_or("encoder")?, "load":get("dit"),
        "denoise":denoise, "mean_step":denoise/count as f64, "steps":steps,"forwards":forwards,
        "device_opened":device, "encoder_hmx":enc_hmx, "encoder_pack":enc_pack,
        "encoder_unpack":enc_unpack, "hmx":hmx, "attention":attention,
        "pack":pack, "unpack":unpack, "vae":vae, "png":png,
        "non_denoiser":non, "under_2s":non<2000.,
        "max_speedup":total/non, "four_step_estimate":non+4.*denoise/count as f64
    }))
}

fn suite(root: &Path, scoped: bool) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{BufRead, BufReader, Read};
    use std::process::Stdio;
    let dir = tempfile::tempdir()?;
    for i in 0..SUITE.len() {
        for (model, n) in [
            ("flux2-klein", "512"),
            ("ideogram-46", "512"),
            ("flux2-klein", "1024"),
        ] {
            let reference = dir.path().join("fast.png");
            for mode in ["fast", "turbo"] {
                let out = dir.path().join(format!("{mode}.png"));
                let exe = std::env::current_exe()?;
                let mut command = if scoped {
                    let mut scope = Command::new("systemd-run");
                    scope
                        .args([
                            "--user",
                            "--scope",
                            "-p",
                            "MemorySwapMax=0",
                            "-p",
                            "MemoryMax=24G",
                        ])
                        .arg(exe);
                    scope
                } else {
                    Command::new(exe)
                };
                let mut child = command
                    .env("OXE_IMAGE_PROFILE", "1")
                    .arg(root)
                    .args([model, n, &i.to_string(), mode])
                    .arg(&out)
                    .stderr(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()?;
                let start = Instant::now();
                let mut log = String::new();
                for line in BufReader::new(child.stderr.take().unwrap()).lines() {
                    let line = line?;
                    log.push_str(&format!("{} {}\n", start.elapsed().as_secs_f64(), line));
                }
                let mut raw = String::new();
                child.stdout.take().unwrap().read_to_string(&mut raw)?;
                if !child.wait()?.success() {
                    return Err(log.into());
                }
                let mut meta: Value = serde_json::from_str(&raw)?;
                meta["ms"] = timing(&meta, &log)?;
                if mode == "turbo" {
                    meta["reference"] = json!("fast");
                    meta["quality"] = compare(&reference, &out, i)?
                }
                println!("{meta}");
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transcript_parity() {
        assert!(parity(Some("OPEN4"), Some("OPEN4")));
        assert!(!exact("OPEN4", "OPEN24"));
        assert!(!exact("3895", "38.95"));
        assert!(exact("OPEN 24", "OPEN24"));
        assert!(!parity(Some("OPEN4"), Some("OPEN5")));
        assert!(!parity(None, None));
        assert!(!parity(Some(""), Some("")));
        assert!(!parity(Some(" "), Some(" ")));
    }
    #[test]
    fn thresholds() {
        let mut q = json!({"psnr":45.0,"worst_psnr":40.0,"veto":false});
        assert!(!veto(&q, "fast").unwrap());
        q["worst_psnr"] = json!(39.9);
        assert!(veto(&q, "fast").unwrap());
        assert!(!veto(&q, "turbo").unwrap());
        q["veto"] = json!(true);
        assert!(veto(&q, "turbo").unwrap());
        assert!(veto(&q, "strict").unwrap());
        q["psnr"] = json!("inf");
        assert!(!veto(&q, "strict").unwrap());
    }
    #[test]
    fn overhead() {
        let meta = json!({"model":"ideogram-46","total_us":3000000,"parse_us":150,
          "stats":{"stage_cache":[{"stage":"encoder","ms":500},{"stage":"vae","ms":50}],"steps":4}});
        let log = "0.25 oxn_stream hmx_us=12000 pack_copy_us=45000 unpack_us=3000\n0.5 image stage_cache encoder_us=500000 hit=false\n0.6 image stage_cache dit_us=100000 hit=false\n2.65 image stage_cache vae_us=50000 hit=false\n2.9 image vae_us=250000\n3 image png_us=100000";
        let t = timing(&meta, log).unwrap();
        assert_eq!(t["non_denoiser"], 1000.);
        assert_eq!(t["mean_step"], 500.);
        assert_eq!(t["encoder_hmx"], 12.);
        assert_eq!(t["encoder_pack"], 45.);
        assert_eq!(t["encoder_unpack"], 3.);
        assert_eq!(t["hmx"], 0.);
        assert!(timing(&meta, &log.replace("false", "true")).is_err());
    }
    #[test]
    fn klein_counters() {
        let meta = json!({"model":"flux2-klein","total_us":3000000,"parse_us":150,
             "stats":{"stage_cache":[{"stage":"encoder","ms":500}],"steps":2}});
        let log = concat!(
            "0.5 image stage_cache encoder_us=500000 hit=false\n",
            "1 image hmx_us=500 unpack_us=300 attention_us=20 forward_us=500000\n",
            "1 klein step 0 500ms\n",
            "2 image hmx_us=250 unpack_us=120 attention_us=80 forward_us=1000000\n",
            "2 klein step 1 1s\n2.9 image vae_us=250000\n3 image png_us=100000"
        );
        let t = timing(&meta, log).unwrap();
        assert_eq!(t["denoise"], 1500.);
        assert_eq!(t["hmx"], 0.75);
        assert_eq!(t["forwards"][1]["hmx"], 0.25);
    }
    #[test]
    fn localized() {
        let a = RgbImage::new(128, 128);
        let mut b = a.clone();
        for y in 0..64 {
            for x in 0..64 {
                b.put_pixel(x, y, image::Rgb([255; 3]))
            }
        }
        let q = quality(&a, &b).unwrap();
        assert_eq!(q["worst_psnr"], 0.);
        assert!(q["psnr"].as_f64().unwrap() > 6.);
        assert!(q["worst_ssim"].as_f64().unwrap() < 0.001);
        assert!(q["ssim"].as_f64().unwrap() > 0.75);
        let same = quality(&b, &b).unwrap();
        assert_eq!(same["sobel"], 1.);
        assert_eq!(same["ssim"], 1.);
    }
}
