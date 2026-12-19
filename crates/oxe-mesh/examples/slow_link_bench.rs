//! Run with no arguments for offline loopback. --n0 or --relay-url URL enables discovery.
use oxe_mesh::{
    codec::{select, Codec, ALL},
    coordinator::{Lab, Link},
    stage::{winner, Stage, D, L, V},
    wire::Network,
    Result,
};
use serde_json::{json, Value};
use std::{hint::black_box, time::Instant};
use Codec::Fp32Raw;
const N: usize = 48;
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
fn same(x: &[f32], y: &[f32]) {
    assert!(x.iter().all(|v| v.is_finite()));
    assert!(x
        .iter()
        .map(|v| v.to_bits())
        .eq(y.iter().map(|v| v.to_bits())))
}
fn codecs() -> Result<Vec<Value>> {
    let mut table = vec![];
    let stage_ids: Vec<_> = (0..256).map(|i| ((i * 17 + i / 7) % V) as u8).collect();
    let acts = Stage::new(0..3)?.tokens(&stage_ids)?;
    for width in [2048, 4096, 8192] {
        let mut x = vec![];
        // Stack narrow residual streams with different offsets and per-channel gains.
        let mut state = 17u32;
        let gains: Vec<_> = (0..width)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                0.5 + state as f32 / u32::MAX as f32
            })
            .collect();
        for i in 0..16 {
            for (j, gain) in gains.iter().enumerate() {
                let row = (i + j / D * 31) % 256;
                x.push(acts[row * D + j % D] * gain);
            }
        }
        let mut samples = vec![];
        let mut rows = vec![];
        for codec in ALL {
            let mut times = vec![];
            let b = codec.encode(&x, width)?;
            let y = codec.decode(&b, x.len(), width)?;
            if codec.strict() {
                same(&x, &y)
            }
            for _ in 0..21 {
                let t = Instant::now();
                let bytes = black_box(codec.encode(&x, width)?);
                let enc = ms(t) * 1e3;
                let t = Instant::now();
                black_box(codec.decode(&bytes, x.len(), width)?);
                times.push((enc, ms(t) * 1e3))
            }
            times.sort_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
            let (enc, dec) = times[10];
            let raw = x.len() * 4;
            let saved = raw.saturating_sub(b.len());
            let dot = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| *x as f64 * *y as f64)
                    .sum::<f64>()
            };
            let cosine = dot(&x, &y) / (dot(&x, &x) * dot(&y, &y)).sqrt();
            let err = x
                .iter()
                .zip(&y)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            samples.push((codec, b.len(), enc + dec));
            rows.push(json!({"codec":codec,"bytes":b.len(),"ratio":raw as f64/b.len()as f64,"encode_us":enc,"decode_us":dec,"break_even_mbps":saved as f64*8./(enc+dec),"cosine":cosine,"max_abs":err}))
        }
        table.push(json!({"width":width,"rows":rows,"selected_50":select(x.len()*4,50.,&samples),"selected_500":select(x.len()*4,500.,&samples)}))
    }
    Ok(table)
}

async fn decode(
    lab: &mut Lab,
    link: Link,
    prompt: &[u8],
    reference: &[u8],
    gold: &[f32],
    k: usize,
    alpha: f64,
) -> Result<Value> {
    let mut mesh = lab.request(Fp32Raw, link).await?;
    mesh.prefill(prompt, 16).await?;
    let mut offset = 0;
    let mut widths = vec![];
    let (mut hits, mut trials) = (0, 0);
    let mut rng = 481u32;
    let t = Instant::now();
    while offset < N {
        let width = if k >= 98 { mesh.planner.width() } else { k };
        let width = if k == 98 {
            width
        } else {
            width.min(N - offset - 1)
        };
        widths.push(width);
        let burst = if k == 98 {
            mesh.adaptive(reference[offset]).await?
        } else {
            let mut draft = reference[offset + 1..offset + 1 + width].to_vec();
            // Draw only through first rejection, keeping the same trial stream across widths.
            for c in &mut draft {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                trials += 1;
                if rng as f64 / u32::MAX as f64 >= alpha {
                    *c = (*c + 1) % V as u8;
                    break;
                }
                hits += 1;
            }
            mesh.verify(reference[offset], &draft).await?
        };
        if k == 98 {
            hits += burst.accepted;
            trials += width.min(burst.accepted + 1);
        }
        let n = burst.emitted.len().min(N - offset);
        same(&burst.logits[..n * V], &gold[offset * V..(offset + n) * V]);
        assert_eq!(&burst.emitted[..n], &reference[offset + 1..offset + 1 + n]);
        offset += n;
    }
    let elapsed = ms(t);
    mesh.cancel().await?;
    Ok(
        json!({"k":match k{99=>"adaptive".into(),98=>"sam".into(),0=>"naive".into(),_=>k.to_string()},"alpha":alpha,"hits":hits,"trials":trials,"bursts":widths.len(),"widths":widths,"ms":elapsed,"tps":N as f64*1e3/elapsed}),
    )
}
#[tokio::main(worker_threads = 6)]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = match args.next().as_deref() {
        None => Network::Local,
        Some("--n0") => Network::N0,
        Some("--relay-url") => Network::Relay(args.next().ok_or("missing URL")?),
        _ => return Err("unknown option".into()),
    };
    let codecs = codecs()?;
    let prompt: Vec<u8> = (0..32).map(|i| i % 7).collect();
    let mut full = Stage::new(0..L)?;
    let mut reference = vec![winner(&full.tokens(&prompt)?[(prompt.len() - 1) * V..])];
    let mut gold = vec![];
    for i in 0..N {
        let y = full.tokens(&[reference[i]])?;
        reference.push(winner(&y));
        gold.extend(y);
    }
    let mut lab = Lab::new(2, &mode).await?;
    let mut profiles = vec![];
    for (rtt_ms, mbps) in [(0, 0), (5, 300), (15, 150), (40, 50)] {
        eprintln!("RTT {rtt_ms} ms");
        let link = Link {
            rtt: std::time::Duration::from_millis(rtt_ms),
            mbps,
        };
        let baseline = decode(&mut lab, link, &prompt, &reference, &gold, 0, 0.).await?;
        let mut rows = vec![];
        for alpha in [0.5, 0.75, 0.95] {
            for k in [4, 8, 16, 99] {
                let mut row = decode(&mut lab, link, &prompt, &reference, &gold, k, alpha).await?;
                row["speedup"] =
                    json!(baseline["ms"].as_f64().unwrap() / row["ms"].as_f64().unwrap());
                rows.push(row)
            }
        }
        let sam = decode(&mut lab, link, &prompt, &reference, &gold, 98, 0.).await?;
        profiles
            .push(json!({"rtt_ms":rtt_ms,"mbps":mbps,"baseline":baseline,"rows":rows,"sam":sam}));
    }
    let mut lab = Lab::new(3, &mode).await?;
    let ids: Vec<_> = (0..768).map(|i| (i % V) as u8).collect();
    let expected = Stage::new(0..L)?.tokens(&ids)?;
    let mut prefill = vec![];
    for chunk in [768, 64, 128, 256] {
        let mut times = vec![];
        for _ in 0..5 {
            let mut m = lab.request(Fp32Raw, Link::default()).await?;
            let t = Instant::now();
            let y = m.prefill(&ids, chunk).await?;
            times.push(ms(t));
            same(&y, &expected);
            m.cancel().await?;
        }
        times.sort_by(f64::total_cmp);
        prefill.push(json!({"chunk":chunk,"median_ms":times[2],"times_ms":times}))
    }
    let mut m = lab.request(Fp32Raw, Link::default()).await?;
    m.prefill(&prompt, 8).await?;
    let epoch = m.epoch;
    m.drop_last();
    let t = Instant::now();
    assert!(m.verify(reference[0], &reference[1..8]).await.is_err());
    let detection = ms(t);
    assert!(m.pos() == 0 && m.epoch == epoch + 1);
    assert_eq!(m.rollback_acks, 1);
    let mut next = lab.request(Fp32Raw, Link::default()).await?;
    next.prefill(&prompt, 8).await?;
    same(
        &next.verify(reference[0], &reference[1..8]).await?.logits,
        &gold[..8 * V],
    );
    next.cancel().await?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"transport":"iroh 1.7.0 tls-ring-ml-kem","layers":L,"width":D,"vocab":V,"profiles":profiles,"n":N,"tokens":reference,"prefill":prefill,"fault":{"rollback_acks":m.rollback_acks,"detected_ms":detection,"replay_exact":true,"epoch":epoch,"next":next.epoch-1},"codecs":codecs})
        )?
    );
    Ok(())
}
