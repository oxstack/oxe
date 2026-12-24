//! Deterministic four-token OXVD02 device microbenchmark. No CPU fallback.
#[cfg(feature = "device")]
fn main() -> Result<(), String> {
    use oxn::vdraft_v2::*;
    use std::time::Instant;
    let mut payload = vec![0; VDRAFT_PAYLOAD_BYTES];
    let mut state = 123u32;
    for m in VDRAFT_MATRICES {
        for b in &mut payload[m.weights_off..m.scales_off] {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = ((state >> 24) as u8).clamp(0x11, 0xff) | 0x11;
        }
        for s in payload[m.scales_off..][..m.rows * m.cols / 16]
            .as_chunks_mut::<2>()
            .0
        {
            s.copy_from_slice(&0x2000u16.to_le_bytes());
        }
    }
    for n in payload[VDRAFT_PACKED_BYTES..].as_chunks_mut::<4>().0 {
        n.copy_from_slice(&1f32.to_le_bytes());
    }
    let pack = OxvdPack::from_payload_and_vocab(&payload, std::array::from_fn(|i| i as u32))?;
    let mut device = Doorbell::lease(pack.into(), VDRAFT_VOCAB)?;
    let mut times = Vec::new();
    let mut reference = [[0; 4]; 16];
    for i in 0..80 {
        let j = i % 16;
        let hidden: [f32; VDRAFT_H] =
            std::array::from_fn(|k| ((k * 31 + j) % 101) as f32 / 50. - 1.);
        device.arm(j as u32);
        let start = Instant::now();
        device.submit(&hidden);
        let tokens = device.finish().ok_or("draft failed")?;
        let elapsed = start.elapsed().as_micros();
        if i < 16 {
            reference[j] = tokens;
        } else {
            assert_eq!(tokens, reference[j]);
            times.push(elapsed);
        }
    }
    times.sort_unstable();
    println!(
        "median_us={} p95_us={} tokens={reference:?}",
        times[32], times[60]
    );
    Ok(())
}
#[cfg(not(feature = "device"))]
fn main() {
    panic!("requires --features device")
}
