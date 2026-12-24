//! Two contiguous causal slots for DualPipe. Keep the first slot larger
//! when the trailing queries have longer histories. The device owner
//! validates physical staging sizes before accepting a proposed split.
#[derive(Debug, PartialEq)]
pub struct Slots {
    pub first: usize,
    pub second: usize,
}
pub fn plan(rows: usize, prefix: usize, dense: bool) -> Option<Slots> {
    if !(512..=4096).contains(&rows) {
        return None;
    }
    // Decay the fresh-prompt bias as cached history comes to dominate.
    let extra = (rows * rows / (rows.saturating_add(prefix))) / if dense { 8 } else { 16 };
    let first = (rows / 2 + extra) & !63;
    Some(Slots {
        first,
        second: rows - first,
    })
}
#[test]
fn causal_pipeline() {
    use std::time::Instant;
    assert_eq!(plan(511, 0, true), None);
    assert_eq!(plan(2048, usize::MAX, false).unwrap().first, 1024);
    let rows = 1024;
    const CHANNELS: usize = 256;
    let slots = plan(rows, 0, true).unwrap();
    let mut sequential: Vec<_> = (0..rows * CHANNELS)
        .map(|i| (i % 1024) as f32 / 1024.)
        .collect();
    let mut piped = sequential.clone();
    let attention = |x: &mut [f32], mut kv: f32| {
        for v in x {
            kv += *v * 0.0001;
            *v += kv * 0.001
        }
        kv
    };
    let ffn = |x: &mut [f32]| {
        for v in x {
            *v += v.tanh()
        }
    };
    let stage = |x: &mut [f32]| {
        for row in x.as_chunks_mut::<CHANNELS>().0 {
            let inv = (1e-6 + row.iter().map(|v| v * v).sum::<f32>() / CHANNELS as f32)
                .sqrt()
                .recip();
            for v in row {
                *v = (*v * inv * 32.).round().clamp(-127., 127.) / 32.
            }
        }
    };
    let start = Instant::now();
    let (a, b) = piped.split_at_mut(slots.first * CHANNELS);
    for layer in 0..4 {
        attention(&mut sequential, 0.);
        ffn(&mut sequential);
        stage(&mut sequential);
        let kv = attention(a, 0.);
        // Only the already-completed prefix of A may be staged for L+1.
        let (done, tail) = a.split_at_mut(256 * CHANNELS);
        ffn(done);
        let ready = std::sync::Barrier::new(3);
        std::thread::scope(|s| {
            let h = s.spawn(|| {
                ready.wait();
                let t = start.elapsed();
                ffn(tail);
                (t, start.elapsed())
            });
            let g = s.spawn(|| {
                ready.wait();
                let t = start.elapsed();
                attention(b, kv);
                (t, start.elapsed())
            });
            ready.wait();
            let t = start.elapsed();
            stage(done);
            let end = start.elapsed();
            eprintln!(
                "L{layer} FFN(A tail) {:?} attention(B) {:?} stage(A prefix) {t:?}..{end:?}",
                h.join().unwrap(),
                g.join().unwrap()
            );
        });
        ffn(b);
        stage(tail);
        stage(b);
    }
    assert!(piped
        .iter()
        .zip(sequential)
        .all(|(a, b)| a.to_bits() == b.to_bits()))
}
