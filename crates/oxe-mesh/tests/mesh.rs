use oxe_mesh::{
    adaptive::{Planner, Sam, Wavefront},
    codec::{select, Codec, ALL},
    coordinator::{Lab, Link},
    stage::{winner, Stage, L, V},
    wire::{self, Network},
    Result,
};
use Codec::*;

fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!(x.is_finite());
        assert_eq!(x.to_bits(), y.to_bits())
    }
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parity() -> Result<()> {
    let mut rows = 0;
    let mut generated = 0;
    let prompt: Vec<_> = (0..37).map(|i| i % 9).collect();
    for stages in [2, 3] {
        let mut lab = Lab::new(stages, &Network::Local).await?;
        for codec in [Fp32Raw, Fp32ByteShuffleZstd, Fp32XorDeltaZstd] {
            let mut mesh = lab.request(codec, Link::default()).await?;
            let mut reference = Stage::new(0..L)?;
            let prefill = reference.tokens(&prompt)?;
            exact(&prefill, &mesh.prefill(&prompt, 7).await?);
            rows += prompt.len();
            let mut seed = winner(&prefill[prefill.len() - V..]);
            for k in 1..=16 {
                for accepted in [0, k / 2, k] {
                    let start = reference.pos();
                    let mut ids = vec![seed];
                    let mut gold = vec![];
                    for i in 0..=k {
                        let y = reference.tokens(&[ids[i]])?;
                        ids.push(winner(&y));
                        gold.extend(y)
                    }
                    let mut draft = ids[1..=k].to_vec();
                    if accepted < k {
                        draft[accepted] = (draft[accepted] + 1) % V as u8
                    }
                    let b = mesh.verify(seed, &draft).await?;
                    let n = accepted + 1;
                    assert_eq!(accepted, b.accepted);
                    assert_eq!(b.emitted, ids[1..=n]);
                    exact(&b.logits, &gold[..n * V]);
                    rows += n;
                    generated += n;
                    reference.rewind(start + n);
                    assert_eq!(mesh.pos(), reference.pos());
                    seed = ids[n];
                }
            }
            let epoch = mesh.epoch;
            mesh.cancel().await?;
            assert_eq!(mesh.epoch, epoch + 1);
            assert!(mesh.verify(seed, &[]).await.is_err());
        }
    }
    assert_eq!((rows, generated), (1710, 1488));
    Ok(())
}
#[tokio::test(flavor = "multi_thread")]
async fn lost_peer_and_replay() -> Result<()> {
    let mut lab = Lab::new(3, &Network::Local).await?;
    let mut m = lab.request(Fp32Raw, Link::default()).await?;
    let ids = [1, 2, 3, 4];
    let y = m.prefill(&ids, 2).await?;
    m.drop_last();
    assert!(m.verify(3, &[4, 5]).await.is_err());
    assert_eq!(m.pos(), 0);
    assert_eq!(m.rollback_acks, 1);
    let mut fresh = lab.request(Fp32Raw, Link::default()).await?;
    assert_eq!(fresh.epoch, m.epoch);
    exact(&y, &fresh.prefill(&ids, 1).await?);
    fresh.cancel().await?;
    Ok(())
}
#[tokio::test]
async fn reject_wrong_shard() -> Result<()> {
    let a = wire::endpoint(&Network::Local).await?;
    let b = wire::endpoint(&Network::Local).await?;
    let addr = [b.addr()];
    let (server, client) = tokio::join!(
        wire::serve(&b, a.id(), 2..6),
        oxe_mesh::coordinator::Mesh::connect(&a, &addr, Fp32Raw, Link::default(), 1, 1)
    );
    assert!(client.is_err() && server.is_err());
    Ok(())
}
#[test]
fn exact_special_values_and_caps() -> Result<()> {
    let x = [
        0.,
        -0.,
        f32::from_bits(0x7faabcde),
        f32::INFINITY,
        f32::from_bits(1),
        -123.,
    ];
    for c in ALL {
        let bytes = c.encode(&x, 2)?;
        assert!(c.decode(&bytes, usize::MAX, 1).is_err());
        assert!(c.decode(&bytes[..bytes.len() - 1], 6, 2).is_err());
        if c.strict() {
            let y = c.decode(&bytes, 6, 2)?;
            assert!(x
                .iter()
                .map(|v| v.to_bits())
                .eq(y.iter().map(|v| v.to_bits())))
        }
    }
    let samples = [(Fp32ByteShuffleZstd, 500, 40.), (Q8Block, 100, 1.)];
    assert_eq!(select(1000, 100., &samples), Fp32Raw);
    assert_eq!(select(1000, 99., &samples), Fp32ByteShuffleZstd);
    Ok(())
}
#[tokio::test]
async fn acceptance_and_epoch() {
    let mut p = Planner {
        rtt: 40.,
        stages: [0.1; 3],
        alpha: 0.99,
        draft: 0.1,
        mbps: 200.,
        bytes_per_row: 128,
    };
    let wide = p.width();
    for _ in 0..16 {
        p.observe(40., [0.1; 3], 0, 1, 0.1)
    }
    assert!(p.width() < wide);
    let mut sam = Sam::default();
    for c in [1, 2, 3, 4, 1, 2] {
        sam.push(c)
    }
    assert_eq!(sam.draft(2), [3, 4]);
    let mut w = Wavefront::default();
    w.start(1, 4, || vec![1]);
    assert!(w.take(2, 4).await.is_none());
    w.start(2, 4, || vec![2]);
    w.rollback();
    assert!(w.take(2, 4).await.is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn overlap_cancel_and_context_isolation() -> Result<()> {
    let mut lab = Lab::new(3, &Network::Local).await?;
    let mut wave = Wavefront::default();
    let mut mesh = lab
        .request(
            Fp32ByteShuffleZstd,
            Link {
                rtt: std::time::Duration::from_millis(5),
                mbps: 200,
            },
        )
        .await?;
    let prompt = [5, 6, 7, 5, 6];
    let y = mesh.prefill(&prompt, 2).await?;
    let seed = winner(&y[4 * V..]);
    let mut full = Stage::new(0..L)?;
    full.tokens(&prompt)?;
    let target = full.tokens(&[seed])?;
    let wrong = (winner(&target) + 1) % V as u8;
    wave.start(mesh.epoch, mesh.pos() + 2, move || {
        let mut sam = Sam::default();
        for c in prompt.into_iter().chain([seed, wrong]) {
            sam.push(c)
        }
        sam.draft(4)
    });
    let b = mesh.verify(seed, &[wrong]).await?;
    exact(&b.logits, &target);
    assert!(wave.take(mesh.epoch, mesh.pos()).await.is_none());
    wave.start(mesh.epoch, mesh.pos() + 1, || vec![1, 2]);
    mesh.cancel().await?;
    assert!(wave.take(mesh.epoch, 7).await.is_none());
    let mut new_mesh = lab.request(Fp32ByteShuffleZstd, Link::default()).await?;
    let mut fresh = Stage::new(0..L)?;
    let other = [8, 9, 10];
    exact(&fresh.tokens(&other)?, &new_mesh.prefill(&other, 1).await?);
    new_mesh.cancel().await?;
    Ok(())
}
