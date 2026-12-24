use oxe_mesh::{fleet::*, Result};
use std::time::{Duration, Instant};
use tokio::{
    io::AsyncWriteExt,
    net::{TcpListener, TcpStream},
};
const ID: BackendIdentity = BackendIdentity {
    backend: 1,
    kv_layout: 2,
    arithmetic: 3,
};
const TAG: Tag = Tag {
    session: 42,
    epoch: 7,
    identity: ID,
    fast_taint_pos: 100,
};
async fn pair(tag: Tag) -> Result<(Fleet<TcpStream>, Fleet<TcpStream>)> {
    let l = TcpListener::bind(("127.0.0.1", 0)).await?;
    let (a, (b, _)) = tokio::try_join!(TcpStream::connect(l.local_addr()?), l.accept())?;
    Ok((Fleet::tcp(a, TAG), Fleet::tcp(b, tag)))
}
fn draft() -> Frame {
    Frame::Draft(MeshDraftRequest {
        position: 100,
        suffix: vec![0, 1, u32::MAX],
        budget: 3,
    })
}
#[tokio::test]
async fn loopback() -> Result<()> {
    let (mut a, mut b) = pair(TAG).await?;
    let q = draft();
    let t = Frame::Tree(MeshDraftTree {
        nodes: vec![
            DraftNode {
                parent: 0,
                token: 44,
            },
            DraftNode {
                parent: 1,
                token: 10,
            },
            DraftNode {
                parent: 1,
                token: 99,
            },
        ],
    });
    let v = Frame::Feedback(MeshVerifyFeedback {
        accepted: 2,
        target_token: 92,
    });
    let mut samples = vec![];
    for _ in 0..101 {
        let start = Instant::now();
        a.send(&q).await?;
        assert_eq!(b.recv().await?, q);
        b.send(&t).await?;
        assert_eq!(a.recv().await?, t);
        a.send(&v).await?;
        assert_eq!(b.recv().await?, v);
        samples.push(start.elapsed());
    }
    samples.sort();
    eprintln!("draft/tree/feedback median {:?}", samples[50]);
    assert!(samples[50] < Duration::from_millis(1));
    a.send(&Frame::Cancel).await?;
    assert_eq!(b.recv().await?, Frame::Cancel);
    assert!(a.send(&q).await.is_err() && b.recv().await.is_err());
    Ok(())
}

async fn cfg(branch: Branch) -> Result<()> {
    let (mut a, mut b) = pair(TAG).await?;
    let data: Vec<u8> = (0..=255).cycle().take(524288).collect();
    let q = Frame::Split(MeshCfgSplitRequest {
        step: 7,
        branch,
        conditioning: 45,
        latent: data.clone(),
    });
    let r = Frame::Latent(MeshCfgLatentResponse {
        step: 7,
        branch,
        prediction: data,
    });
    let (_, received) = tokio::try_join!(a.send(&q), b.recv())?;
    assert_eq!(received, q);
    let (_, received) = tokio::try_join!(b.send(&r), a.recv())?;
    assert_eq!(received, r);
    Ok(())
}
#[tokio::test]
async fn parallel() -> Result<()> {
    tokio::try_join!(cfg(Branch::Conditional), cfg(Branch::Unconditional))?;
    Ok(())
}
#[tokio::test]
async fn reject_stale() -> Result<()> {
    for tag in [
        Tag { session: 1, ..TAG },
        Tag { epoch: 8, ..TAG },
        Tag {
            fast_taint_pos: 101,
            ..TAG
        },
        Tag {
            identity: BackendIdentity { kv_layout: 7, ..ID },
            ..TAG
        },
        Tag {
            identity: BackendIdentity { backend: 7, ..ID },
            ..TAG
        },
        Tag {
            identity: BackendIdentity {
                arithmetic: 7,
                ..ID
            },
            ..TAG
        },
    ] {
        let (mut a, mut b) = pair(tag).await?;
        a.send(&draft()).await?;
        assert!(b.recv().await.is_err());
        assert!(b.recv().await.is_err());
    }
    Ok(())
}
#[tokio::test]
async fn invalid_work() -> Result<()> {
    let (mut a, mut b) = pair(TAG).await?;
    a.send(&draft()).await?;
    b.recv().await?;
    assert!(b
        .send(&Frame::Tree(MeshDraftTree {
            nodes: vec![DraftNode {
                parent: 1,
                token: 1
            }]
        }))
        .await
        .is_err());
    assert!(a.recv().await.is_err());
    let (mut a, _b) = pair(TAG).await?;
    assert!(a
        .send(&Frame::Draft(MeshDraftRequest {
            position: 101,
            suffix: vec![1],
            budget: 1
        }))
        .await
        .is_err());
    let (mut a, mut b) = pair(TAG).await?;
    a.send(&Frame::Split(MeshCfgSplitRequest {
        branch: Branch::Conditional,
        step: 1,
        conditioning: 0,
        latent: vec![0; 4],
    }))
    .await?;
    b.recv().await?;
    assert!(b
        .send(&Frame::Latent(MeshCfgLatentResponse {
            branch: Branch::Unconditional,
            step: 1,
            prediction: vec![0; 4]
        }))
        .await
        .is_err());
    Ok(())
}
#[tokio::test(start_paused = true)]
async fn interrupted() -> Result<()> {
    for eof in [true, false] {
        let (mut tx, rx) = tokio::io::duplex(64);
        let mut b = Fleet::new(rx, TAG);
        tx.write_all(b"OXF1").await?;
        if eof {
            drop(tx);
            assert!(b.recv().await.is_err())
        } else {
            assert!(tokio::time::timeout(Duration::from_millis(1), b.recv())
                .await
                .is_err())
        }
        assert!(b.recv().await.is_err());
    }
    let (tx, _rx) = tokio::io::duplex(2);
    let mut a = Fleet::new(tx, TAG);
    assert!(
        tokio::time::timeout(Duration::from_millis(1), a.send(&draft()))
            .await
            .is_err()
    );
    assert!(a.send(&draft()).await.is_err());
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn malformed_headers_fail_before_body_allocation() -> Result<()> {
    for (kind, size) in [
        (0, 0),
        (1, u32::MAX),
        (2, 8 * 257),
        (3, 12),
        (4, 1 << 21),
        (6, 1),
    ] {
        let (mut tx, rx) = tokio::io::duplex(64);
        let mut b = Fleet::new(rx, TAG);
        let mut h = b"OXF1".to_vec();
        h.push(kind);
        h.extend(size.to_le_bytes());
        for x in [42u64, 7, 1, 2, 3, 100] {
            h.extend(x.to_le_bytes())
        }
        tx.write_all(&h).await?;
        let e = tokio::time::timeout(Duration::from_millis(1), b.recv())
            .await?
            .unwrap_err();
        assert_eq!(e.to_string(), "invalid fleet frame size");
    }
    Ok(())
}
