use oxe_mesh::{fleet::DraftNode, peer::*, Result};
use std::{
    net::{SocketAddr, TcpListener},
    sync::{Arc, Barrier},
    thread,
    time::{Duration, Instant},
};
const SECRET: &[u8] = b"loopback fixture";
struct Fake(Option<Arc<Barrier>>);
impl Worker for Fake {
    fn draft(&mut self, q: &DraftRequest) -> Result<DraftBatch> {
        Ok(DraftBatch {
            nodes: (0..q.budget)
                .map(|parent| DraftNode {
                    parent,
                    token: q.suffix.last().unwrap() + 1 + parent,
                })
                .collect(),
        })
    }
    fn negative(&mut self, step: u32, id: u64, mut x: TensorSlab) -> Result<TensorSlab> {
        assert_eq!((step, id), (2, 55));
        if let Some(barrier) = self.0.take() {
            barrier.wait();
        }
        for word in &mut x.words {
            *word ^= 0x8000
        }
        Ok(x)
    }
}
fn start(mut worker: Fake) -> (SocketAddr, thread::JoinHandle<()>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    (
        l.local_addr().unwrap(),
        thread::spawn(move || {
            let _ = serve(l.accept().unwrap().0, SECRET, &mut worker);
        }),
    )
}
fn request() -> DraftRequest {
    DraftRequest {
        position: 32,
        suffix: (0..32).collect(),
        budget: 4,
    }
}
const TIME: Duration = Duration::from_secs(2);
#[test]
fn draft() -> Result<()> {
    let (addr, h) = start(Fake(None));
    let mut peer = MeshDraftPeer::new(addr, SECRET, TIME)?;
    let q = request();
    let hash = prefix_hash(&q.suffix);
    let b = peer.propose(&q, hash)?;
    assert_eq!(
        b.nodes.iter().map(|n| n.token).collect::<Vec<_>>(),
        [32, 33, 34, 35]
    );
    assert!(peer.propose(&q, hash ^ 1).is_err());
    let mut samples = Vec::new();
    for _ in 0..1000 {
        let t = Instant::now();
        peer.propose(&q, hash)?;
        samples.push(t.elapsed())
    }
    samples.sort();
    println!("draft p50 {:?} p95 {:?}", samples[500], samples[950]);
    drop(peer);
    h.join().unwrap();
    let mut down = MeshDraftPeer::new(addr, SECRET, TIME)?;
    assert!(down.propose(&q, hash).is_err());
    Ok(())
}
#[test]
fn auth() -> Result<()> {
    let (addr, h) = start(Fake(None));
    let mut p = MeshDraftPeer::new(addr, b"wrong", TIME)?;
    let q = request();
    assert!(p.propose(&q, prefix_hash(&q.suffix)).is_err());
    drop(p);
    h.join().unwrap();
    Ok(())
}
#[test]
fn parallel() -> Result<()> {
    for format in [Format::Fp16, Format::Bf16] {
        let sync = Arc::new(Barrier::new(2));
        let (addr, h) = start(Fake(Some(sync.clone())));
        let mut p = MeshCfgPeer::new(addr, SECRET, TIME)?;
        let x = TensorSlab {
            format,
            words: (0..1024).map(|i| 0x3800 + i).collect(),
        };
        let local = || Fake(None).negative(2, 55, x.clone()).unwrap();
        let (expected, _) = cfg(None, 2, 55, &x, 3.125, || x.clone(), local)?;
        let (y, used) = cfg(
            Some(&mut p),
            2,
            55,
            &x,
            3.125,
            || {
                sync.wait();
                x.clone()
            },
            || panic!(),
        )?;
        assert!(used);
        assert!(y
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let mut samples = Vec::new();
        for _ in 0..100 {
            let t = Instant::now();
            let (_, used) = cfg(Some(&mut p), 2, 55, &x, 3.125, || x.clone(), local)?;
            assert!(used);
            samples.push(t.elapsed());
        }
        samples.sort();
        println!("{format:?} cfg p50 {:?} p95 {:?}", samples[50], samples[95]);
        drop(p);
        h.join().unwrap();
        let mut down = MeshCfgPeer::new(addr, SECRET, TIME)?;
        let (fallback, used) = cfg(Some(&mut down), 2, 55, &x, 3.125, || x.clone(), local)?;
        assert!(!used);
        assert_eq!(fallback, expected);
    }
    Ok(())
}
#[test]
fn deadline() -> Result<()> {
    let l = TcpListener::bind("127.0.0.1:0")?;
    let mut peer = MeshCfgPeer::new(l.local_addr()?, SECRET, Duration::from_millis(20))?;
    let x = TensorSlab {
        format: Format::Fp16,
        words: vec![0],
    };
    let (_, used) = cfg(Some(&mut peer), 2, 55, &x, 1., || x.clone(), || x.clone())?;
    assert!(!used);
    Ok(())
}

#[test]
fn simulated_cfg_latency() -> Result<()> {
    struct Delayed;
    fn branch(x: TensorSlab) -> TensorSlab {
        thread::sleep(Duration::from_millis(20));
        x
    }
    impl Worker for Delayed {
        fn negative(&mut self, _: u32, _: u64, x: TensorSlab) -> Result<TensorSlab> {
            Ok(branch(x))
        }
    }
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let mut peer = MeshCfgPeer::new(listener.local_addr()?, SECRET, TIME)?;
    let worker = thread::spawn(move || {
        let _ = serve(listener.accept().unwrap().0, SECRET, &mut Delayed);
    });
    let x = TensorSlab {
        format: Format::Fp16,
        words: vec![0x3800; 8192],
    };
    let cond = TensorSlab {
        format: Format::Fp16,
        words: vec![0x3c00; 8192],
    };
    let mut samples = vec![];
    for _ in 0..5 {
        let start = Instant::now();
        let (serial, _) = cfg(
            None,
            0,
            1,
            &x,
            3.125,
            || branch(cond.clone()),
            || branch(x.clone()),
        )?;
        let split = Instant::now();
        let (parallel, used) = cfg(
            Some(&mut peer),
            0,
            1,
            &x,
            3.125,
            || branch(cond.clone()),
            || panic!(),
        )?;
        samples.push((split - start).as_secs_f64() / split.elapsed().as_secs_f64());
        assert!(used);
        assert!(serial
            .iter()
            .zip(parallel)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    samples.sort_by(f64::total_cmp);
    eprintln!("simulated CFG median {:.3}x", samples[2]);
    drop(peer);
    worker.join().unwrap();
    Ok(())
}
