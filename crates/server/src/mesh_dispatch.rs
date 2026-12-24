//! Optional synchronous mesh hooks. Call from a model worker, outside the
//! async HTTP executor. Each generation owns its ordered connections.
use oxe_mesh::{peer::*, Result};
use std::{env, time::Duration};
#[derive(Default)]
pub struct MeshDispatch {
    pub draft: Option<MeshDraftPeer>,
    pub cfg: Option<MeshCfgPeer>,
}
impl MeshDispatch {
    /// Serving requires separate consent to expose prompt tokens over OXF1.
    pub(crate) fn serving_draft() -> Option<Box<Self>> {
        if env::var("OXE_MESH_SERVE_DRAFT").as_deref() != Ok("1") {
            return None;
        }
        let peer = env::var("OXE_MESH_DRAFTER").ok()?.parse().ok()?;
        let secret = env::var("OXE_MESH_SECRET").ok()?;
        let draft = MeshDraftPeer::new(peer, secret.as_bytes(), Duration::from_millis(250)).ok()?;
        Some(Box::new(Self {
            draft: Some(draft),
            cfg: None,
        }))
    }

    /// Select a single candidate path. Only the local linear verifier commits it.
    pub(crate) fn block(
        &mut self,
        prefix: &[u32],
        anchor: u32,
        budget: usize,
        vocab: usize,
    ) -> Option<Vec<u32>> {
        if prefix.len() >= 4096 || budget == 0 {
            return None;
        }
        let mut suffix = prefix.to_vec();
        suffix.push(anchor);
        let hash = prefix_hash(&suffix);
        let q = DraftRequest {
            position: suffix.len() as u64,
            suffix,
            budget: budget.min(24) as u32,
        };
        let batch = match self.draft.as_mut()?.propose(&q, hash) {
            Ok(b) => b,
            Err(_) => {
                self.draft = None;
                return None;
            }
        };
        let mut block = vec![anchor];
        let mut parent = 0;
        for (i, node) in batch.nodes.iter().enumerate() {
            if node.parent == parent {
                if node.token as usize >= vocab {
                    self.draft = None;
                    return None;
                }
                block.push(node.token);
                parent = (i + 1) as u32;
            }
        }
        (block.len() > 1).then_some(block)
    }
    pub fn from_env() -> Result<Self> {
        let secret = env::var("OXE_MESH_SECRET").unwrap_or_default();
        let draft = env::var("OXE_MESH_DRAFTER")
            .ok()
            .map(|s| MeshDraftPeer::new(s.parse()?, secret.as_bytes(), Duration::from_millis(250)))
            .transpose()?;
        let cfg = env::var("OXE_MESH_CFG_PEER")
            .ok()
            .map(|s| MeshCfgPeer::new(s.parse()?, secret.as_bytes(), Duration::from_secs(10)))
            .transpose()?;
        Ok(Self { draft, cfg })
    }
    /// The same local backend can service both branches on a failed request.
    /// The remote thread only borrows the slab and the socket.
    pub fn parallel_cfg(
        &mut self,
        step: u32,
        id: u64,
        x: &TensorSlab,
        guidance: f32,
        local: impl FnMut(bool) -> TensorSlab,
    ) -> Result<(Vec<f32>, bool)> {
        let run = std::cell::RefCell::new(local);
        cfg(
            self.cfg.as_mut(),
            step,
            id,
            x,
            guidance,
            || run.borrow_mut()(true),
            || run.borrow_mut()(false),
        )
    }
    /// Greedy only. Never commit an unverified token or import remote KV.
    pub fn greedy(
        &mut self,
        q: &DraftRequest,
        hash: u64,
        mut target: impl FnMut() -> Result<u32>,
    ) -> Result<Vec<u32>> {
        let batch = self.draft.as_mut().and_then(|p| match p.propose(q, hash) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("mesh draft fallback: {e}");
                None
            }
        });
        let mut result = vec![];
        let mut parent = 0;
        loop {
            let winner = target()?;
            result.push(winner);
            let Some(next) = batch.as_ref().and_then(|b| {
                b.nodes
                    .iter()
                    .position(|n| n.parent == parent && n.token == winner)
            }) else {
                break;
            };
            parent = next as u32 + 1;
            if result.len() >= q.budget as usize {
                break;
            }
        }
        Ok(result)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use oxe_mesh::fleet::DraftNode;
    #[test]
    fn verified() -> Result<()> {
        struct WorkerModel;
        impl Worker for WorkerModel {
            fn draft(&mut self, _: &DraftRequest) -> Result<DraftBatch> {
                Ok(DraftBatch {
                    nodes: vec![
                        DraftNode {
                            parent: 0,
                            token: 4,
                        },
                        DraftNode {
                            parent: 1,
                            token: 7,
                        },
                    ],
                })
            }
        }
        let l = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = l.local_addr()?;
        let h = std::thread::spawn(move || {
            let _ = serve(l.accept().unwrap().0, b"test", &mut WorkerModel);
        });
        let mut dispatch = MeshDispatch {
            draft: Some(MeshDraftPeer::new(addr, b"test", Duration::from_secs(1))?),
            cfg: None,
        };
        let q = DraftRequest {
            suffix: vec![1],
            position: 1,
            budget: 2,
        };
        let hash = prefix_hash(&q.suffix);
        assert_eq!(dispatch.block(&[], 1, 2, 8), Some(vec![1, 4, 7]));
        let mut target = [4, 5].into_iter();
        assert_eq!(
            dispatch.greedy(&q, hash, || Ok(target.next().unwrap()))?,
            [4, 5]
        );
        assert_eq!(dispatch.greedy(&q, hash ^ 1, || Ok(8))?, [8]);
        dispatch.draft = None;
        h.join().unwrap();
        dispatch.draft = Some(MeshDraftPeer::new(addr, b"test", Duration::from_secs(1))?);
        assert_eq!(dispatch.greedy(&q, hash, || Ok(9))?, [9]);
        Ok(())
    }
}

struct ImageGuidance {
    peer: std::sync::Mutex<MeshDispatch>,
    config: image_flow::images::MeshCfg,
}

impl MeshDispatch {
    pub(crate) fn serving_cfg(
        config: image_flow::images::MeshCfg,
    ) -> Result<Box<dyn image_flow::ideogram46::Guidance>> {
        let addr = env::var("OXE_MESH_CFG_PEER")
            .map_err(|_| "configure OXE_MESH_CFG_PEER for mesh CFG")?
            .parse()?;
        let secret =
            env::var("OXE_MESH_SECRET").map_err(|_| "mesh CFG requires OXE_MESH_SECRET")?;
        let cfg = MeshCfgPeer::new(addr, secret.as_bytes(), Duration::from_secs(10))?;
        Ok(Box::new(ImageGuidance {
            peer: std::sync::Mutex::new(Self {
                draft: None,
                cfg: Some(cfg),
            }),
            config,
        }))
    }
}
impl image_flow::ideogram46::Guidance for ImageGuidance {
    fn combine(
        &self,
        step: u32,
        latent: &[f32],
        positive: &mut image_flow::ideogram46::Positive<'_>,
    ) -> std::result::Result<Vec<f32>, String> {
        use oxe_mesh::peer::prefill::cli::pack;
        let x = pack(Format::Bf16, latent.to_vec());
        // The negative conditioning lives on the worker. Abort instead of
        // silently substituting an unrelated local prompt after a disconnect.
        let mut dispatch = self.peer.lock().map_err(|_| "mesh CFG session stopped")?;
        try_cfg(
            dispatch.cfg.as_mut(),
            step,
            self.config.conditioning,
            &x,
            self.config.guidance,
            || Ok(pack(x.format, positive(&x.values().collect::<Vec<_>>())?)),
            || Err("mesh CFG worker unavailable or conditioning mismatch".into()),
        )
        .map(|(out, _)| out)
        .map_err(|e| e.to_string())
    }
}

#[test]
fn image_cfg_combines_and_aborts_on_disconnect() -> Result<()> {
    use image_flow::ideogram46::Guidance;
    struct Negative;
    impl Worker for Negative {
        fn negative(&mut self, step: u32, id: u64, x: TensorSlab) -> Result<TensorSlab> {
            if (step, id) != (0, 17) {
                return Err("unavailable step".into());
            }
            Ok(x)
        }
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let handle = std::thread::spawn(move || {
        let _ = serve(listener.accept().unwrap().0, b"test", &mut Negative);
    });
    let guidance = ImageGuidance {
        peer: std::sync::Mutex::new(MeshDispatch {
            draft: None,
            cfg: Some(MeshCfgPeer::new(addr, b"test", Duration::from_secs(1))?),
        }),
        config: image_flow::images::MeshCfg {
            conditioning: 17,
            guidance: 2.0,
        },
    };
    let positive = &mut |x: &[f32]| Ok(x.iter().map(|v| v + 1.).collect::<Vec<_>>());
    let z = [1., -1.];
    assert_eq!(guidance.combine(0, &z, positive)?, [3., 1.]);
    assert!(guidance.combine(1, &z, positive).is_err());
    drop(guidance);
    handle.join().unwrap();
    Ok(())
}
