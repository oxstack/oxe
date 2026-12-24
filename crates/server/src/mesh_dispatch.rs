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
