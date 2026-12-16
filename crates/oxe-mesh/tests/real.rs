use model::{mlx::Model, testkit};
use oxe_mesh::{
    codec::Codec,
    coordinator::Link,
    real::{Assignment, ModelMesh, ModelStage, CONTEXT},
    wire::{self, Network},
    Result,
};
use std::fs;

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn affine_transactions_and_isolation() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("oxe-mesh-affine-{}", std::process::id()));
    testkit::mlx_fixture(&dir, "qwen2", 4, true);
    let cfg = dir.join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(&cfg)?)?;
    config["max_position_embeddings"] = CONTEXT.into();
    fs::write(cfg, config.to_string())?;
    let full = Model::open(&dir)?;
    let driver = wire::endpoint(&Network::Local).await?;
    let worker = wire::endpoint(&Network::Local).await?;
    assert!(ModelStage::open(&dir, 0..0, false).is_err());
    assert!(ModelStage::open(&dir, 1..3, false).is_err());
    for codec in [Codec::Fp32Raw, Codec::Fp32ByteShuffleZstd] {
        let mut cache = full.cache(CONTEXT)?;
        let first = ModelStage::open(&dir, 0..1, false)?;
        let last = ModelStage::open(&dir, 1..2, false)?;
        assert_eq!(first.memory().kv_per_token * 2, full.kv_bytes());
        assert_eq!(first.memory().layer_weights, last.memory().layer_weights);
        assert_eq!(last.memory().weights, first.memory().weights + 64 * 4);
        let assignment = Assignment {
            addr: worker.addr(),
            layers: 1..2,
            fingerprint: last.fingerprint().into(),
        };
        let run = async {
            let mut m =
                ModelMesh::connect(&driver, first, vec![assignment], codec, Link::default())
                    .await?;
            let prompt = [7, 1, 5];
            let mut edge = m.edge_draft(&dir)?;
            edge.prefill(&prompt)?;
            let draft = edge.propose(3, 2, 3)?;
            edge.commit(3, &draft, 1)?;
            let next = edge.propose(4, 1, 2)?;
            edge.commit(4, &next, next.len())?;
            assert!(edge.propose(4, 1, 1).is_err());
            assert_eq!(edge.propose(7, 1, 0)?, [1]);
            assert_eq!(
                m.prefill_chunk(&prompt).await?,
                full.verify(&mut cache, &prompt)?
            );
            assert!(m.verify_burst(0, &[1]).await.is_err());
            assert!(m.verify_burst(3, &[64]).await.is_err());
            assert_eq!(
                m.verify_burst(3, &[2, 4, 6]).await?,
                full.verify(&mut cache, &[2, 4, 6])?
            );
            assert!(m.commit(4).await.is_err());
            assert!(m.verify_burst(3, &[2]).await.is_err());
            m.commit(1).await?;
            cache.rewind(4)?;
            m.verify_burst(4, &[0, 0]).await?;
            m.rollback().await?;
            assert_eq!(
                m.verify_burst(4, &[9]).await?,
                full.verify(&mut cache, &[9])?
            );
            m.commit(1).await?;
            m.rewind(0).await?;
            cache.rewind(0)?;
            assert_eq!(
                m.prefill_chunk(&[11]).await?,
                full.verify(&mut cache, &[11])?
            );
            m.cancel().await
        };
        let (a, b) = tokio::try_join!(run, last.serve(&worker, driver.id()))?;
        assert_eq!(a.kv_allocated, b.kv_allocated);
    }
    let first = ModelStage::open(&dir, 0..1, false)?;
    let last = ModelStage::open(&dir, 1..2, false)?;
    let wrong = Assignment {
        addr: worker.addr(),
        layers: 1..2,
        fingerprint: first.fingerprint().into(),
    };
    let (a, b) = tokio::join!(
        ModelMesh::connect(&driver, first, vec![wrong], Codec::Fp32Raw, Link::default()),
        last.serve(&worker, driver.id())
    );
    assert!(a.is_err() && b.is_err());
    drop(full);
    fs::remove_dir_all(dir)?;
    Ok(())
}
