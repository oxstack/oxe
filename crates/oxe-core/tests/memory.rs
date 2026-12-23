use oxe_core::memory::{EvictionPriority::*, MemoryDomain::*, *};
fn request(id: u64, bytes: u64) -> Request {
    Request {
        backing: BackingId(id),
        bytes,
        domain: HostRam,
        pool: PoolKind::Stages,
        priority: None,
    }
}
#[test]
fn ideogram_http_warm_miss() {
    // Model the +13.42 s repack regression in normalized units. Summing
    // mappings would evict the warm stage even though the physical peak fits.
    let mut b = MemoryBroker::new(100, 10);
    let warm = Request {
        priority: Some(WarmStageCacheLru),
        ..request(1, 30)
    };
    let model = request(2, 50);
    let original = b.admit(&[warm, model]).unwrap();
    let peak = [
        Request {
            domain: DmaBuf,
            ..model
        },
        Request {
            domain: GpuVram,
            ..model
        },
        request(3, 20),
    ];
    // Simulate subtracting cached bytes a second time from headroom.
    let legacy_charge = b.charged() + warm.bytes + peak[2].bytes;
    assert!(legacy_charge > 100 && legacy_charge - warm.bytes <= 100);
    assert!(b.eviction_plan(&peak).unwrap().is_empty());
    let leases = b.admit(&peak).unwrap();
    assert_eq!(b.charged(), 100);
    assert_eq!(b.effective_surplus(30), 0);
    assert_eq!(b.admit(&[request(4, 1)]), Err(Error::Capacity));
    assert_eq!(b.eviction_plan(&[request(4, 1)]).unwrap(), [original[0]]);
    // A distinct physical copy (new BackingId) charges separately and requires eviction.
    assert_eq!(b.admit(&[request(99, 50)]), Err(Error::Capacity));
    assert_eq!(b.charged(), 100);
    for id in [original[1], leases[0]] {
        b.retire_fence(id).unwrap();
        assert_eq!(b.charged(), 100);
    }
    b.retire_fence(leases[1]).unwrap();
    assert_eq!(b.charged(), 50);
    assert!(b.view(original[0]).is_some());
    assert!(b.retire_fence(leases[1]).is_err());
}
#[test]
fn lfu_slab_evicts_lower_hits_first() {
    let mut b = MemoryBroker::new(20, 6);
    let hot = b
        .admit(&[Request {
            priority: Some(ShrinkableLfuSlab),
            ..request(1, 10)
        }])
        .unwrap()[0];
    let cold = b
        .admit(&[Request {
            priority: Some(ShrinkableLfuSlab),
            ..request(2, 10)
        }])
        .unwrap()[0];
    b.touch(hot).unwrap();
    assert_eq!(b.eviction_plan(&[request(3, 10)]).unwrap(), [cold]);
    assert_eq!(b.eviction_plan(&[request(3, 20)]).unwrap(), [cold, hot]);
}
#[test]
fn eviction_order() {
    let mut b = MemoryBroker::new(60, 8);
    let mut ids = vec![];
    for (i, p) in [
        ShrinkableLfuSlab,
        KvHotRewind,
        WarmStageCacheLru,
        SpeculativePrefetch,
        IdleStaleCache,
        WarmStageCacheLru,
    ]
    .into_iter()
    .enumerate()
    {
        ids.push(
            b.admit(&[Request {
                priority: Some(p),
                ..request(i as u64, 10)
            }])
            .unwrap()[0],
        );
    }
    b.touch(ids[2]).unwrap();
    assert_eq!(
        b.eviction_plan(&[request(10, 60)]).unwrap(),
        [4, 3, 5, 2, 1, 0].map(|i| ids[i])
    );
    assert!(b.admit(&[request(10, 60)]).is_err());
}
#[test]
fn atomic_peak() {
    let mut b = MemoryBroker::new(u64::MAX, 4);
    for pair in [
        [request(0, u64::MAX), request(1, 1)],
        [request(1, 1), request(1, 2)],
    ] {
        assert!(b.admit(&pair).is_err());
        assert_eq!(b.charged(), 0);
    }
}
#[test]
fn stale_fence_and_pinned_alias() {
    let old = MemoryBroker::new(10, 2).admit(&[request(1, 10)]).unwrap()[0];
    let mut b = MemoryBroker::new(10, 4);
    let views = b
        .admit(&[
            Request {
                priority: Some(IdleStaleCache),
                ..request(1, 10)
            },
            request(1, 10),
        ])
        .unwrap();
    assert_eq!(b.retire_fence(old), Err(Error::UnknownLease));
    assert_eq!(b.effective_surplus(1), -1);
    assert_eq!(b.eviction_plan(&[request(2, 1)]), Err(Error::Capacity));
    b.retire_fence(views[1]).unwrap();
    assert_eq!(b.eviction_plan(&[request(2, 1)]).unwrap(), [views[0]]);
}
