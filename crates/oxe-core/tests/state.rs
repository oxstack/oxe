use oxe_core::{plan::PrefillIdentity, state::*, Mode};
const ID: PrefillIdentity = PrefillIdentity([1; 32]);
fn snap(n: u64) -> Snapshot {
    let root = |offset| Root {
        handle: n + offset,
        position: n,
    };
    Snapshot {
        kv_root: root(0),
        recurrent_root: root(10),
        auxiliary_root: root(20),
        rng_cursor: n * 4,
    }
}
fn limits(n: u64) -> PrefixLimits {
    PrefixLimits {
        common_prefix: n,
        ..Default::default()
    }
}
fn store() -> StateStore {
    StateStore::new(ID, snap(0), 32).unwrap()
}
fn push(s: &mut StateStore, n: u64) -> StateVersion {
    let t = s.stage(None, snap(n), None).unwrap();
    s.commit(t).unwrap()
}
#[test]
fn switches() {
    for start in 0..6 {
        let mut s = store();
        if start > 0 {
            push(&mut s, start);
        }
        for mode in [Mode::Fast, Mode::Turbo] {
            s.rewind(mode, limits(20)).unwrap();
            assert_eq!(s.head().position, start);
            let a = s.stage_decode(None, snap(start + 2)).unwrap();
            let b = s.stage(Some(a), snap(start + 5), Some(start + 4)).unwrap();
            assert_eq!(s.commit(b).unwrap().dirty_from, Some(start));
            let record = s.persist(limits(20)).unwrap();
            assert_eq!(
                StateStore::restore(ID, &record, 32)
                    .unwrap()
                    .head()
                    .snapshot(),
                snap(start)
            );
        }
        let t = s.stage(None, snap(20), None).unwrap();
        *s.caches() = Caches {
            repair: Some(1),
            planner: Some(2),
            draft_kv: Some(3),
        };
        assert_eq!(
            s.rewind(Mode::Strict, limits(20)).unwrap().snapshot(),
            snap(start)
        );
        assert_eq!(s.commit(t), Err(Error::Stale));
        assert_eq!(*s.caches(), Caches::default());
        assert_eq!(push(&mut s, 21).dirty_from, None);
    }
}
#[test]
fn prefix_property() {
    let mut s = store();
    for n in [2, 4, 6] {
        push(&mut s, n);
    }
    let values = [
        None,
        Some(0),
        Some(1),
        Some(2),
        Some(3),
        Some(4),
        Some(5),
        Some(6),
        Some(7),
    ];
    for n in 0..9 {
        for a in values {
            for b in values {
                for c in values {
                    let l = PrefixLimits {
                        common_prefix: n,
                        fast_taint_pos: a,
                        prefill_taint_pos: b,
                        first_incompatible_boundary: c,
                    };
                    let expected = (0..=6)
                        .rev()
                        .find(|&i| {
                            i % 2 == 0 && i <= n && [a, b, c].iter().all(|x| i <= x.unwrap_or(9))
                        })
                        .unwrap();
                    assert_eq!(
                        StateStore::restore(ID, &s.persist(l).unwrap(), 1)
                            .unwrap()
                            .head()
                            .snapshot(),
                        snap(expected)
                    );
                }
            }
        }
    }
}
#[test]
fn torn() {
    let mut s = store();
    push(&mut s, 2);
    let b = s.persist(limits(2)).unwrap();
    for i in 0..b.len() {
        assert!(StateStore::restore(ID, &b[..i], 2).is_err());
        let mut broken = b;
        broken[i] ^= 1;
        assert!(StateStore::restore(ID, &broken, 2).is_err());
    }
    assert!(StateStore::restore(PrefillIdentity([2; 32]), &b, 2).is_err());
    let mut bad = snap(4);
    bad.recurrent_root.position = 5;
    assert_eq!(s.stage(None, bad, None), Err(Error::Boundary));
}
#[test]
fn concurrent_rollback() {
    let mut s = store();
    let a = s.stage(None, snap(1), None).unwrap();
    let child = s.stage(Some(a), snap(2), None).unwrap();
    let b = s.stage(None, snap(3), None).unwrap();
    let owner = std::sync::Mutex::new(s);
    std::thread::scope(|scope| {
        for t in [a, b] {
            let owner = &owner;
            scope.spawn(move || owner.lock().unwrap().rollback(t).unwrap());
        }
    });
    let mut s = owner.into_inner().unwrap();
    for t in [child, a, b] {
        assert_eq!(s.commit(t), Err(Error::Stale));
    }
    assert_eq!(s.head().position, 0);
}
#[test]
fn taint_property() {
    for a in [None, Some(0), Some(1)] {
        for b in [None, Some(2), Some(3)] {
            for c in [None, Some(4), Some(5)] {
                let mut s = store();
                s.rewind(Mode::Fast, limits(0)).unwrap();
                let t = s.stage(None, snap(2), a).unwrap();
                let t = s.stage(Some(t), snap(4), b).unwrap();
                let t = s.stage(Some(t), snap(6), c).unwrap();
                assert_eq!(s.commit(t).unwrap().dirty_from, a.or(b).or(c));
                let expected = a.or(b).or(c).unwrap_or(6) / 2 * 2;
                assert_eq!(
                    s.rewind(Mode::Strict, limits(6)).unwrap().snapshot(),
                    snap(expected)
                );
            }
        }
    }
}
#[test]
fn selective_rollback_and_winner() {
    let mut s = store();
    let a = s.stage(None, snap(1), None).unwrap();
    let loser = s.stage(Some(a), snap(4), None).unwrap();
    let b = s.stage(Some(a), snap(2), None).unwrap();
    let child = s.stage(Some(loser), snap(5), None).unwrap();
    let winner = s.stage(Some(b), snap(3), None).unwrap();
    let extra = s.stage(Some(winner), snap(6), None).unwrap();
    s.rollback(loser).unwrap();
    assert_eq!(s.commit(child), Err(Error::Stale));
    assert_eq!(s.commit(winner).unwrap().snapshot(), snap(3));
    assert_eq!(s.commit(extra), Err(Error::Stale));
    for i in 0..=3 {
        assert_eq!(s.resolve(ID, limits(i)).unwrap().snapshot(), snap(i));
    }
}

#[test]
fn aborted_turn_frees_all_drafts_before_retry() {
    let mut state = StateStore::new(ID, snap(0), 4).unwrap();
    let initial = state.head();
    for failure in [Err(Error::Torn), Ok(snap(1))] {
        state.caches().draft_kv = Some(99);
        assert!(state
            .commit_decode_turn([Ok(snap(1)), Ok(snap(2)), failure])
            .is_err());
        assert_eq!(state.head(), initial);
        assert_eq!(*state.caches(), Caches::default());
        assert_eq!(state.resolve(ID, limits(3)), Some(initial));
    }
    let committed = state
        .commit_decode_turn([Ok(snap(4)), Ok(snap(5)), Ok(snap(6))])
        .unwrap();
    assert_eq!(committed.snapshot(), snap(6));
    assert_eq!(state.head(), committed);
    assert_eq!(state.resolve(ID, limits(3)), Some(initial));
    assert_eq!(state.resolve(ID, limits(5)).unwrap().snapshot(), snap(5));
}
