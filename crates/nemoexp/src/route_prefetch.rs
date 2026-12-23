//! Two staging banks share the existing stream scratch budget. The router
//! can issue the first bank before the latent projection or mixer finishes.
//! Each completion owns its mapping until the consumer returns it.
use crate::{cache::STREAM_SLOTS, Result};
use memmap2::MmapMut;
use std::{
    sync::mpsc::{self, Receiver, SyncSender},
    time::Instant,
};

pub(crate) struct Lease {
    pub id: usize,
    pub slot: MmapMut,
    pub result: Result<Instant>,
}

pub(crate) struct Queue {
    pub tx: SyncSender<Lease>,
    pub rx: Receiver<Lease>,
    issued: Vec<usize>,
}
impl Default for Queue {
    fn default() -> Self {
        let (tx, rx) = mpsc::sync_channel(STREAM_SLOTS);
        Self {
            tx,
            rx,
            issued: Vec::new(),
        }
    }
}
impl Queue {
    pub fn plan(
        &mut self,
        ids: &[usize],
        budget: usize,
        resident: impl Fn(usize) -> bool,
        mut submit: impl FnMut(usize, SyncSender<Lease>) -> Result<()>,
    ) -> Result<()> {
        for &id in ids {
            if self.issued.len() >= budget / 2 {
                break;
            }
            if !self.issued.contains(&id) && !resident(id) {
                submit(id, self.tx.clone())?;
                self.issued.push(id);
            }
        }
        Ok(())
    }
    pub fn pending(&self) -> usize {
        self.issued.len()
    }
    pub fn matches(&self, cold: &[usize]) -> bool {
        self.issued.iter().all(|id| cold.contains(id))
    }
    pub fn start(&mut self, cold: &mut Vec<usize>) -> usize {
        let n = self.issued.len();
        cold.retain(|id| !self.issued.contains(id));
        self.issued.clear();
        n
    }
}
impl Drop for Queue {
    fn drop(&mut self) {
        // Cancellation before handoff must finish all storage jobs before
        // another layer is allowed to allocate staging credit.
        for _ in &self.issued {
            let _ = self.rx.recv();
        }
    }
}

#[test]
fn batches_and_cancel() {
    for m in 4..=32 {
        let ids: Vec<_> = (0..m * 10).map(|i| i % 11).collect();
        let mut q = Queue::default();
        let mut seen = Vec::new();
        for chunk in ids.chunks(10) {
            q.plan(
                chunk,
                16,
                |id| id < 3,
                |id, tx| {
                    seen.push(id);
                    tx.send(Lease {
                        id,
                        slot: MmapMut::map_anon(4096).unwrap(),
                        result: Ok(Instant::now()),
                    })
                    .unwrap();
                    Ok(())
                },
            )
            .unwrap();
        }
        assert_eq!(seen, (3..11).collect::<Vec<_>>());
        if m % 2 == 0 {
            let mut cold = seen;
            assert_eq!(q.start(&mut cold), 8);
            assert!(cold.is_empty());
            let pinned: Vec<_> = q.rx.try_iter().collect();
            assert_eq!(pinned.len(), 8);
            for (i, a) in pinned.iter().enumerate() {
                assert!(pinned[..i]
                    .iter()
                    .all(|b| b.slot.as_ptr() != a.slot.as_ptr()));
            }
        }
    }
}
