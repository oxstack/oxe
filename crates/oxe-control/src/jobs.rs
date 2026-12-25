//! Cooperative pulls. The caller owns transport, Range validation and durable storage.
//! No worker or timer is started by the registry. Broadcasts invalidate snapshots.
use serde::Serialize;
use std::{
    collections::VecDeque,
    io::{self, Read, Write},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex, OnceLock,
    },
    time::{Duration, Instant},
};
use tokio::sync::broadcast;

const LIMIT: usize = 32;
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Paused,
    Completed,
    Cancelled,
    Failed,
}
use JobState::*;

#[derive(Debug, Clone, Serialize)]
pub struct DownloadJob {
    pub id: u64,
    pub model: String,
    pub state: JobState,
    pub downloaded: u64,
    pub total: Option<u64>,
    pub bytes_per_second: u64,
    pub eta_seconds: Option<u64>,
    // A paused transport can still be unwinding a blocking read or write.
    #[serde(skip)]
    in_flight: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Catalog,
    Status,
    Jobs,
}

#[derive(Default)]
struct Registry {
    next: u64,
    last_progress: Option<Instant>,
    jobs: VecDeque<DownloadJob>,
}

impl Registry {
    fn progress_due(&mut self, now: Instant) -> bool {
        if self
            .last_progress
            .is_some_and(|last| now.duration_since(last) < Duration::from_millis(125))
        {
            return false;
        }
        self.last_progress = Some(now);
        true
    }
}

#[derive(Default)]
pub struct Jobs {
    registry: Mutex<Registry>,
    catalog_revision: AtomicU64,
    events: OnceLock<broadcast::Sender<Event>>,
}

impl Jobs {
    pub fn subscribe(&self) -> broadcast::Receiver<Event> {
        self.events
            .get_or_init(|| broadcast::channel(32).0)
            .subscribe()
    }
    pub fn subscriber_count(&self) -> usize {
        self.events
            .get()
            .map_or(0, broadcast::Sender::receiver_count)
    }
    pub fn catalog_revision(&self) -> u64 {
        self.catalog_revision.load(Ordering::Acquire)
    }
    pub fn notify(&self, event: Event) {
        // Advance even without subscribers so a replacement snapshot covers lost events.
        if event == Event::Catalog {
            self.catalog_revision.fetch_add(1, Ordering::Release);
        }
        if let Some(tx) = self.events.get().filter(|tx| tx.receiver_count() != 0) {
            let _ = tx.send(event);
        }
    }
    pub fn list(&self) -> Vec<DownloadJob> {
        self.registry.lock().unwrap().jobs.iter().cloned().collect()
    }
    pub fn enqueue(&self, model: &str, total: Option<u64>) -> Option<u64> {
        if model.is_empty() || model.len() > 256 {
            return None;
        }
        let mut r = self.registry.lock().unwrap();
        if r.jobs.len() == LIMIT {
            let i = r
                .jobs
                .iter()
                .position(|j| !j.in_flight && matches!(j.state, Completed | Cancelled | Failed))?;
            r.jobs.remove(i);
        }
        r.next = r.next.checked_add(1)?;
        let id = r.next;
        r.jobs.push_back(DownloadJob {
            id,
            model: model.into(),
            state: Queued,
            downloaded: 0,
            total,
            bytes_per_second: 0,
            eta_seconds: None,
            in_flight: false,
        });
        drop(r);
        self.notify(Event::Jobs);
        Some(id)
    }
    fn update(&self, id: u64, change: impl FnOnce(&mut DownloadJob) -> bool) -> bool {
        let mut r = self.registry.lock().unwrap();
        let Some(job) = r.jobs.iter_mut().find(|j| j.id == id) else {
            return false;
        };
        let before = job.state;
        if !change(job) {
            return false;
        }
        // Every Jobs event carries the whole registry. Coalesce byte updates
        // across concurrent pulls, but never delay a state transition.
        if before == job.state && job.state == Running && !r.progress_due(Instant::now()) {
            return true;
        }
        drop(r);
        self.notify(Event::Jobs);
        true
    }
    pub fn cancel(&self, id: u64) -> bool {
        self.stop(id, Cancelled)
    }
    pub fn pause(&self, id: u64) -> bool {
        self.stop(id, Paused)
    }
    fn stop(&self, id: u64, state: JobState) -> bool {
        self.update(id, |j| {
            if !matches!(j.state, Queued | Running | Paused) {
                return false;
            }
            j.state = state;
            j.bytes_per_second = 0;
            j.eta_seconds = None;
            true
        })
    }

    /// Pass an append-only partial file. Resume after the previous call returns,
    /// reopening the remote stream at the last successfully written byte.
    pub fn pull<R: Read>(
        &self,
        id: u64,
        open: impl FnOnce(u64) -> io::Result<R>,
        mut output: impl Write,
    ) -> io::Result<()> {
        let mut offset = 0;
        let mut total = None;
        if !self.update(id, |j| {
            if j.in_flight || !matches!(j.state, Queued | Paused | Failed) {
                return false;
            }
            offset = j.downloaded;
            total = j.total;
            j.in_flight = true;
            j.state = Running;
            true
        }) {
            return Err(io::Error::other("job unavailable"));
        }
        let start = Instant::now();
        let mut count = offset;
        let result = (|| {
            let mut input = open(offset)?;
            let mut buf = vec![0; 64 * 1024];
            loop {
                let n = input.read(&mut buf)?;
                if !self
                    .registry
                    .lock()
                    .unwrap()
                    .jobs
                    .iter()
                    .any(|j| j.id == id && j.state == Running)
                {
                    return Err(io::Error::other("job stopped"));
                }
                if n == 0 {
                    break;
                }
                count
                    .checked_add(n as u64)
                    .filter(|n| total.is_none_or(|t| *n <= t))
                    .ok_or_else(|| io::Error::other("oversized pull"))?;
                let mut pending = &buf[..n];
                while !pending.is_empty() {
                    match output.write(pending) {
                        Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                        Ok(written) => {
                            count += written as u64;
                            pending = &pending[written..];
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
                if !self.update(id, |j| {
                    j.downloaded = count;
                    if j.state != Running {
                        return false;
                    }
                    let rate = ((count - offset) as f64 / start.elapsed().as_secs_f64()) as u64;
                    j.bytes_per_second = rate;
                    j.eta_seconds = total
                        .filter(|_| rate > 0)
                        .map(|t| (t - count).div_ceil(rate));
                    true
                }) {
                    return Err(io::Error::other("job stopped"));
                }
            }
            if total.is_some_and(|t| count != t) {
                return Err(io::Error::other("short pull"));
            }
            output.flush()
        })();
        if !self.update(id, |j| {
            j.in_flight = false;
            j.downloaded = count;
            if j.state != Running {
                return false;
            }
            j.state = if result.is_ok() { Completed } else { Failed };
            j.bytes_per_second = 0;
            j.eta_seconds = None;
            true
        }) {
            return Err(io::Error::other("job stopped"));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lazy_bounded_and_cancellable() {
        let jobs = Jobs::default();
        for _ in 0..LIMIT {
            jobs.enqueue("x", None).unwrap();
        }
        assert!(jobs.enqueue("overflow", None).is_none());
        assert!(jobs.events.get().is_none());
        let mut rx = jobs.subscribe();
        assert!(jobs.cancel(1));
        assert_eq!(rx.try_recv().unwrap(), Event::Jobs);
        assert!(!jobs.cancel(1));
        drop(rx);
        assert!(jobs.enqueue("new", None).is_some());
        assert_eq!(jobs.events.get().unwrap().len(), 0);
    }
    #[test]
    fn progress_is_coalesced_but_transitions_are_immediate() {
        let jobs = Jobs::default();
        let mut events = jobs.subscribe();
        let id = jobs.enqueue("demo", None).unwrap();
        let next = |events: &mut broadcast::Receiver<Event>| {
            assert_eq!(events.try_recv().unwrap(), Event::Jobs);
            assert!(events.is_empty());
        };
        next(&mut events);
        // Advance the clock explicitly so even slow CI exercises a single burst.
        {
            let mut registry = jobs.registry.lock().unwrap();
            let start = Instant::now();
            assert!(registry.progress_due(start));
            assert!(!registry.progress_due(start + Duration::from_millis(124)));
            assert!(registry.progress_due(start + Duration::from_millis(125)));
        }
        jobs.pull(
            id,
            |_| {
                next(&mut events); // Running
                Ok(io::repeat(0).take(64 * 1024 * 64))
            },
            io::sink(),
        )
        .unwrap();
        next(&mut events); // Completed
        assert_eq!(jobs.list()[0].downloaded, 64 * 1024 * 64);
        let id = jobs.enqueue("second", Some(2)).unwrap();
        next(&mut events);
        assert!(jobs.pull(id, |_| Ok(&b"x"[..]), io::sink()).is_err());
        assert_eq!(events.len(), 2); // Running, Failed
        assert!(jobs
            .pull(
                id,
                |_| {
                    assert!(jobs.pause(id));
                    Ok(io::empty())
                },
                io::sink()
            )
            .is_err());
        assert!(jobs.cancel(id));
        assert_eq!(events.len(), 5); // Running, Paused, Cancelled
    }

    #[test]
    fn resume_and_cancel() {
        let jobs = Jobs::default();
        let id = jobs.enqueue("test", Some(4)).unwrap();
        let mut out = vec![];
        assert!(jobs.pull(id, |_| Ok(&b"ab"[..]), &mut out).is_err());
        assert_eq!(jobs.list()[0].state, Failed);
        jobs.pull(
            id,
            |offset| {
                assert_eq!(offset, 2);
                Ok(&b"cd"[..])
            },
            &mut out,
        )
        .unwrap();
        assert_eq!(out, b"abcd");
        assert_eq!(jobs.list()[0].state, Completed);
        let id = jobs.enqueue("next", None).unwrap();
        assert!(jobs
            .pull(
                id,
                |_| {
                    assert!(jobs.pause(id));
                    assert!(jobs.pull(id, |_| Ok(io::empty()), io::sink()).is_err());
                    Ok(io::empty())
                },
                io::sink()
            )
            .is_err());
        assert_eq!(jobs.list()[1].state, Paused);
        assert!(jobs
            .pull(
                id,
                |_| {
                    jobs.cancel(id);
                    Ok(&b"unused"[..])
                },
                &mut out
            )
            .is_err());
        assert_eq!(jobs.list()[1].state, Cancelled);
        assert_eq!(out, b"abcd");
    }
}
