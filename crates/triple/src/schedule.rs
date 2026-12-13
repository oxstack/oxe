//! Single-flight workers. No device or target buffer is shared between jobs.
use super::R;
use std::{
    sync::mpsc::{sync_channel, Receiver, SyncSender},
    thread::Scope,
    time::Instant,
};

pub struct Worker<I, O> {
    start: SyncSender<I>,
    finish: Receiver<R<(Instant, Instant, O)>>,
}

impl<I: Send, O: Send> Worker<I, O> {
    pub fn new<'s, 'e>(
        scope: &'s Scope<'s, 'e>,
        core: usize,
        mut job: impl FnMut(I) -> R<O> + Send + 's,
    ) -> Self
    where
        I: 's,
        O: 's,
    {
        let (start, rx) = sync_channel(0);
        let (tx, finish) = sync_channel(1);
        scope.spawn(move || {
            let pin = sched::pin_current_thread(core).map_err(|e| e.to_string());
            for input in rx {
                let begin = Instant::now();
                let result = pin
                    .clone()
                    .and_then(|_| job(input))
                    .map(|v| (begin, Instant::now(), v));
                let failed = result.is_err();
                if tx.send(result).is_err() || failed {
                    break;
                }
            }
        });
        Self { start, finish }
    }
    pub fn launch(&self, x: I) -> R<()> {
        self.start.send(x).map_err(|_| "worker stopped".into())
    }
    pub fn join(&self) -> R<(Instant, Instant, O)> {
        self.finish.recv().map_err(|_| "worker disconnected")?
    }
}

pub fn run(
    mask: u8,
    cpu: &mut impl FnMut(),
    npu: &Worker<(), ()>,
    gpu: &Worker<(), ()>,
) -> R<[f64; 5]> {
    let begin = Instant::now();
    let mut spans = Vec::with_capacity(3);
    let mut times = [0.; 5];
    for (bit, w) in [(2, npu), (4, gpu)] {
        if mask & bit != 0 {
            w.launch(())?
        }
    }
    if mask & 1 != 0 {
        let t = Instant::now();
        cpu();
        spans.push((t, Instant::now(), 1));
    }
    for (bit, w, i) in [(2, npu, 2), (4, gpu, 3)] {
        if mask & bit != 0 {
            let (a, b, ()) = w.join()?;
            spans.push((a, b, i));
        }
    }
    let mut first = begin;
    let mut last = Instant::now();
    times[0] = (last - begin).as_secs_f64() * 1e6;
    for (a, b, i) in spans {
        times[i] = (b - a).as_secs_f64() * 1e6;
        first = first.max(a);
        last = last.min(b);
    }
    if mask.count_ones() > 1 {
        times[4] = last.saturating_duration_since(first).as_secs_f64() * 1e6
    }
    Ok(times)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn worker_propagates_failure_and_joins() {
        let Some(&core) = sched::clamp_to_allowed(&(0..8).collect::<Vec<_>>())
            .0
            .first()
        else {
            return;
        };
        std::thread::scope(|s| {
            let w = Worker::new(s, core, |i| {
                if i == 0 {
                    Err("dispatch".into())
                } else {
                    Ok(i)
                }
            });
            w.launch(42).unwrap();
            assert_eq!(w.join().unwrap().2, 42);
            w.launch(0).unwrap();
            assert_eq!(w.join().unwrap_err(), "dispatch");
            assert!(w.launch(1).is_err());
        });
    }
}
