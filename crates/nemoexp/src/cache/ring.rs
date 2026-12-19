//! A single outstanding layer, at most 80 experts x four physical tensors.
//! No SQPOLL. Submission happens on the caller before entering the mixer.
use super::{Expert, Span};
use io_uring::{opcode, types, IoUring};
use memmap2::MmapMut;
use std::{mem::ManuallyDrop, os::fd::AsRawFd, sync::Arc};

const PAGE: usize = 4096;
struct Region {
    span: Span,
    data: MmapMut,
    skip: usize,
}
pub(super) struct Reads(Vec<Region>);
impl Reads {
    pub(super) fn packed(span: Span, slot: Option<MmapMut>) -> Option<Self> {
        let data = match slot {
            Some(slot) => slot,
            None => MmapMut::map_anon(span.len).ok()?,
        };
        if data.len() != span.len || !span.len.is_multiple_of(PAGE) {
            return None;
        }
        Some(Self(vec![Region {
            span,
            data,
            skip: 0,
        }]))
    }
    pub(super) fn into_slot(mut self) -> MmapMut {
        self.0.pop().unwrap().data
    }
    pub(super) fn new(expert: &Expert) -> Option<Self> {
        let mut ranges: Vec<Span> = vec![];
        for (codes, scale) in &expert.0 {
            for span in std::iter::once(codes).chain(scale) {
                if let Some(last) = ranges.last_mut() {
                    if Arc::ptr_eq(&span.src, &last.src) && last.off + last.len as u64 == span.off {
                        last.len += span.len;
                        continue;
                    }
                }
                ranges.push(span.clone());
            }
        }
        let mut regions = vec![];
        for span in ranges {
            let skip = (span.off % PAGE as u64) as usize;
            let data = MmapMut::map_anon((skip + span.len).next_multiple_of(PAGE)).ok()?;
            regions.push(Region { span, data, skip })
        }
        Some(Self(regions))
    }
    pub(super) fn get(&self, span: &Span) -> crate::Result<&[u8]> {
        for r in &self.0 {
            if Arc::ptr_eq(&r.span.src, &span.src)
                && r.span.off <= span.off
                && span.off + span.len as u64 <= r.span.off + r.span.len as u64
            {
                let start = r.skip + (span.off - r.span.off) as usize;
                return Ok(&r.data[start..][..span.len]);
            }
        }
        Err("missing expert range".into())
    }
}
fn parts(len: usize, low: bool) -> usize {
    if !low {
        1
    } else if len >= 816 * PAGE {
        4
    } else if len >= 384 * PAGE {
        2
    } else {
        1
    }
}

pub(super) struct Flight {
    ring: IoUring,
    // Kernel may still be writing on unwind or a fatal enter error. Quarantine
    // this one bounded batch in that case and retire the ring permanently.
    reads: ManuallyDrop<Vec<Reads>>,
    remaining: usize,
}
impl Flight {
    #[cfg(test)]
    pub(super) fn start(slot: &mut Option<IoUring>, jobs: &[(usize, Expert)]) -> Option<Self> {
        slot.as_ref()?;
        let reads = jobs
            .iter()
            .map(|(_, e)| Reads::new(e))
            .collect::<Option<Vec<_>>>()?;
        Self::submit(slot, reads)
    }
    pub(super) fn submit(slot: &mut Option<IoUring>, mut reads: Vec<Reads>) -> Option<Self> {
        let low = reads.len() <= 2;
        let mut entries = vec![];
        for job in &mut reads {
            for r in &mut job.0 {
                let file = r.span.src.direct.as_ref().unwrap_or(&r.span.src.file);
                let n = parts(r.span.len, low);
                let step = r.span.len / PAGE / n * PAGE;
                let mut start = 0;
                let total = r.data.len();
                let ptr = r.data.as_mut_ptr();
                for i in 1..=n {
                    let end = if i == n { total } else { i * step };
                    let need = end.min(r.skip + r.span.len) - start;
                    let entry = opcode::Read::new(
                        types::Fd(file.as_raw_fd()),
                        ptr.wrapping_add(start),
                        u32::try_from(end - start).ok()?,
                    )
                    .offset(r.span.off - r.skip as u64 + start as u64)
                    .build()
                    .user_data(need as u64);
                    entries.push(entry);
                    start = end;
                }
            }
        }
        let mut ring = slot.take()?;
        // SAFETY: distinct page-aligned destinations in owned mappings. Keep
        // mappings and files alive and inaccessible until every CQE arrives.
        unsafe { ring.submission().push_multiple(&entries).ok()? };
        let flight = Self {
            ring,
            reads: ManuallyDrop::new(reads),
            remaining: entries.len(),
        };
        flight.ring.submit().ok()?;
        Some(flight)
    }
    pub(super) fn wait(mut self) -> Option<(IoUring, Option<Vec<Reads>>)> {
        let mut valid = true;
        while self.remaining > 0 {
            match self.ring.submit_and_wait(1) {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return None,
                Ok(_) => {}
            }
            for c in self.ring.completion() {
                valid &= i64::from(c.result()) >= c.user_data() as i64;
                self.remaining -= 1;
            }
        }
        let reads = ManuallyDrop::into_inner(self.reads);
        Some((self.ring, valid.then_some(reads)))
    }
}

#[test]
fn geometry() {
    for (pages, low, n) in [
        (816, true, 4),
        (408, true, 2),
        (816, false, 1),
        (384, true, 2),
        (24, true, 1),
    ] {
        assert_eq!(parts(pages * PAGE, low), n);
    }
}

#[test]
fn split_and_whole_read_identical() {
    use super::Source;
    let mut ring = IoUring::new(512).ok();
    if ring.is_none() {
        eprintln!("io_uring unavailable, skipping kernel test");
        return;
    }
    let file = tempfile::NamedTempFile::new().unwrap();
    let size = 816 * PAGE;
    let bytes: Vec<_> = (0..size * 3 + 37)
        .map(|i| (i.wrapping_mul(331) >> 6) as u8)
        .collect();
    std::fs::write(file.path(), &bytes).unwrap();
    let src = Source::open(file.path()).unwrap();
    for n in [1, 2, 3] {
        let jobs: Vec<_> = (0..n)
            .map(|i| {
                let span = Span::new(&src, (i * size) as u64, size).unwrap();
                (
                    i,
                    Expert([
                        (span.part(0, size / 2), None),
                        (span.part(size / 2, size / 2), None),
                    ]),
                )
            })
            .collect();
        let flight = Flight::start(&mut ring, &jobs).unwrap();
        assert_eq!(flight.remaining, if n <= 2 { 4 * n } else { n });
        let (returned, reads) = flight.wait().unwrap();
        ring = Some(returned);
        for (r, (_, e)) in reads.unwrap().iter().zip(&jobs) {
            for (span, _) in &e.0 {
                assert_eq!(r.get(span).unwrap(), span.read(false).unwrap());
            }
        }
    }
}

// One reader drives the SQ while the other two validate or pack completed
// experts. The consumer supplies the only slots, bounding both channels.
use super::StreamTask;
use std::sync::mpsc;
pub(super) struct Stream {
    tx: mpsc::Sender<StreamTask>,
    done: mpsc::Receiver<IoUring>,
}

impl Stream {
    pub(super) fn start(ring: IoUring, depth: usize, pool: Arc<rayon::ThreadPool>) -> Self {
        let (tx, rx) = mpsc::channel();
        let (ret, done) = mpsc::channel();
        pool.clone().spawn_fifo(move || {
            let mut pump = Pump::new(ring);
            if pump.run(rx, depth, &pool) {
                let _ = ret.send(pump.ring.take().unwrap());
            }
        });
        Self { tx, done }
    }
    pub(super) fn send(&self, task: StreamTask) {
        if let Err(e) = self.tx.send(task) {
            e.0.finish(false);
        }
    }
    pub(super) fn finish(self) -> Option<IoUring> {
        drop(self.tx);
        self.done.recv().ok()
    }
}

struct InFlight {
    task: StreamTask,
    left: usize,
    valid: bool,
}
#[cfg(test)]
pub(super) static COMPLETED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
const CHUNK: usize = 256 << 10;
pub(super) fn eligible(job: &super::Job) -> bool {
    let aligned = |s: &Span| {
        s.src.direct.is_some()
            && s.off.is_multiple_of(PAGE as u64)
            && s.len != 0
            && s.len.is_multiple_of(PAGE)
    };
    if let Some(span) = &job.packed {
        return aligned(span);
    }
    job.expert
        .0
        .iter()
        .all(|(codes, scale)| aligned(codes) && scale.as_ref().is_none_or(aligned))
}

fn chunks(task: &mut StreamTask, index: usize) -> Option<Vec<io_uring::squeue::Entry>> {
    let mut entries = Vec::new();
    let mut start = 0;
    let capacity = task.slot.len();
    let base = task.slot.as_mut_ptr();
    let mut add = |span: &Span| {
        let fd = types::Fd(span.src.direct.as_ref()?.as_raw_fd());
        if !span.off.is_multiple_of(PAGE as u64)
            || !span.len.is_multiple_of(PAGE)
            || span.len == 0
            || span.len > capacity - start
        {
            return None;
        }
        for offset in (0..span.len).step_by(CHUNK) {
            let size = CHUNK.min(span.len - offset);
            entries.push(
                opcode::Read::new(fd, base.wrapping_add(start + offset), size as u32)
                    .offset(span.off + offset as u64)
                    .build()
                    .user_data((index as u64) << 32 | size as u64),
            );
        }
        start += span.len;
        Some(())
    };
    if let Some(span) = &task.job.packed {
        add(span)?;
    } else {
        for (codes, scale) in &task.job.expert.0 {
            add(codes)?;
            if let Some(span) = scale {
                add(span)?;
            }
        }
    }
    Some(entries)
}

struct Pump {
    ring: Option<IoUring>,
    jobs: Vec<Option<InFlight>>,
    outstanding: usize,
}
impl Pump {
    fn new(ring: IoUring) -> Self {
        Self {
            ring: Some(ring),
            jobs: (0..super::STREAM_SLOTS).map(|_| None).collect(),
            outstanding: 0,
        }
    }
    fn run(
        &mut self,
        rx: mpsc::Receiver<StreamTask>,
        depth: usize,
        pool: &rayon::ThreadPool,
    ) -> bool {
        let ring = self.ring.as_mut().unwrap();
        let mut pending = std::collections::VecDeque::new();
        loop {
            while self.outstanding < depth {
                if let Some(entry) = pending.pop_front() {
                    // SAFETY: each SQE targets a disjoint aligned chunk. Its job
                    // owns the mapping and fd until all its CQEs have arrived.
                    unsafe {
                        ring.submission().push(&entry).unwrap();
                    }
                    self.outstanding += 1;
                    continue;
                }
                let mut task = if self.outstanding == 0 {
                    let Ok(task) = rx.recv() else {
                        return true;
                    };
                    task
                } else if let Ok(task) = rx.try_recv() {
                    task
                } else {
                    break;
                };
                let index = self.jobs.iter().position(Option::is_none).unwrap();
                if let Some(entries) = chunks(&mut task, index) {
                    self.jobs[index] = Some(InFlight {
                        task,
                        left: entries.len(),
                        valid: true,
                    });
                    pending.extend(entries);
                } else {
                    pool.spawn_fifo(move || task.finish(false));
                }
            }
            match ring.submit_and_wait(1) {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    self.drain();
                    for job in self.jobs.iter_mut().filter_map(Option::take) {
                        pool.spawn_fifo(move || job.task.finish(false));
                    }
                    for task in rx {
                        pool.spawn_fifo(move || task.finish(false));
                    }
                    return false;
                }
                Ok(_) => {}
            }
            for c in ring.completion() {
                self.outstanding -= 1;
                let slot = &mut self.jobs[(c.user_data() >> 32) as usize];
                let job = slot.as_mut().unwrap();
                job.valid &= c.result() == c.user_data() as u32 as i32;
                job.left -= 1;
                if job.left == 0 {
                    let job = slot.take().unwrap();
                    #[cfg(test)]
                    if job.valid {
                        COMPLETED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    pool.spawn_fifo(move || job.task.finish(job.valid));
                }
            }
        }
    }
    // No SQPOLL: entries still in the SQ cannot start without another enter.
    // Even if enter fails, ordinary (non-deferred) CQEs remain readable.
    fn drain(&mut self) {
        if self.outstanding == 0 {
            return;
        }
        let ring = self.ring.as_mut().unwrap();
        self.outstanding -= ring.submission().len();
        while self.outstanding > 0 {
            self.outstanding -= ring.completion().count();
            if self.outstanding > 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
}
impl Drop for Pump {
    fn drop(&mut self) {
        self.drain();
    }
}
