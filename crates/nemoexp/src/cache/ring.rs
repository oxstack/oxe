//! A single outstanding layer, at most 80 experts x four physical tensors.
//! No SQPOLL. The registered issuer owns all ring operations.
use super::{Expert, Slot, Source, Span};
use io_uring::{opcode, types, IoUring};
use memmap2::MmapMut;
use std::{mem::ManuallyDrop, os::fd::AsRawFd, sync::Arc};

const PAGE: usize = 4096;
struct Region {
    span: Span,
    data: Slot,
    skip: usize,
}
pub(super) struct Reads(Vec<Region>);
impl Reads {
    pub(super) fn packed(span: Span, slot: Option<Slot>) -> Option<Self> {
        let data = match slot {
            Some(slot) => slot,
            None => Slot::Plain(super::slot_map(span.len).ok()?),
        };
        if data.len() != span.len
            || !span.len.is_multiple_of(PAGE)
            || !span.off.is_multiple_of(PAGE as u64)
        {
            return None;
        }
        Some(Self(vec![Region {
            span,
            data,
            skip: 0,
        }]))
    }
    pub(super) fn into_slot(mut self) -> Slot {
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
            let data = super::slot_map((skip + span.len).next_multiple_of(PAGE)).ok()?;
            regions.push(Region {
                span,
                data: Slot::Plain(data),
                skip,
            })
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
// Budget physical regions, since an unpacked expert can have four of them.
// Larger batches use the caller's reader pool without taking the ring.
fn split_limit(regions: usize, capacity: usize) -> Option<usize> {
    match capacity.min(128).checked_div(regions)? {
        0 => None,
        1 => Some(1),
        2 | 3 => Some(2),
        _ => Some(4),
    }
}

fn parts(len: usize, limit: usize) -> usize {
    let desired = if len >= 816 * PAGE {
        4
    } else if len >= 384 * PAGE {
        2
    } else {
        1
    };
    desired.min(limit)
}

#[derive(Default, Clone)]
struct Parts {
    pending: usize,
    failed: bool,
}

impl Parts {
    fn complete(&mut self, result: i32, need: u32) -> Option<bool> {
        self.failed |= i64::from(result) < i64::from(need);
        self.pending -= 1;
        (self.pending == 0).then_some(!self.failed)
    }
}

pub(super) struct Flight {
    ring: IoUring,
    // Kernel may still be writing on unwind or a fatal enter error. Quarantine
    // this one bounded batch in that case and retire the ring permanently.
    reads: ManuallyDrop<Vec<Reads>>,
    remaining: usize,
    parts: Vec<Parts>,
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
    pub(super) fn submit(slot: &mut Option<IoUring>, reads: Vec<Reads>) -> Option<Self> {
        Self::submit_with(slot, reads, &[], &[])
    }
    fn submit_with(
        slot: &mut Option<IoUring>,
        mut reads: Vec<Reads>,
        files: &[Arc<Source>],
        pool: &[Home],
    ) -> Option<Self> {
        let regions = reads.iter().map(|job| job.0.len()).sum();
        let sq = slot.as_mut()?.submission();
        let limit = split_limit(regions, sq.capacity() - sq.len())?;
        drop(sq);
        let mut entries = vec![];
        let mut counts = vec![Parts::default(); reads.len()];
        for (index, job) in reads.iter_mut().enumerate() {
            for r in &mut job.0 {
                let file = r.span.direct().unwrap_or(&r.span.src.file);
                let n = parts(r.span.len, limit);
                let step = r.span.len / PAGE / n * PAGE;
                let mut start = 0;
                let fixed = r
                    .span
                    .direct()
                    .and_then(|_| files.iter().position(|src| Arc::ptr_eq(src, &r.span.src)));
                let buffer = match &r.data {
                    Slot::Fixed(l) => pool.iter().position(|h| Arc::ptr_eq(h, &l.home)),
                    Slot::Plain(_) => None,
                };
                let total = r.data.len();
                let ptr = r.data.as_mut_ptr();
                for i in 1..=n {
                    let end = if i == n { total } else { i * step };
                    let need = end.min(r.skip + r.span.len) - start;
                    let dst = ptr.wrapping_add(start);
                    let len = u32::try_from(end - start).ok()?;
                    let off = r.span.off - r.skip as u64 + start as u64;
                    let fd = types::Fd(file.as_raw_fd());
                    let entry = match (fixed.map(|i| types::Fixed(i as u32)), buffer) {
                        (Some(f), Some(i)) => opcode::ReadFixed::new(f, dst, len, i as u16)
                            .offset(off)
                            .build(),
                        (None, Some(i)) => opcode::ReadFixed::new(fd, dst, len, i as u16)
                            .offset(off)
                            .build(),
                        (Some(f), None) => opcode::Read::new(f, dst, len).offset(off).build(),
                        (None, None) => opcode::Read::new(fd, dst, len).offset(off).build(),
                    };
                    // The requested byte count fits in the checked SQE length.
                    entries.push(entry.user_data((index as u64) << 32 | need as u64));
                    counts[index].pending += 1;
                    start = end;
                }
            }
        }
        let mut ring = slot.take()?;
        // SAFETY: distinct page-aligned destinations in owned mappings. Keep
        // mappings and files alive and inaccessible until every CQE for that expert arrives.
        unsafe { ring.submission().push_multiple(&entries).ok()? };
        let flight = Self {
            ring,
            reads: ManuallyDrop::new(reads),
            remaining: entries.len(),
            parts: counts,
        };
        flight.ring.submit().ok()?;
        Some(flight)
    }
    // Return ownership only after all split reads of all regions of this
    // expert have completed. Fatal enter errors quarantine unfinished mappings.
    fn wait_one(&mut self) -> Option<Reply> {
        while self.remaining != 0 {
            let next = self.ring.completion().next();
            if let Some(c) = next {
                self.remaining -= 1;
                let i = (c.user_data() >> 32) as usize;
                if let Some(ok) = self.parts[i].complete(c.result(), c.user_data() as u32) {
                    let data = Reads(std::mem::take(&mut self.reads[i].0));
                    return Some((i, ok.then_some(data)));
                }
            } else if let Err(e) = self.ring.submit_and_wait(1) {
                if e.kind() != std::io::ErrorKind::Interrupted {
                    return None;
                }
            }
        }
        None
    }

    fn release(self) -> Option<IoUring> {
        if self.remaining != 0 {
            return None;
        }
        drop(ManuallyDrop::into_inner(self.reads));
        Some(self.ring)
    }

    pub(super) fn wait(mut self) -> Option<(IoUring, Option<Vec<Reads>>)> {
        let mut out: Vec<_> = (0..self.reads.len()).map(|_| None).collect();
        while let Some((i, data)) = self.wait_one() {
            out[i] = data;
        }
        Some((self.release()?, out.into_iter().collect()))
    }
}

#[test]
fn geometry() {
    for (pages, n) in [(816, 4), (408, 2), (384, 2), (24, 1)] {
        assert_eq!(parts(pages * PAGE, 4), n);
    }
    for count in [1, 2, 3, 4, 8, 16, 32] {
        assert_eq!(split_limit(count, 512), Some(4));
        let limit = split_limit(count * 4, 512).unwrap();
        assert!(count * 4 * parts(816 * PAGE, limit) <= 128);
    }
    assert_eq!(split_limit(64, 512), Some(2));
    assert_eq!(split_limit(128, 512), Some(1));
    assert_eq!(split_limit(129, 512), None);
    assert_eq!(split_limit(9, 8), None);
}

#[test]
fn split_reads_match_source() {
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
    for n in [1, 2, 3, 4, 8, 16, 32] {
        let jobs: Vec<_> = (0..n)
            .map(|i| {
                let span = Span::new(&src, (i % 3 * size) as u64, size).unwrap();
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
        assert_eq!(flight.remaining, 4 * n);
        let (returned, reads) = flight.wait().unwrap();
        ring = Some(returned);
        for (r, (_, e)) in reads.unwrap().iter().zip(&jobs) {
            for (span, _) in &e.0 {
                assert_eq!(r.get(span).unwrap(), span.read(false).unwrap());
            }
        }
    }
}

use std::sync::{mpsc, Mutex};
pub(super) const SIZE: usize = 816 * PAGE;
const HUGE: usize = 2 << 20;

// The issuer keeps each home alive until the ring closes. Taking the mapping
// is the exclusive lease, including while an image lives in the LFU. Home
// identity also distinguishes registrations across phase changes.
type Home = Arc<Mutex<Option<(MmapMut, usize)>>>;
pub(crate) struct Lease {
    home: Home,
    mapping: Option<(MmapMut, usize)>,
    len: usize,
}
impl std::ops::Deref for Lease {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        let (m, b) = self.mapping.as_ref().unwrap();
        &m[*b..][..self.len]
    }
}
impl std::ops::DerefMut for Lease {
    fn deref_mut(&mut self) -> &mut [u8] {
        let (m, b) = self.mapping.as_mut().unwrap();
        &mut m[*b..][..self.len]
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        *self.home.lock().unwrap() = self.mapping.take();
    }
}

fn buffer_count(budget: usize, bytes: u64) -> usize {
    budget.min((bytes / SIZE as u64) as usize)
}
fn buffers(ring: &IoUring, budget: usize) -> Option<Vec<Home>> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: writable rlimit for the duration of the syscall.
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) } != 0 {
        return None;
    }
    let n = buffer_count(budget, limit.rlim_cur);
    if n == 0 {
        return None;
    }
    let mut pool = Vec::new();
    let mut iov = Vec::new();
    for _ in 0..n {
        let mut m = MmapMut::map_anon(SIZE + HUGE).ok()?;
        let base = m.as_ptr().align_offset(HUGE);
        // Only advise the complete huge page. Avoid faulting padding into RAM.
        let _ = m.advise_range(memmap2::Advice::HugePage, base, HUGE);
        iov.push(libc::iovec {
            iov_base: m.as_mut_ptr().wrapping_add(base).cast(),
            iov_len: SIZE,
        });
        pool.push(Arc::new(Mutex::new(Some((m, base)))));
    }
    #[cfg(test)]
    if FAIL_BUFFERS.get() {
        iov.clear();
    }
    // SAFETY: each range is contained in a distinct mapping held by the
    // issuer or its exclusive lease until ring teardown (including unwind).
    unsafe { ring.submitter().register_buffers(&iov) }.ok()?;
    Some(pool)
}

struct Issuer {
    // Field order matters: close the ring before dropping the homes.
    ring: Option<IoUring>,
    pool: Vec<Home>,
    files: Vec<Arc<Source>>,
    try_files: bool,
}
impl Drop for Issuer {
    fn drop(&mut self) {
        // Only an idle ring is ever stored here. Unpin synchronously on
        // normal shutdown so an immediate restart has its memlock allowance.
        if let Some(ring) = &self.ring {
            if !self.pool.is_empty() {
                let _ = ring.submitter().unregister_buffers();
            }
            if !self.files.is_empty() {
                let _ = ring.submitter().unregister_files();
            }
        }
    }
}
impl Issuer {
    fn new(budget: usize) -> Option<Self> {
        let ring = IoUring::builder()
            .setup_single_issuer()
            .setup_coop_taskrun()
            .build(512)
            .or_else(|_| IoUring::new(512))
            .ok()?;
        #[cfg(test)]
        eprintln!(
            "single issuer + coop taskrun: {}",
            ring.params().is_setup_single_issuer()
        );
        let pool = buffers(&ring, budget).unwrap_or_default();
        Some(Self {
            ring: Some(ring),
            pool,
            files: vec![],
            try_files: true,
        })
    }
    fn register(&mut self, reads: &[Reads]) {
        if !self.try_files {
            return;
        }
        let mut files = self.files.clone();
        for r in reads.iter().flat_map(|j| &j.0) {
            let src = &r.span.src;
            if files.len() < 128
                && r.span.direct().is_some()
                && !files.iter().any(|s| Arc::ptr_eq(s, src))
            {
                files.push(src.clone());
            }
        }
        if files.len() == self.files.len() {
            return;
        }
        let submitter = self.ring.as_ref().unwrap().submitter();
        if !self.files.is_empty() && submitter.unregister_files().is_err() {
            self.try_files = false;
            return;
        }
        let fds: Vec<_> = files
            .iter()
            .map(|s| s.direct.as_ref().unwrap().as_raw_fd())
            .collect();
        #[cfg(test)]
        let fds = if FAIL_FILES.get() { vec![-2] } else { fds };
        if submitter.register_files(&fds).is_ok() {
            #[cfg(test)]
            eprintln!("registered {} direct files", files.len());
            self.files = files
        } else {
            self.files.clear();
            self.try_files = false
        }
    }
    fn start(&mut self, mut reads: Vec<Reads>) -> Option<Flight> {
        self.ring.as_ref()?;
        self.register(&reads);
        for r in reads.iter_mut().flat_map(|j| &mut j.0) {
            let len = r.data.len();
            if len > SIZE || matches!(r.data, Slot::Fixed(_)) {
                continue;
            }
            for home in &self.pool {
                let mapping = home.lock().unwrap().take();
                if mapping.is_some() {
                    r.data = Slot::Fixed(Lease {
                        home: home.clone(),
                        mapping,
                        len,
                    });
                    break;
                }
            }
        }
        Flight::submit_with(&mut self.ring, reads, &self.files, &self.pool)
    }
    #[cfg(test)]
    fn read(&mut self, reads: Vec<Reads>) -> Option<Vec<Reads>> {
        let (ring, data) = self.start(reads)?.wait()?;
        self.ring = Some(ring);
        data
    }
}

pub(super) type Reply = (usize, Option<Reads>);
type Request = (Vec<Reads>, mpsc::Sender<Reply>);
pub(super) enum Batch {
    Ordinary(Box<Flight>),
    Registered(mpsc::Receiver<Reply>),
}
impl Batch {
    pub(super) fn wait_one(&mut self) -> Option<Reply> {
        match self {
            Self::Ordinary(f) => f.wait_one(),
            Self::Registered(rx) => rx.recv().ok(),
        }
    }
    pub(super) fn release(self) -> Option<IoUring> {
        match self {
            Self::Ordinary(f) => f.release(),
            Self::Registered(_) => None,
        }
    }
}
pub(super) struct RegisteredReader {
    tx: Option<mpsc::SyncSender<Request>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub(super) slots: usize,
}
impl RegisteredReader {
    pub(super) fn new(budget: usize) -> Option<Self> {
        let (tx, rx) = mpsc::sync_channel::<Request>(1);
        let (ready, start) = mpsc::channel();
        #[cfg(test)]
        let fail_buffers = FAIL_BUFFERS.get();
        let thread = std::thread::Builder::new()
            .name("nano-issuer".into())
            .spawn(move || {
                #[cfg(test)]
                FAIL_BUFFERS.set(fail_buffers);
                let Some(mut issuer) = Issuer::new(budget) else {
                    return;
                };
                if ready.send(issuer.pool.len()).is_err() {
                    return;
                }
                for (reads, reply) in rx {
                    if let Some(mut flight) = issuer.start(reads) {
                        // Drain even if the caller cancels and drops the channel.
                        while let Some(done) = flight.wait_one() {
                            let _ = reply.send(done);
                        }
                        issuer.ring = flight.release();
                    }
                    if issuer.ring.is_none() {
                        break;
                    }
                }
            })
            .ok()?;
        let mut reader = Self {
            tx: Some(tx),
            thread: Some(thread),
            slots: 0,
        };
        reader.slots = start.recv().ok()?;
        Some(reader)
    }
    pub(super) fn stream(&self, reads: Vec<Reads>) -> Option<mpsc::Receiver<Reply>> {
        let (tx, rx) = mpsc::channel();
        self.tx.as_ref()?.send((reads, tx)).ok()?;
        Some(rx)
    }
    #[cfg(test)]
    fn submit(&self, reads: Vec<Reads>) -> Option<Collector> {
        Some(Collector(reads.len(), self.stream(reads)?))
    }
}
#[cfg(test)]
struct Collector(usize, mpsc::Receiver<Reply>);
#[cfg(test)]
impl Collector {
    fn recv(self) -> Result<Option<Vec<Reads>>, mpsc::RecvError> {
        let mut out: Vec<_> = (0..self.0).map(|_| None).collect();
        for _ in 0..self.0 {
            let (i, data) = self.1.recv()?;
            out[i] = data;
        }
        Ok(out.into_iter().collect())
    }
}
impl Drop for RegisteredReader {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
thread_local! {
    static FAIL_BUFFERS:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
    static FAIL_FILES:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn fixture(n: usize) -> (tempfile::NamedTempFile, Arc<Source>) {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        for i in 0..n {
            file.write_all(&vec![i as u8 + 1; SIZE]).unwrap();
        }
        file.as_file().sync_data().unwrap();
        let src = Source::open(file.path()).unwrap();
        (file, src)
    }
    fn packed(src: &Arc<Source>, i: usize) -> Reads {
        Reads::packed(Span::new(src, (i * SIZE) as u64, SIZE).unwrap(), None).unwrap()
    }
    #[test]
    fn limits_and_registration_errors() {
        assert_eq!(buffer_count(8, SIZE as u64 - 1), 0);
        assert_eq!(buffer_count(8, 8 << 20), 2);
        assert_eq!(buffer_count(4, u64::MAX), 4);
        let (_file, src) = fixture(1);
        for (files, buffers) in [(true, false), (false, true), (true, true)] {
            FAIL_FILES.set(files);
            FAIL_BUFFERS.set(buffers);
            let Some(mut issuer) = Issuer::new(1) else {
                return;
            };
            let reads = issuer.read(vec![packed(&src, 0)]).unwrap();
            if files {
                assert!(issuer.files.is_empty())
            }
            if buffers {
                assert!(issuer.pool.is_empty())
            }
            assert!(reads[0].0[0].data.iter().all(|&x| x == 1));
        }
    }

    #[test]
    fn auto_registration_failure_streams_ordinary_buffers() {
        if IoUring::new(512).is_err() {
            return;
        }
        let (_file, src) = fixture(3);
        FAIL_BUFFERS.set(true);
        let reader = RegisteredReader::new(3).unwrap();
        FAIL_BUFFERS.set(false);
        assert_eq!(reader.slots, 0);
        let mut batch = Batch::Registered(
            reader
                .stream((0..3).map(|i| packed(&src, i)).collect())
                .unwrap(),
        );
        let mut seen = [false; 3];
        while let Some((i, data)) = batch.wait_one() {
            assert!(!std::mem::replace(&mut seen[i], true));
            let slot = data.unwrap().into_slot();
            assert!(matches!(slot, Slot::Plain(_)));
            assert!(slot.iter().all(|&v| v == i as u8 + 1));
        }
        assert_eq!(seen, [true; 3]);
    }

    #[test]
    fn admission_and_checkpoint_scratch() {
        let Some(reader) = RegisteredReader::new(1) else {
            return;
        };
        let (_file, src) = fixture(2);
        let mut ring = IoUring::new(512).ok();
        let (_, baseline) = Flight::submit(&mut ring, vec![packed(&src, 0)])
            .unwrap()
            .wait()
            .unwrap();
        let ordinary = baseline.unwrap().pop().unwrap().into_slot();
        let fetch = |r| {
            reader
                .submit(vec![r])
                .unwrap()
                .recv()
                .unwrap()
                .unwrap()
                .pop()
                .unwrap()
        };
        let slot = fetch(packed(&src, 0)).into_slot();
        let ptr = slot.as_ptr();
        let mut cache = super::super::Cache::new(crate::NANO, 1).unwrap();
        cache
            .admit_image(0, super::super::Image::Slot(slot))
            .unwrap();
        let (up, down) = cache.weights(0, 0);
        assert_eq!(up.as_ptr(), ptr);
        assert_eq!(up, &ordinary[..SIZE / 2]);
        assert_eq!(down, &ordinary[SIZE / 2..]);
        drop(cache);
        let a = Span::new(&src, 11, 4096).unwrap();
        let b = Span::new(&src, SIZE as u64 + 7, 8192).unwrap();
        let expert = Expert([(a.clone(), None), (b.clone(), None)]);
        for _ in 0..2 {
            let data = fetch(Reads::new(&expert).unwrap());
            if reader.slots > 0 {
                assert_eq!(data.0[0].data.as_ptr(), ptr)
            }
            for span in [&a, &b] {
                assert_eq!(data.get(span).unwrap(), span.read(false).unwrap());
            }
        }
    }

    #[test]
    fn cancel_short_read_and_reuse() {
        let Some(reader) = RegisteredReader::new(1) else {
            return;
        };
        let (mut file, src) = fixture(2);
        let submit = |i| reader.submit(vec![packed(&src, i)]).unwrap();
        let read = |i| {
            submit(i)
                .recv()
                .unwrap()
                .unwrap()
                .pop()
                .unwrap()
                .into_slot()
        };
        let held = read(0);
        if reader.slots > 0 {
            assert!(matches!(held, Slot::Fixed(_)));
            assert_eq!(held.as_ptr().align_offset(HUGE), 0);
        }
        drop(submit(1));
        let next = read(1);
        assert!(matches!(next, Slot::Plain(_)));
        assert!(next.iter().all(|&x| x == 2));
        assert!(held.iter().all(|&x| x == 1));
        let addr = held.as_ptr();
        drop(held);
        file.as_file().set_len(SIZE as u64).unwrap();
        assert!(submit(1).recv().unwrap().is_none());
        file.as_file_mut().set_len(2 * SIZE as u64).unwrap();
        let fresh = read(1);
        if reader.slots > 0 {
            assert_eq!(fresh.as_ptr(), addr)
        }
        drop(reader);
        assert!(fresh.iter().all(|&x| x == 0));
    }

    #[test]
    #[ignore = "run in isolation to count process resources"]
    fn issuer_teardown() {
        fn counts() -> (usize, usize, usize) {
            let count = |p| std::fs::read_dir(p).unwrap().count();
            (
                count("/proc/self/task"),
                count("/proc/self/fd"),
                std::fs::read_to_string("/proc/self/maps")
                    .unwrap()
                    .lines()
                    .filter(|l| l.contains("io_uring"))
                    .count(),
            )
        }
        let (_file, src) = fixture(2);
        let before = counts();
        let mut addresses = vec![];
        for _ in 0..10 {
            let reader = RegisteredReader::new(1).unwrap();
            assert_eq!(reader.slots, 1);
            let result = reader
                .submit(vec![packed(&src, 0)])
                .unwrap()
                .recv()
                .unwrap()
                .unwrap();
            addresses.push(result[0].0[0].data.as_ptr() as usize);
            drop(result);
            drop(reader.submit(vec![packed(&src, 1)]));
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(before, counts());
        for line in std::fs::read_to_string("/proc/self/maps").unwrap().lines() {
            let (a, b) = line
                .split_whitespace()
                .next()
                .unwrap()
                .split_once('-')
                .unwrap();
            let range =
                usize::from_str_radix(a, 16).unwrap()..usize::from_str_radix(b, 16).unwrap();
            assert!(!addresses.iter().any(|a| range.contains(a)));
        }
        println!("tasks/fds/ring mappings {before:?} -> {:?}", counts());
    }

    #[test]
    #[ignore = "native O_DIRECT burst benchmark, run alone"]
    fn direct_bursts() {
        let (_file, src) = fixture(32);
        let fd = src.direct.as_ref().unwrap().as_raw_fd();
        let mut ordinary = Some(IoUring::new(512).unwrap());
        let mut fixed = Some(IoUring::new(512).unwrap());
        fixed
            .as_ref()
            .unwrap()
            .submitter()
            .register_files(&[fd])
            .unwrap();
        let reader = RegisteredReader::new(8).unwrap();
        println!("registered slots {}", reader.slots);
        assert!(reader.slots > 0);
        for n in [1, 4, 10, 32] {
            let mut samples: [Vec<u128>; 3] = Default::default();
            let mut jobs: Vec<_> = (0..3)
                .map(|_| (0..n).map(|i| packed(&src, i)).collect::<Vec<_>>())
                .collect();
            for rep in 0..24 {
                for j in 0..3 {
                    let mode = (rep + j) % 3;
                    let input = std::mem::take(&mut jobs[mode]);
                    let start = std::time::Instant::now();
                    jobs[mode] = if mode == 2 {
                        reader.submit(input).unwrap().recv().unwrap().unwrap()
                    } else {
                        let (slot, files) = if mode == 0 {
                            (&mut ordinary, &[][..])
                        } else {
                            (&mut fixed, std::slice::from_ref(&src))
                        };
                        let (r, data) = Flight::submit_with(slot, input, files, &[])
                            .unwrap()
                            .wait()
                            .unwrap();
                        *slot = Some(r);
                        data.unwrap()
                    };
                    if rep >= 3 {
                        samples[mode].push(start.elapsed().as_micros())
                    }
                }
                if rep == 0 || rep == 23 {
                    for i in 0..n {
                        let raw = &jobs[0][i].0[0].data[..];
                        assert!(raw.iter().all(|&b| b == i as u8 + 1));
                        for group in &jobs[1..] {
                            assert_eq!(raw, &group[i].0[0].data[..]);
                        }
                    }
                }
            }
            for (mode, mut times) in samples.into_iter().enumerate() {
                times.sort();
                println!("{n} {mode} median={}us p95={}us", times[10], times[19]);
            }
        }
    }
}

#[test]
fn interleaved_parts_publish_only_complete_experts() {
    let mut parts = [
        Parts {
            pending: 3,
            failed: false,
        },
        Parts {
            pending: 2,
            failed: false,
        },
    ];
    assert_eq!(parts[0].complete(4096, 4096), None);
    assert_eq!(parts[1].complete(4096, 4096), None);
    assert_eq!(parts[0].complete(17, 4096), None);
    assert_eq!(parts[1].complete(1024, 1024), Some(true));
    assert_eq!(parts[0].complete(4096, 4096), Some(false));
}

// Scale tensors may share a page with a larger direct-I/O tensor. Both
// descriptors must still see the original bytes after releasing cached pages.
#[test]
fn fresh_unlinked_shard_preserves_small_scales() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let bytes: Vec<_> = (0..3 * PAGE).map(|i| (i % 251 + 1) as u8).collect();
    std::fs::write(file.path(), &bytes).unwrap();
    let source = Source::open(file.path()).unwrap();
    drop(file);
    let scale = Span::new(&source, (PAGE - 11) as u64, 32).unwrap();
    let codes = Span::new(&source, (PAGE + 21) as u64, PAGE).unwrap();
    assert!(scale.direct().is_none());
    let mut scratch = MmapMut::map_anon(2 * PAGE).unwrap();
    let mut ring = IoUring::new(512).ok();
    for _ in 0..4 {
        super::discard_shards([&scale, &codes].into_iter());
        for span in [&scale, &codes] {
            let range = span.read_into(&mut scratch).unwrap();
            assert_eq!(&scratch[range], &bytes[span.off as usize..][..span.len]);
        }
        if ring.is_some() {
            let expert = Expert([(codes.clone(), None), (scale.clone(), None)]);
            let mut flight = Flight::start(&mut ring, &[(0, expert)]).unwrap();
            let (id, data) = flight.wait_one().unwrap();
            assert_eq!(id, 0);
            let data = data.unwrap();
            for span in [&scale, &codes] {
                assert_eq!(
                    data.get(span).unwrap(),
                    &bytes[span.off as usize..][..span.len]
                );
            }
            ring = flight.release();
            assert!(ring.is_some());
        }
    }
}
