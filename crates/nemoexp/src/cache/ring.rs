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
        let regions = reads.iter().map(|job| job.0.len()).sum();
        let sq = slot.as_mut()?.submission();
        let limit = split_limit(regions, sq.capacity() - sq.len())?;
        drop(sq);
        let mut entries = vec![];
        for job in &mut reads {
            for r in &mut job.0 {
                let file = r.span.src.direct.as_ref().unwrap_or(&r.span.src.file);
                let n = parts(r.span.len, limit);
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
