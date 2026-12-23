//! Two owned staging banks. A consumer must retire device readers before
//! returning. A failed read, cancellation or unwind drains the scoped producer.
use crate::receipt::CriticalPathLedger;
use std::{
    io::{self, ErrorKind},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

pub struct LayerStreamer<B> {
    banks: [B; 2],
}
impl LayerStreamer<Vec<u8>> {
    pub fn allocate(bytes: usize, budget: usize) -> io::Result<Self> {
        if bytes == 0 || bytes > budget / 2 {
            return Err(ErrorKind::InvalidInput.into());
        }
        let bank = || -> io::Result<_> {
            let mut b = Vec::new();
            b.try_reserve_exact(bytes).map_err(io::Error::other)?;
            b.resize(bytes, 0);
            Ok(b)
        };
        Ok(Self::from_banks([bank()?, bank()?]))
    }
}

/// Reopen the validated inode with independent O_DIRECT status flags.
/// A buffered descriptor remains available for unaligned tensors.
#[cfg(target_os = "linux")]
pub fn direct_reader(file: &std::fs::File) -> io::Result<std::fs::File> {
    use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(nix::libc::O_DIRECT)
        .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

/// Retry interrupted reads. On a short direct read finish the range via
/// the buffered descriptor, since the remaining tail may be unaligned.
pub fn read_exact_at(
    mut dst: &mut [u8],
    mut offset: u64,
    mut read: impl FnMut(bool, &mut [u8], u64) -> io::Result<usize>,
) -> io::Result<()> {
    offset
        .checked_add(dst.len() as u64)
        .ok_or(ErrorKind::InvalidInput)?;
    let mut direct = true;
    while !dst.is_empty() {
        match read(direct, dst, offset) {
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if direct && e.kind() == ErrorKind::InvalidInput => direct = false,
            // Some device mappings cannot be pinned for direct I/O.
            #[cfg(target_os = "linux")]
            Err(e) if direct && e.raw_os_error() == Some(nix::libc::EFAULT) => direct = false,
            Err(e) => return Err(e),
            Ok(0) if direct => direct = false,
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                dst = dst.get_mut(n..).ok_or(ErrorKind::InvalidData)?;
                offset += n as u64;
                direct = false;
            }
        }
    }
    Ok(())
}

impl<B: Send> LayerStreamer<B> {
    /// For device buffers already charged against the backend's budget.
    pub fn from_banks(banks: [B; 2]) -> Self {
        Self { banks }
    }

    /// Compute-only time is left for the caller to classify by backend.
    pub fn run<E: From<io::Error>>(
        &mut self,
        count: usize,
        cancel: &AtomicBool,
        ledger: &mut CriticalPathLedger,
        mut stage: impl FnMut(usize, &mut B) -> io::Result<()> + Send,
        mut consume: impl FnMut(usize, &B) -> Result<(), E>,
    ) -> Result<(), E> {
        if count == 0 {
            return Ok(());
        }
        let check = || {
            if cancel.load(Ordering::Acquire) {
                Err(io::Error::from(ErrorKind::Interrupted))
            } else {
                Ok(())
            }
        };
        check()?;
        let start = Instant::now();
        let ns = || start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let result = (|| {
            let first = stage(0, &mut self.banks[0]);
            ledger.storage_only_ns = ledger.storage_only_ns.saturating_add(ns());
            first?;
            for i in 0..count {
                check()?;
                let [a, b] = &mut self.banks;
                let (current, next) = if i % 2 == 0 { (a, b) } else { (b, a) };
                if i + 1 == count {
                    return consume(i, current);
                }
                std::thread::scope(|scope| {
                    let task = std::thread::Builder::new().spawn_scoped(scope, || {
                        let lo = ns();
                        let r = check().and_then(|_| stage(i + 1, next));
                        (lo, ns(), r)
                    })?;
                    let begin = ns();
                    let result = consume(i, current);
                    let end = ns();
                    let (lo, hi, loaded) = task
                        .join()
                        .map_err(|_| io::Error::other("layer upload panicked"))?;
                    let overlap = end.min(hi).saturating_sub(begin.max(lo));
                    ledger.concurrent_overlap_ns =
                        ledger.concurrent_overlap_ns.saturating_add(overlap);
                    ledger.storage_only_ns =
                        ledger.storage_only_ns.saturating_add(hi - lo - overlap);
                    ledger.sync_bubble_ns =
                        ledger.sync_bubble_ns.saturating_add(lo.saturating_sub(end));
                    result?;
                    loaded.map_err(E::from)
                })?;
            }
            Ok(())
        })();
        ledger.wall_ns = ledger.wall_ns.saturating_add(ns());
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlap_and_reuse() -> io::Result<()> {
        assert!(LayerStreamer::allocate(usize::MAX, usize::MAX).is_err());
        let mut s = LayerStreamer::allocate(128, 256)?;
        let mut l = CriticalPathLedger::default();
        let barrier = std::sync::Barrier::new(2);
        s.run::<io::Error>(
            256,
            &AtomicBool::new(false),
            &mut l,
            |i, b| {
                b.fill(i as u8);
                if i > 0 {
                    barrier.wait();
                }
                Ok::<_, io::Error>(())
            },
            |i, b| {
                if i < 255 {
                    barrier.wait();
                }
                assert!(b.iter().all(|&x| x == i as u8));
                Ok(())
            },
        )?;
        assert!(l.concurrent_overlap_ns > 0 && !l.overcounted());
        assert_eq!(l.sync_bubble_ns, 0);
        Ok(())
    }
    #[test]
    fn cancellation_drains() {
        let cancel = AtomicBool::new(false);
        let mut s = LayerStreamer::from_banks([0, 0]);
        let barrier = std::sync::Barrier::new(2);
        let r: io::Result<()> = s.run(
            8,
            &cancel,
            &mut Default::default(),
            |i, b| {
                if i == 1 {
                    barrier.wait();
                    *b = 42
                }
                Ok(())
            },
            |i, _| {
                assert_eq!(i, 0);
                barrier.wait();
                cancel.store(true, Ordering::Release);
                Ok(())
            },
        );
        assert_eq!(r.unwrap_err().kind(), ErrorKind::Interrupted);
        assert_eq!(s.banks[1], 42);
    }
    #[test]
    fn failed_read_never_publishes_a_partial_bank() {
        let mut stream = LayerStreamer::from_banks([0, 0]);
        let mut seen = Vec::new();
        let result: io::Result<()> = stream.run(
            10,
            &Default::default(),
            &mut Default::default(),
            |i, b| {
                *b = i;
                if i == 4 {
                    Err(ErrorKind::UnexpectedEof.into())
                } else {
                    Ok(())
                }
            },
            |_, b| {
                seen.push(*b);
                Ok(())
            },
        );
        assert_eq!(result.unwrap_err().kind(), ErrorKind::UnexpectedEof);
        assert_eq!(seen, [0, 1, 2, 3]);
    }

    #[test]
    fn short_read() {
        let mut b = [0; 5];
        let mut attempt = 0;
        read_exact_at(&mut b, 1, |direct, dst, offset| {
            attempt += 1;
            if attempt == 1 {
                return Err(ErrorKind::Interrupted.into());
            }
            assert_eq!(direct, offset == 1);
            dst[0] = offset as u8;
            Ok(1)
        })
        .unwrap();
        assert_eq!(b, [1, 2, 3, 4, 5]);
        assert!(read_exact_at(&mut b, 0, |_, _, _| Ok(0)).is_err());
    }
}
