//! Strict-only draft proposals. The optional sibling executable owns both
//! devices. Only token IDs cross the pipe, never target state or logits.
#[cfg(target_os = "linux")]
use std::fs;
use std::{
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{sync_channel, Receiver, SyncSender},
        OnceLock,
    },
    time::Duration,
};

type Key = [u32; 8];
type Block = [u32; 16];
type Index = [u32; 256];

/// The optional helper reads this in its own process. Capability detection,
/// index uploads and device errors stay outside the verifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftGpu {
    MixedDmaBuf,
    MixedStaged,
    F16,
}

impl DraftGpu {
    pub fn candidates() -> &'static [Self] {
        Self::order(std::env::var("OXE_TRIPLE_GPU").ok().as_deref())
    }

    fn order(setting: Option<&str>) -> &'static [Self] {
        match setting {
            Some("f16") => &[Self::F16],
            Some("staged") => &[Self::MixedStaged, Self::F16],
            _ => &[Self::MixedDmaBuf, Self::MixedStaged, Self::F16],
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Auto,
    On,
    Off,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("OXE_TRIPLE_SILICON").as_deref() {
        Ok("on") => Mode::On,
        Ok("auto") | Err(std::env::VarError::NotPresent) => Mode::Auto,
        _ => Mode::Off,
    })
}

fn helper() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(find_helper).as_deref()
}

fn find_helper() -> Option<PathBuf> {
    let path = std::env::current_exe().ok()?.with_file_name("oxe-triple");
    (path.is_file()
        && Path::new("/dev/fastrpc-cdsp").exists()
        && Path::new("/dev/dri/renderD128").exists()
        && std::env::var("OXN_ATTENDED").as_deref() == Ok("1"))
    .then_some(path)
}

#[cfg(feature = "hyperdrive")]
pub(crate) fn target_enabled() -> bool {
    mode() == Mode::On && std::env::var("OXN_ATTENDED").as_deref() == Ok("1")
}

#[cfg(target_os = "macos")]
pub(crate) fn headroom() -> Option<()> {
    None
}
#[cfg(target_os = "linux")]
pub(crate) fn headroom() -> Option<()> {
    const RESERVE: u64 = 1 << 30;
    let info = fs::read_to_string("/proc/meminfo").ok()?;
    let cma = info
        .lines()
        .find_map(|l| l.strip_prefix("CmaFree:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    // On X Plus the expert cache can occupy movable CMA pages. CmaFree
    // alone did not predict whether the bounded DMA placement succeeded.
    // Require extra system headroom for migration under CMA pressure.
    let reserve = if cma < 112 * 1024 {
        2 * RESERVE
    } else {
        RESERVE
    };
    let kib = info
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    if kib < reserve / 1024 {
        return None;
    }
    let membership = fs::read_to_string("/proc/self/cgroup").ok()?;
    let group = membership.lines().find_map(|l| l.strip_prefix("0::/"))?;
    let root = Path::new("/sys/fs/cgroup");
    let dir = root.join(group);
    let mut no_swap = false;
    for path in dir.ancestors().take_while(|p| *p != root) {
        let read = |name| fs::read_to_string(path.join(name)).ok();
        no_swap |= read("memory.swap.max")?.trim() == "0";
        for name in ["memory.max", "memory.high"] {
            let limit = read(name)?;
            if limit.trim() != "max" {
                let used = read("memory.current")?.trim().parse::<u64>().ok()?;
                if limit.trim().parse::<u64>().ok()?.saturating_sub(used) < reserve {
                    return None;
                }
            }
        }
    }
    no_swap.then_some(())
}

// Require a repeated first half and disagreement in the second half.
// Ordinary prose and unambiguous full-width copies stay on the CPU.
fn eligible(index: &Index, key: &Key, token: u32, mode: Mode) -> bool {
    let mut rows = index
        .windows(24)
        .filter(|r| r[..8] == *key && r[8] == token);
    let Some(first) = rows.next() else {
        return false;
    };
    mode == Mode::On || rows.any(|r| r[8..16] == first[8..16] && r[16..] != first[16..])
}

static BUSY: AtomicBool = AtomicBool::new(false);
struct Lease;
impl Drop for Lease {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::Release);
    }
}

struct Pipe {
    tx: SyncSender<Key>,
    rx: Receiver<Block>,
}

fn send_words(out: &mut impl Write, words: &[u32]) -> io::Result<()> {
    let mut bytes = [0; 1024];
    for (dst, w) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        dst.copy_from_slice(&w.to_le_bytes());
    }
    out.write_all(&bytes[..words.len() * 4])
}

impl Pipe {
    fn open(index: Index) -> Option<Self> {
        let exe = helper()?;
        headroom()?;
        BUSY.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        let lease = Lease;
        let (tx, keys) = sync_channel::<Key>(1);
        let (blocks, rx) = sync_channel(1);
        // Only this thread can block on driver startup or teardown. Closing
        // stdin asks the child to join both workers and close FastRPC.
        std::thread::Builder::new()
            .name("oxe-triple".into())
            .spawn(move || {
                let _lease = lease;
                let Ok(mut child) = Command::new(exe)
                    .arg("--draft-v1")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()
                else {
                    return;
                };
                if let (Some(mut input), Some(mut output)) =
                    (child.stdin.take(), child.stdout.take())
                {
                    if send_words(&mut input, &index).is_ok() {
                        for key in keys {
                            let mut buf = [0; 64];
                            if send_words(&mut input, &key).is_err()
                                || output.read_exact(&mut buf).is_err()
                            {
                                break;
                            }
                            let block: Block = std::array::from_fn(|i| {
                                u32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap())
                            });
                            if !block.iter().all(|id| index.contains(id))
                                || blocks.send(block).is_err()
                            {
                                break;
                            }
                        }
                    }
                }
                drop(blocks);
                let _ = child.wait();
            })
            .ok()?;
        Some(Self { tx, rx })
    }
}

/// Owned by one generation, including across fair scheduling yields.
pub struct Lookahead {
    index: Box<Index>,
    pipe: Option<Pipe>,
    pending: Option<(usize, Key)>,
    mode: Mode,
    baseline: Option<Duration>,
}

impl Lookahead {
    pub fn new(prompt: &[u32]) -> Option<Self> {
        let mode = mode();
        if mode == Mode::Off || prompt.len() < 256 {
            return None;
        }
        helper()?;
        let index = Box::new(prompt[prompt.len() - 256..].try_into().ok()?);
        Some(Self {
            index,
            pipe: None,
            pending: None,
            mode,
            baseline: None,
        })
    }

    /// Time the ordinary verifier before spending any device resources.
    /// A full CPU copy wins unconditionally. Stop on short commit or when
    /// the measured steady-state cost per committed token fails to improve.
    pub fn observe(&mut self, count: usize, elapsed: Duration) {
        if self.mode != Mode::Auto {
            return;
        }
        let cost = elapsed / count.max(1) as u32;
        if self.pipe.is_none() {
            if count >= 16 {
                self.disable();
            } else {
                self.baseline = Some(cost);
            }
        } else if count < 16 || self.baseline.is_some_and(|base| cost >= base) {
            self.disable();
        }
    }

    pub fn active(&self) -> bool {
        self.mode != Mode::Off
    }

    pub fn propose(&mut self, history: &[u32], token: u32, more: bool) -> Option<Block> {
        if self.mode == Mode::Off {
            return None;
        }
        let key: Key = history
            .get(history.len().checked_sub(8)?..)?
            .try_into()
            .ok()?;
        let pending = self.pending.take();
        if pending.is_some_and(|p| p != (history.len(), key)) {
            self.disable();
            return None;
        }
        if !eligible(&self.index, &key, token, self.mode) {
            // No matching continuation at this boundary. Skip even the
            // suffix scan for the rest of this auto request.
            if self.mode == Mode::Auto || pending.is_some() {
                self.disable();
            }
            return None;
        }
        if self.mode == Mode::Auto && self.baseline.is_none() {
            return None;
        }
        let result = self.query(key, history.len(), pending.is_some(), more);
        if result.is_none_or(|b| b[0] != token) {
            self.disable();
            return None;
        }
        result
    }

    fn query(&mut self, key: Key, pos: usize, pending: bool, more: bool) -> Option<Block> {
        let cold = self.pipe.is_none();
        if cold {
            self.pipe = Some(Pipe::open(*self.index)?);
        }
        let pipe = self.pipe.as_ref()?;
        if !pending {
            pipe.tx.try_send(key).ok()?;
        }
        let block = pipe
            .rx
            .recv_timeout(Duration::from_millis(if cold { 1500 } else { 2 }))
            .ok()?;
        if more {
            let future = block[8..].try_into().ok()?;
            pipe.tx.try_send(future).ok()?;
            self.pending = Some((pos + 16, future));
        }
        Some(block)
    }

    pub fn disable(&mut self) {
        self.pipe = None;
        self.pending = None;
        self.mode = Mode::Off;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gpu_fallback_order() {
        use DraftGpu::*;
        for choice in [None, Some("auto")] {
            assert_eq!(DraftGpu::order(choice), &[MixedDmaBuf, MixedStaged, F16]);
        }
        assert_eq!(DraftGpu::order(Some("staged")), &[MixedStaged, F16]);
        assert_eq!(DraftGpu::order(Some("f16")), &[F16]);
    }

    fn fixture() -> Lookahead {
        let mut index: Index = std::array::from_fn(|i| (i % 8) as u32);
        index[16] = 1;
        Lookahead {
            index: Box::new(index),
            pipe: None,
            pending: None,
            mode: Mode::Auto,
            baseline: None,
        }
    }
    #[test]
    fn saturated_and_stale_never_dispatch() {
        let mut look = fixture();
        let key = [0, 1, 2, 3, 4, 5, 6, 7];
        assert!(look.propose(&key, 0, true).is_none());
        assert!(look.active());
        look.observe(16, Duration::from_millis(100));
        assert!(!look.active());
        for pending in [(9, key), (8, [0; 8])] {
            let mut look = fixture();
            look.pending = Some(pending);
            assert!(look.propose(&key, 0, true).is_none());
            assert!(!look.active());
        }
    }

    #[test]
    fn overlap_is_single_flight_and_slow_verification_stops_auto() {
        let mut look = fixture();
        look.observe(8, Duration::from_millis(80));
        let (tx, keys) = sync_channel(1);
        let (blocks, rx) = sync_channel(1);
        look.pipe = Some(Pipe { tx, rx });
        let history = *look.index;
        let key = history[248..].try_into().unwrap();
        let block = history[..16].try_into().unwrap();
        blocks.send(block).unwrap();
        assert_eq!(look.propose(&history, 0, false), Some(block));
        assert_eq!(keys.try_recv(), Ok(key));
        look.observe(16, Duration::from_millis(120));
        assert!(look.active());
        look.pending = Some((256, key));
        blocks.send(block).unwrap();
        assert_eq!(look.propose(&history, 0, true), Some(block));
        assert_eq!(keys.try_recv(), Ok(key));
        assert_eq!(look.pending, Some((272, key)));
        look.observe(16, Duration::from_millis(170));
        assert!(!look.active());
        assert!(look.pipe.is_none() && look.pending.is_none());
    }

    #[test]
    fn failed_device_or_wrong_anchor_falls_back() {
        for reply in [None, Some([1; 16])] {
            let mut look = fixture();
            look.observe(8, Duration::from_millis(80));
            let (tx, _keys) = sync_channel(1);
            let (blocks, rx) = sync_channel(1);
            look.pipe = Some(Pipe { tx, rx });
            if let Some(b) = reply {
                blocks.send(b).unwrap();
            }
            drop(blocks);
            let history = *look.index;
            assert!(look.propose(&history, 0, false).is_none());
            assert!(!look.active());
        }
    }

    #[test]
    fn conflict_only() {
        let mut prompt: Index = std::array::from_fn(|i| (i % 8) as u32);
        let key = prompt[..8].try_into().unwrap();
        assert!(!eligible(&prompt, &key, 0, Mode::Auto));
        assert!(eligible(&prompt, &key, 0, Mode::On));
        prompt[16] = 1;
        assert!(eligible(&prompt, &key, 0, Mode::Auto));
        assert!(!eligible(&prompt, &key, 1, Mode::Auto));
    }
}
