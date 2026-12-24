//! One token per slab. The header epoch is the link sequence. The authenticated
//! body carries the logical epoch across independently reconnected links.
use super::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HiddenSlab {
    pub epoch: u64,
    pub position: u64,
    pub start: u32,
    pub end: u32,
    pub hidden: TensorSlab,
}
impl HiddenSlab {
    pub(super) fn validate(&self, tag: Tag) -> Result<()> {
        if self.start >= self.end
            || self.epoch != tag.epoch
            || self.position >= tag.fast_taint_pos
            || self.hidden.words.is_empty()
            || self.hidden.words.len() > LIMIT / 2
        {
            return Err("invalid layer range, epoch or prefix".into());
        }
        self.check_result(&self.hidden)
    }
    pub(super) fn check_result(&self, y: &TensorSlab) -> Result<()> {
        if y.format != self.hidden.format
            || y.words.len() != self.hidden.words.len()
            || !y.values().all(f32::is_finite)
        {
            return Err("invalid shard output".into());
        }
        Ok(())
    }
}
pub struct Pipeline([Peer; 3]);
impl Pipeline {
    pub fn connect(addrs: [SocketAddr; 3], secret: &[u8], timeout: Duration) -> Result<Self> {
        let make = |a| Peer::new(a, secret, timeout);
        Ok(Self([make(addrs[0])?, make(addrs[1])?, make(addrs[2])?]))
    }
    fn disconnect(&mut self) {
        for peer in &mut self.0 {
            peer.link = None;
        }
    }
    /// Workers must stage or discard partial KV. Local replay always starts
    /// from the original activation and uses the entire requested range.
    pub fn run(
        &mut self,
        tag: Tag,
        bounds: [u32; 4],
        position: u64,
        x: &TensorSlab,
        cancel: &AtomicBool,
        local: impl FnOnce(&HiddenSlab) -> Result<TensorSlab>,
    ) -> Result<(TensorSlab, bool)> {
        if !bounds.windows(2).all(|b| b[0] < b[1]) || x.words.len() > LIMIT / 2 {
            return Err("invalid pipeline".into());
        }
        let whole = HiddenSlab {
            epoch: tag.epoch,
            position,
            start: bounds[0],
            end: bounds[3],
            hidden: x.clone(),
        };
        whole.validate(tag)?;
        let mut current = whole.clone();
        for (peer, pair) in self.0.iter_mut().zip(bounds.windows(2)) {
            if cancel.load(Ordering::Acquire) {
                self.disconnect();
                return Err("pipeline cancelled".into());
            }
            current.start = pair[0];
            current.end = pair[1];
            let cooling = peer.backoff_until.is_some_and(|t| Instant::now() < t);
            let result = if cooling {
                None
            } else {
                peer.exchange_inner(Frame::Forward(current.clone()), tag.session, Some(tag))
                    .ok()
            };
            if cancel.load(Ordering::Acquire) {
                self.disconnect();
                return Err("pipeline cancelled".into());
            }
            if let Some(Frame::Forwarded(y)) = result {
                if (y.epoch, y.position, y.start, y.end)
                    == (tag.epoch, position, current.start, current.end)
                    && current.check_result(&y.hidden).is_ok()
                {
                    current = y;
                    continue;
                }
            }
            if !cooling {
                peer.backoff_until = Some(Instant::now() + BACKOFF)
            }
            self.disconnect();
            let y = local(&whole)?;
            whole.check_result(&y)?;
            if cancel.load(Ordering::Acquire) {
                self.disconnect();
                return Err("pipeline cancelled".into());
            }
            return Ok((y, false));
        }
        Ok((current.hidden, true))
    }
}
#[derive(Clone, Copy)]
pub struct Node {
    pub ram_mib: u64,
    pub bandwidth_gbs: u32,
    pub hmx: bool,
    pub metal: bool,
    pub vulkan: bool,
}
#[derive(Clone, Copy)]
pub enum Work {
    Session,
    Draft,
    HmxPrefill,
    Cfg,
}
pub struct FleetRouter {
    nodes: Vec<Node>,
    busy: Mutex<Vec<(u32, u64)>>,
}
pub struct Lease<'a> {
    router: &'a FleetRouter,
    index: usize,
    mib: u64,
}
impl Lease<'_> {
    pub fn index(&self) -> usize {
        self.index
    }
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let mut q = self.router.busy.lock().unwrap_or_else(|e| e.into_inner());
        q[self.index].0 = q[self.index].0.saturating_sub(1);
        q[self.index].1 = q[self.index].1.saturating_sub(self.mib);
    }
}
impl FleetRouter {
    pub fn new(nodes: Vec<Node>) -> Self {
        Self {
            busy: Mutex::new(vec![(0, 0); nodes.len()]),
            nodes,
        }
    }
    pub fn depth(&self, i: usize) -> Option<u32> {
        self.busy
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(i)
            .map(|v| v.0)
    }
    /// Hold the queue slot until the requested operation completes, including
    /// error paths. Node indices refer to the supplied capabilities table.
    pub fn dispatch<T>(
        &self,
        work: Work,
        mib: u64,
        execute: impl FnOnce(usize) -> Result<T>,
    ) -> Result<T> {
        let lease = self
            .reserve(work, mib, None)
            .ok_or("fleet capacity unavailable")?;
        execute(lease.index())
    }
    /// Reserve two distinct accelerators atomically before starting either CFG branch.
    pub fn parallel_cfg<T: Send>(
        &self,
        mib: u64,
        execute: impl Fn(usize, Branch) -> Result<T> + Sync,
    ) -> Result<(T, T)> {
        let (a, b) = self.reserve_cfg_pair(mib)?;
        std::thread::scope(|s| {
            let task = s.spawn(|| execute(b.index(), Branch::Unconditional));
            let cond = execute(a.index(), Branch::Conditional);
            let uncond = task.join().map_err(|_| "CFG worker panicked")?;
            Ok((cond?, uncond?))
        })
    }
    fn pick_index(
        nodes: &[Node],
        busy: &[(u32, u64)],
        work: Work,
        mib: u64,
        exclude: Option<usize>,
    ) -> Option<usize> {
        nodes
            .iter()
            .enumerate()
            .filter(|(i, n)| {
                Some(*i) != exclude
                    && n.bandwidth_gbs > 0
                    && busy[*i].0 < u32::MAX
                    && n.ram_mib.saturating_sub(busy[*i].1) >= mib
                    && match work {
                        Work::HmxPrefill => n.hmx,
                        Work::Cfg => n.metal || n.vulkan,
                        _ => true,
                    }
            })
            .max_by_key(|(i, n)| {
                let boost = if matches!(work, Work::Draft) && n.hmx {
                    2
                } else {
                    1
                };
                u64::from(n.bandwidth_gbs) * boost * 1_000_000 / (1 + u64::from(busy[*i].0))
            })
            .map(|(i, _)| i)
    }
    fn reserve_cfg_pair(&self, mib: u64) -> Result<(Lease<'_>, Lease<'_>)> {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let a = Self::pick_index(&self.nodes, &busy, Work::Cfg, mib, None)
            .ok_or("no CFG accelerator")?;
        let b = Self::pick_index(&self.nodes, &busy, Work::Cfg, mib, Some(a))
            .ok_or("no second CFG accelerator")?;
        busy[a].0 += 1;
        busy[a].1 += mib;
        busy[b].0 += 1;
        busy[b].1 += mib;
        Ok((
            Lease {
                router: self,
                index: a,
                mib,
            },
            Lease {
                router: self,
                index: b,
                mib,
            },
        ))
    }
    pub fn reserve(&self, work: Work, mib: u64, exclude: Option<usize>) -> Option<Lease<'_>> {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let index = Self::pick_index(&self.nodes, &busy, work, mib, exclude)?;
        busy[index].0 += 1;
        busy[index].1 += mib;
        Some(Lease {
            router: self,
            index,
            mib,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    const TAG: Tag = Tag {
        session: 17,
        epoch: 9,
        fast_taint_pos: 32,
        identity: BackendIdentity {
            backend: 1,
            kv_layout: 2,
            arithmetic: 3,
        },
    };
    struct Shard(u32);
    impl Worker for Shard {
        fn forward(&mut self, t: Tag, s: &HiddenSlab) -> Result<TensorSlab> {
            if t != TAG || s.start != self.0 || s.end != self.0 + 2 {
                return Err("shard mismatch".into());
            }
            let mut x = s.hidden.clone();
            x.words[0] += 1;
            Ok(x)
        }
    }
    #[test]
    fn authenticated_pipeline() -> Result<()> {
        let mut addresses = vec![];
        let mut threads = vec![];
        for i in 0..3 {
            let l = TcpListener::bind("127.0.0.1:0")?;
            addresses.push(l.local_addr()?);
            threads.push(std::thread::spawn(move || {
                let _ = serve(l.accept().unwrap().0, b"fixture", &mut Shard(2 * i));
            }));
        }
        let mut p = Pipeline::connect(
            addresses.try_into().unwrap(),
            b"fixture",
            Duration::from_secs(2),
        )?;
        let flag = AtomicBool::new(false);
        let run = |p: &mut Pipeline, t, x| {
            p.run(
                t,
                [0, 2, 4, 6],
                4,
                &TensorSlab {
                    format: Format::Bf16,
                    words: vec![x; 4096],
                },
                &flag,
                |s| Ok(s.hidden.clone()),
            )
        };
        let start = Instant::now();
        for _ in 0..100 {
            let (y, ok) = run(&mut p, TAG, 1)?;
            assert!(ok);
            assert_eq!(y.words[0], 4);
        }
        eprintln!("three hops {:?}", start.elapsed() / 100);
        assert!(run(&mut p, TAG, 0x7f80).is_err());
        assert!(run(
            &mut p,
            Tag {
                fast_taint_pos: 4,
                ..TAG
            },
            1
        )
        .is_err());
        let (y, ok) = run(&mut p, Tag { epoch: 10, ..TAG }, 1)?;
        assert!(!ok);
        assert_eq!(y.words[0], 1);
        assert!(!run(&mut p, TAG, 1)?.1);
        flag.store(true, Ordering::Release);
        assert!(run(&mut p, TAG, 1).is_err());
        drop(p);
        for h in threads {
            h.join().unwrap()
        }
        Ok(())
    }
    #[test]
    fn simultaneous_sessions_and_cfg() -> Result<()> {
        let cpu = Node {
            ram_mib: 16384,
            bandwidth_gbs: 80,
            hmx: false,
            metal: false,
            vulkan: false,
        };
        let r = FleetRouter::new(vec![
            cpu,
            Node { hmx: true, ..cpu },
            Node { metal: true, ..cpu },
            Node {
                vulkan: true,
                ..cpu
            },
        ]);
        let barrier = std::sync::Barrier::new(2);
        let (c, u) = r.parallel_cfg(128, |i, branch| {
            barrier.wait();
            assert_eq!(r.depth(i), Some(1));
            Ok((i, branch))
        })?;
        assert_ne!(c.0, u.0);
        assert_eq!((c.1, u.1), (Branch::Conditional, Branch::Unconditional));
        r.dispatch(Work::HmxPrefill, 16384, |i| {
            assert_eq!(i, 1);
            assert!(r.reserve(Work::HmxPrefill, 1, None).is_none());
            assert!(r
                .dispatch::<()>(Work::Session, 128, |_| Err("cancelled".into()))
                .is_err());
            Ok(())
        })?;
        assert!((0..4).all(|i| r.depth(i) == Some(0)));
        Ok(())
    }
    #[test]
    fn reservations() {
        let node = Node {
            ram_mib: 32768,
            bandwidth_gbs: 120,
            hmx: true,
            metal: false,
            vulkan: true,
        };
        let r = FleetRouter::new(vec![node; 4]);
        let a = r.reserve(Work::HmxPrefill, 32000, None).unwrap();
        let b = r.reserve(Work::Cfg, 32000, Some(a.index())).unwrap();
        assert_ne!(a.index(), b.index());
        let start = Instant::now();
        for _ in 0..10000 {
            let l = r.reserve(Work::Session, 1024, None).unwrap();
            assert_eq!(r.depth(l.index()), Some(1));
        }
        eprintln!("reservation {:?}", start.elapsed() / 10000);
        assert!(r.reserve(Work::Draft, 33000, None).is_none());
    }
}
