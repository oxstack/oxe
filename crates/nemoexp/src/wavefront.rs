//! Strict Nano ring. Each directed edge uses its own fresh authenticated Link.
//! Drop the entire session on error and replay the committed prompt.
use super::*;

#[derive(Default, Debug, Clone, Copy)]
pub struct Counters {
    pub mesh_wavefront_waves_sent: u64,
    pub mesh_wavefront_promoted: u64,
    pub mesh_wavefront_cancelled: u64,
    pub mesh_wavefront_ring_hops: u64,
}

pub struct RingNode {
    engine: Engine,
    cuts: Vec<usize>,
    rank: usize,
}

fn require(ok: bool) -> Result<()> {
    ok.then_some(())
        .ok_or_else(|| "invalid Nano ring transition".into())
}

impl RingNode {
    /// cuts[i-1]..cuts[i] belongs to rank i, with both bookends on rank zero.
    pub fn open(
        path: &Path,
        ctx: usize,
        available: u64,
        cuts: &[usize],
        rank: usize,
    ) -> Result<Self> {
        if std::env::var("OXE_MESH_WAVEFRONT").as_deref() != Ok("1") {
            return Err("Nano wavefront disabled".into());
        }
        Self::load(path, ctx, available, cuts, rank, NANO, weights::compact()?)
    }

    fn load(
        path: &Path,
        ctx: usize,
        available: u64,
        cuts: &[usize],
        rank: usize,
        s: Shape,
        dense: weights::DenseQuantMode,
    ) -> Result<Self> {
        require(
            (2..=5).contains(&cuts.len())
                && rank < cuts.len()
                && cuts[0] > 0
                && cuts[cuts.len() - 1] < 40
                && cuts.windows(2).all(|w| w[0] < w[1]),
        )?;
        let range = if rank == 0 {
            cuts[0]..cuts[cuts.len() - 1]
        } else {
            cuts[rank - 1]..cuts[rank]
        };
        let node = Node::load_partition(
            path,
            ctx,
            available,
            LayerSplit { split: cuts[0] },
            rank != 0,
            s,
            dense,
            None,
            Some(range),
        )?;
        Ok(Self {
            engine: node.engine,
            cuts: cuts.to_vec(),
            rank,
        })
    }

    fn handshake(&self, link: &mut Link, source: usize) -> Result<()> {
        let plan = &self.engine.graph.shared.plan;
        let mut layout = vec![
            0x52494e01,
            self.engine.ctx as u32,
            source as u32,
            plan.dense as u32,
        ];
        layout.extend(
            plan.checkpoint_fingerprint
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b)),
        );
        layout.extend(self.cuts.iter().map(|&n| n as u32));
        rpc(link.handshake(false, libm_probe(), layout))
    }

    pub fn connect(mut self, mut outgoing: Link, mut incoming: Link) -> Result<Ring> {
        require(self.rank == 0)?;
        self.handshake(&mut outgoing, 0)?;
        self.handshake(&mut incoming, self.cuts.len() - 1)?;
        reset_stage(&mut self.engine);
        Ok(Ring {
            node: self,
            outgoing,
            incoming: ReturnPath::new(incoming)?,
            counters: Counters::default(),
            epoch: 0,
            seq: 0,
            valid: true,
            ahead: Ahead::new(0),
        })
    }

    pub fn serve(mut self, mut incoming: Link, mut outgoing: Link) -> Result<()> {
        require(self.rank > 0)?;
        self.handshake(&mut incoming, self.rank - 1)?;
        self.handshake(&mut outgoing, self.rank)?;
        let layers = self.cuts[self.rank - 1]..self.cuts[self.rank];
        let last = self.rank + 1 == self.cuts.len();
        let e = &mut self.engine;
        reset_stage(e);
        let mut epoch = 0;
        let mut seq = 0;
        let mut spare = vec![Gdp::default(); 40];
        loop {
            let frame = rpc(incoming.recv())?;
            if frame == Close {
                return rpc(outgoing.send(Close));
            }
            let parent = forward(
                e,
                &mut outgoing,
                layers.clone(),
                frame,
                Tag::next(&mut seq, 0, epoch, e.tokens.len())?,
            )?;
            let id = seq;
            let mut resolve = rpc(incoming.recv())?;
            let child = if matches!(resolve, Wave { .. }) {
                let tag = Tag::next(&mut seq, id, epoch, e.tokens.len() + parent.tokens.len())?;
                // Child reads the uncommitted parent bank, never overwriting
                // either the committed bank or the parent's replay journal.
                std::mem::swap(&mut e.bank, &mut e.scratch);
                std::mem::swap(&mut spare, &mut e.scratch);
                let child = forward(e, &mut outgoing, layers.clone(), resolve, tag)?;
                std::mem::swap(&mut spare, &mut e.scratch);
                std::mem::swap(&mut e.bank, &mut e.scratch);
                resolve = rpc(incoming.recv())?;
                Some(child)
            } else {
                None
            };
            let (keep, promote) = resolution(resolve, id, epoch, last, &mut outgoing)?;
            require(!promote || (child.is_some() && keep == parent.tokens.len()))?;
            settle(e, parent, keep)?;
            if let Some(child) = child {
                if promote {
                    std::mem::swap(&mut spare, &mut e.scratch);
                    let (keep, again) =
                        resolution(rpc(incoming.recv())?, seq, epoch, last, &mut outgoing)?;
                    require(!again)?;
                    settle(e, child, keep)?;
                } else {
                    e.truncate(e.tokens.len());
                    epoch += 1;
                }
            }
        }
    }
}

fn resolution(
    frame: Frame,
    wave: u32,
    current: u32,
    last: bool,
    out: &mut Link,
) -> Result<(usize, bool)> {
    let Resolve {
        id,
        epoch,
        keep,
        promote,
    } = frame
    else {
        return Err("expected ring decision".into());
    };
    require(id == wave && epoch == current)?;
    if !last {
        rpc(out.send(frame))?
    }
    Ok((keep as usize, promote))
}

#[derive(Copy, Clone)]
struct Tag {
    id: u32,
    parent: u32,
    epoch: u32,
    base: u32,
}
impl Tag {
    fn next(seq: &mut u32, parent: u32, epoch: u32, base: usize) -> Result<Self> {
        *seq = seq.checked_add(1).ok_or("wave id exhausted")?;
        Ok(Self {
            id: *seq,
            parent,
            epoch,
            base: base as u32,
        })
    }
    fn send(self, out: &mut Link, tokens: &[u32], streams: Streams) -> Result<()> {
        rpc(out.send(Wave {
            id: self.id,
            parent: self.parent,
            epoch: self.epoch,
            base: self.base,
            tokens: tokens.to_vec(),
            wide: streams.into_iter().flatten().flatten().collect(),
        }))
    }
    fn read(self, e: &Engine, frame: Frame) -> Result<(Vec<u32>, Streams)> {
        let Wave {
            id,
            parent,
            epoch,
            base,
            tokens,
            wide,
        } = frame
        else {
            return Err("expected Nano wave".into());
        };
        let d = e.graph.s.d;
        require(
            (id, parent, epoch, base) == (self.id, self.parent, self.epoch, self.base)
                && base as usize + tokens.len() <= e.ctx
                && wide.len() == tokens.len() * 3 * d,
        )?;
        e.check(&tokens)?;
        Ok((
            tokens,
            wide.chunks_exact(3 * d)
                .map(|row| std::array::from_fn(|i| row[i * d..][..d].to_vec()))
                .collect(),
        ))
    }
}

fn forward(
    e: &mut Engine,
    out: &mut Link,
    layers: std::ops::Range<usize>,
    frame: Frame,
    tag: Tag,
) -> Result<Pending> {
    let (tokens, mut streams) = tag.read(e, frame)?;
    let pending = verify(e, tokens, &mut streams, layers)?;
    tag.send(out, &pending.tokens, streams)?;
    Ok(pending)
}

// Keep draining the parent while the child is being written. Even one
// eight-row wave can exceed the socket window on a two-node ring. Request
// reads only for sent frames so idle sessions do not run a receive deadline.
struct ReturnPath {
    request: std::sync::mpsc::SyncSender<()>,
    frames: std::sync::mpsc::Receiver<io::Result<Frame>>,
}
impl ReturnPath {
    fn new(mut link: Link) -> Result<Self> {
        let (request, commands) = std::sync::mpsc::sync_channel(1);
        let (sender, frames) = std::sync::mpsc::sync_channel(1);
        rpc(std::thread::Builder::new()
            .name("nano-ring-return".into())
            .spawn(move || {
                #[cfg(target_os = "linux")]
                if let Ok(Some(mask)) = crate::affinity::Mask::io() {
                    let _ = mask.pin();
                }
                while commands.recv().is_ok() {
                    let frame = link.recv();
                    let done = matches!(frame, Err(_) | Ok(Close));
                    if sender.send(frame).is_err() || done {
                        break;
                    }
                }
            }))?;
        Ok(Self { request, frames })
    }
    fn expect_frame(&self) -> Result<()> {
        self.request
            .send(())
            .map_err(|_| "ring return link closed".into())
    }
    fn recv(&self) -> io::Result<Frame> {
        self.frames
            .recv()
            .map_err(|_| io::ErrorKind::UnexpectedEof)?
    }
}

pub struct Ring {
    node: RingNode,
    incoming: ReturnPath,
    outgoing: Link,
    counters: Counters,
    epoch: u32,
    seq: u32,
    valid: bool,
    ahead: Ahead,
}

impl Ring {
    /// Outgoing edge telemetry after the authenticated layout exchange.
    pub fn transport(&self) -> (&'static str, Option<u64>) {
        (
            self.outgoing.mesh_transport_kind(),
            self.outgoing.mesh_transport_rtt_us(),
        )
    }
    pub fn counters(&self) -> Counters {
        self.counters
    }
    pub fn tokens(&self) -> &[u32] {
        self.node.engine.tokens()
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        self.node.engine.check(prompt)?;
        let mut last = vec![];
        for chunk in prompt.chunks(8) {
            let (_, rows) = self.run(chunk, None, true)?;
            last = rows.into_iter().last().unwrap();
        }
        Ok(last)
    }

    /// Draft locally with MTP, then predict one continuation from recent history.
    pub fn step(&mut self, seed: u32, limit: usize) -> Result<(usize, u32)> {
        require(self.valid && limit > 0)?;
        let e = &mut self.node.engine;
        e.check(&[seed])?;
        let room = limit.min(e.ctx - e.tokens.len());
        let draft = compute(e, |e, cache| e.propose(cache, seed, &[], (room - 1).min(3)))?;
        let child = [predict(e.tokens(), &draft)];
        self.greedy(&draft, (draft.len() < room).then_some(&child))
    }

    /// The first input is authoritative. All later inputs, including
    /// the child's seed, must be verified by the strict target.
    pub fn greedy(&mut self, inputs: &[u32], child: Option<&[u32]>) -> Result<(usize, u32)> {
        Ok(self.run(inputs, child, false)?.0)
    }

    fn launch(&mut self, inputs: &[u32], parent: u32, offset: usize) -> Result<(Tag, Pending)> {
        let tag = Tag::next(
            &mut self.seq,
            parent,
            self.epoch,
            self.node.engine.tokens.len() + offset,
        )?;
        let split = self.node.cuts[0];
        let e = &mut self.node.engine;
        let (pending, streams, _) = if parent == 0 {
            first_stage(e, inputs, split)?
        } else {
            self.ahead.extend(e, inputs, split)?
        };
        tag.send(&mut self.outgoing, inputs, streams)?;
        self.incoming.expect_frame()?;
        self.counters.mesh_wavefront_waves_sent += 1;
        self.counters.mesh_wavefront_ring_hops += self.node.cuts.len() as u64;
        Ok((tag, pending))
    }

    fn finish(
        &mut self,
        tag: Tag,
        mut p: Pending,
        prompt: bool,
        seed: Option<u32>,
    ) -> Result<((usize, u32), Batch, bool)> {
        let e = &mut self.node.engine;
        let (tokens, mut streams) = tag.read(e, rpc(self.incoming.recv())?)?;
        require(tokens == p.tokens)?;
        let split = *self.node.cuts.last().unwrap();
        let mut tail = verify(e, tokens, &mut streams, split..40)?;
        p.journal[split..].swap_with_slice(&mut tail.journal[split..]);
        p.hidden = tail.hidden;
        let (rows, _) = project(
            e,
            &p.hidden,
            if prompt { Output::Last } else { Output::All },
        )?;
        let ids: Vec<_> = rows.iter().map(|r| winner(r)).collect();
        let (keep, next) = if prompt {
            (p.tokens.len(), ids[0])
        } else {
            decision(&p.tokens, &ids)
        };
        let promote = keep == p.tokens.len() && seed == Some(next);
        settle(e, p, keep)?;
        rpc(self.outgoing.send(Resolve {
            id: tag.id,
            epoch: self.epoch,
            keep: keep as u32,
            promote,
        }))?;
        Ok(((keep, next), rows, promote))
    }

    fn run(
        &mut self,
        inputs: &[u32],
        child: Option<&[u32]>,
        prompt: bool,
    ) -> Result<((usize, u32), Batch)> {
        require(self.valid && inputs.len() <= 8)?;
        let e = &self.node.engine;
        e.check(inputs)?;
        if let Some(c) = child {
            e.check(c)?;
            require(c.len() <= 8 && e.tokens.len() + inputs.len() + c.len() <= e.ctx)?;
        }
        self.valid = false;

        let (tag, parent) = self.launch(inputs, 0, 0)?;
        let pending = child
            .map(|c| self.launch(c, tag.id, inputs.len()))
            .transpose()?;
        let ((mut keep, mut next), mut rows, promote) =
            self.finish(tag, parent, prompt, child.map(|c| c[0]))?;
        if let Some((tag, p)) = pending {
            let e = &mut self.node.engine;
            if promote {
                std::mem::swap(&mut self.ahead.spare, &mut e.scratch);
                let ((n, id), more, _) = self.finish(tag, p, false, None)?;
                rows.extend(more);
                keep += n;
                next = id;
                self.counters.mesh_wavefront_promoted += 1;
            } else {
                e.truncate(e.tokens.len());
                let (tokens, _) = tag.read(e, rpc(self.incoming.recv())?)?;
                require(tokens == p.tokens)?;
                self.epoch += 1;
                self.counters.mesh_wavefront_cancelled += 1;
            }
        }
        self.valid = true;
        Ok(((keep, next), rows))
    }
    pub fn close(mut self) -> Result<()> {
        require(self.valid)?;
        rpc(self.outgoing.send(Close))?;
        self.incoming.expect_frame()?;
        require(rpc(self.incoming.recv())? == Close)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Read, Write},
        os::unix::net::UnixStream,
        thread,
        time::Duration,
    };

    struct Hop(UnixStream, Duration);
    impl Read for Hop {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            self.0.read(b)
        }
    }
    impl Write for Hop {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            if b.len() > 256 {
                thread::sleep(self.1)
            }
            self.0.write(b)
        }
        fn flush(&mut self) -> io::Result<()> {
            self.0.flush()
        }
    }

    fn cluster(
        path: &Path,
        s: Shape,
        cuts: &[usize],
        delay: Duration,
    ) -> (Ring, Vec<thread::JoinHandle<Result<()>>>) {
        let node = |rank| {
            RingNode::load(
                path,
                32,
                32 << 30,
                cuts,
                rank,
                s,
                weights::DenseQuantMode::Bf16,
            )
            .unwrap()
        };
        let edge = |i| {
            let (a, b) = UnixStream::pair().unwrap();
            (
                Link::new(Hop(a, delay), [i; 32], false),
                Link::new(b, [i; 32], true),
            )
        };
        let (out, mut incoming) = edge(0);
        let mut threads = vec![];
        for i in 1..cuts.len() {
            let worker = node(i);
            let (next, rx) = edge(i as u8);
            threads.push(thread::spawn(move || worker.serve(incoming, next)));
            incoming = rx;
        }
        (node(0).connect(out, incoming).unwrap(), threads)
    }

    fn bits(row: &Row) -> Vec<u32> {
        row.iter().map(|x| x.to_bits()).collect()
    }
    #[test]
    fn mesh_rejects_stale_waves() {
        let dir = tempfile::tempdir().unwrap();
        let plain = mini::stage_fixture(&dir.path().join("nano.gguf"));
        let tag = Tag {
            id: 7,
            parent: 6,
            epoch: 3,
            base: 5,
        };
        for (id, parent, epoch, base) in [(6, 6, 3, 5), (7, 0, 3, 5), (7, 6, 2, 5), (7, 6, 3, 4)] {
            let wave = Wave {
                id,
                parent,
                epoch,
                base,
                tokens: vec![1],
                wide: vec![0.; 3 * plain.graph.s.d],
            };
            assert!(tag.read(&plain, wave).is_err());
        }
    }
    #[test]
    fn mesh_ring_strict() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nano.gguf");
        let mut plain = mini::stage_fixture(&path);
        let prompt = [2, 3];
        let first = plain.prefill(&prompt).unwrap();
        let mut ids = vec![winner(&first)];
        let mut rows = vec![];
        for _ in 0..14 {
            let r = plain.decode(*ids.last().unwrap()).unwrap();
            ids.push(winner(&r));
            rows.push(bits(&r));
        }
        // Cross-check the same full vocabulary against the original
        // synchronous two-node LayerSplit before testing pipelined schedules.
        let load = |worker| {
            Node::load(
                &path,
                32,
                32 << 30,
                LayerSplit { split: 20 },
                worker,
                plain.graph.s,
                weights::DenseQuantMode::Bf16,
            )
            .unwrap()
        };
        let mut coordinator = load(false);
        let mut worker = load(true);
        let (a, b) = UnixStream::pair().unwrap();
        let task = thread::spawn(move || worker.serve(Link::new(b, [42; 32], true)));
        let mut fleet = coordinator.connect(Link::new(a, [42; 32], false)).unwrap();
        assert_eq!(bits(&fleet.prefill(&prompt).unwrap()), bits(&first));
        for (&id, row) in ids.iter().zip(&rows) {
            assert_eq!(&bits(&fleet.verify(&[id]).unwrap()[0]), row);
            fleet.commit(1).unwrap();
        }
        fleet.close().unwrap();
        task.join().unwrap().unwrap();
        drop(coordinator);
        let vocab = plain.graph.s.vocab as u32;
        let wrong = |t| (t + 1) % vocab;
        for cuts in [&[10, 30][..], &[7, 21, 33], &[4, 12, 20, 28, 36]] {
            let (mut ring, threads) = cluster(&path, plain.graph.s, cuts, Duration::ZERO);
            assert_eq!(bits(&ring.prefill(&prompt).unwrap()), bits(&first));
            let mut pos = 0;
            for (parent, child, keep) in [
                (ids[..3].to_vec(), ids[3..5].to_vec(), 5),
                (vec![ids[5], ids[6], wrong(ids[7]), ids[8]], vec![ids[9]], 2),
                (ids[7..9].to_vec(), vec![wrong(ids[9])], 2),
                (ids[9..11].to_vec(), vec![ids[11], wrong(ids[12])], 3),
                (ids[12..13].to_vec(), vec![ids[13]], 2),
            ] {
                let (decision, actual) = ring.run(&parent, Some(&child), false).unwrap();
                assert_eq!(decision, (keep, ids[pos + keep]));
                assert_eq!(
                    actual[..keep].iter().map(bits).collect::<Vec<_>>(),
                    rows[pos..pos + keep]
                );
                pos += keep;
                assert_eq!(&ring.tokens()[2..], &ids[..pos]);
            }
            let c = ring.counters();
            assert_eq!(c.mesh_wavefront_promoted, 3);
            assert_eq!(c.mesh_wavefront_cancelled, 2);
            assert_eq!(c.mesh_wavefront_ring_hops, 11 * cuts.len() as u64);
            let (n, next) = ring.step(ids[pos], 3).unwrap();
            assert!((1..=3).contains(&n));
            let mut seed = ids[pos];
            plain.reset();
            plain.prefill(&prompt).unwrap();
            for &token in &ids[..pos] {
                plain.decode(token).unwrap();
            }
            for &token in &ring.tokens()[prompt.len() + pos..] {
                assert_eq!(token, seed);
                seed = winner(&plain.decode(token).unwrap());
            }
            assert_eq!(seed, next);
            ring.close().unwrap();
            for t in threads {
                t.join().unwrap().unwrap()
            }
        }
    }

    #[test]
    #[ignore = "wall clock benchmark, run in isolation"]
    fn mesh_wavefront_rtt() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nano.gguf");
        let mut plain = mini::stage_fixture(&path);
        let mut ids = vec![winner(&plain.prefill(&[2, 3]).unwrap())];
        for i in 0..24 {
            ids.push(winner(&plain.decode(ids[i]).unwrap()))
        }
        let run = |pipeline| {
            let (mut ring, threads) = cluster(
                &path,
                plain.graph.s,
                &[4, 12, 20, 28, 36],
                Duration::from_millis(2),
            );
            ring.prefill(&[2, 3]).unwrap();
            let start = Instant::now();
            for i in (0..24).step_by(2) {
                if pipeline {
                    assert_eq!(
                        ring.greedy(&ids[i..i + 1], Some(&ids[i + 1..i + 2]))
                            .unwrap(),
                        (2, ids[i + 2])
                    );
                } else {
                    for j in i..i + 2 {
                        assert_eq!(ring.greedy(&ids[j..j + 1], None).unwrap(), (1, ids[j + 1]))
                    }
                }
            }
            let elapsed = start.elapsed().as_secs_f64();
            ring.close().unwrap();
            for t in threads {
                t.join().unwrap().unwrap()
            }
            24. / elapsed
        };
        let serial = run(false);
        let piped = run(true);
        println!(
            "5 nodes, 2 ms/activation hop, 24 tokens: {serial:.2} -> {piped:.2} tok/s, {:.3}x",
            piped / serial
        );
        assert!(piped > serial);
    }
}
