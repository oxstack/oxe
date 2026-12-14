use super::*;

pub const ROW_LIMIT: usize = 512;
pub const BLOCK_LIMIT: usize = 16;
pub const LANE_LIMIT: usize = 16;
pub const X_BYTES: usize = (16 + LANE_LIMIT * BLOCK_LIMIT * 292).next_multiple_of(4096);
const KERNEL: Kernel = Kernel {
    lengths: [
        X_BYTES,
        ROW_LIMIT * BLOCK_LIMIT * 210,
        ROW_LIMIT * LANE_LIMIT * BLOCK_LIMIT * 9 * 4,
    ],
    code: include_bytes!(concat!(env!("OUT_DIR"), "/mixed.spv")),
    // Four Y workgroups per lane, matching mixed.comp.
    groups: Some([ROW_LIMIT as u32 / 64, LANE_LIMIT as u32 * 4]),
    cache_readback: true,
    ffn: false,
};

pub struct Mixed(Queue);
impl Mixed {
    pub fn open(mut dma: Option<MutableMemory>) -> R<Self> {
        if dma
            .as_mut()
            .is_some_and(|m| m.as_mut_bytes().len() != X_BYTES)
        {
            return Err("activation allocation size".into());
        }
        // SAFETY: fixed-size bindings validated against the shader below.
        unsafe { Queue::init(dma.map(External::Activations), KERNEL) }
            .map(Self)
            .map_err(|e| format!("Mixed Vulkan: {e:?}"))
    }

    /// Each Q8_K activation is one complete, contiguous lane.
    pub fn dots(
        &mut self,
        q4: bool,
        rows: usize,
        nb: usize,
        weights: &[u8],
        acts: &[&[u8]],
    ) -> R<&[i32]> {
        let q = &mut self.0;
        if q.failed
            || !(1..=BLOCK_LIMIT).contains(&nb)
            || !(1..=ROW_LIMIT).contains(&rows)
            || !rows.is_multiple_of(8)
            || !(1..=LANE_LIMIT).contains(&acts.len())
            || weights.len() != rows * nb * (if q4 { 144 } else { 210 })
            || acts.iter().any(|x| x.len() != nb * 292)
        {
            return Err("invalid Mixed dispatch".into());
        }
        let fill = |dst: &mut [u8]| {
            for (d, n) in
                dst[..16]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip([rows, acts.len(), nb, q4 as usize])
            {
                d.copy_from_slice(&(n as u32).to_le_bytes());
            }
            for (d, x) in dst[16..].chunks_exact_mut(nb * 292).zip(acts) {
                d.copy_from_slice(x);
            }
        };
        match &mut q.shared {
            Some(External::Activations(m)) => {
                sync(m.as_fd(), 2)?;
                fill(m.as_mut_bytes());
                sync(m.as_fd(), 6)?;
            }
            None => {
                // SAFETY: exclusive coherent mapping, previous fence complete.
                fill(unsafe {
                    std::slice::from_raw_parts_mut(q.buffers[0].mapped.unwrap().as_ptr(), X_BYTES)
                });
            }
            #[cfg(feature = "suffix")]
            _ => unreachable!(),
        }
        q.write(1, weights);
        q.dispatch()?;
        // SAFETY: fence complete. All rows*lanes*nb words were written.
        Ok(unsafe {
            std::slice::from_raw_parts(
                q.buffers[2].mapped.unwrap().as_ptr().cast(),
                rows * acts.len() * nb * (if q4 { 9 } else { 1 }),
            )
        })
    }
}

const MAX: usize = 2048;
const ARENA: usize = 64 << 20;
struct Panel {
    offset: usize,
    rows: usize,
    nb: usize,
    q4: bool,
}

/// Dense prefill queue. Panel indices live until this queue is dropped.
pub struct Prefill {
    queue: Queue,
    panels: Vec<Panel>,
    used: usize,
    pending: usize,
}
impl Prefill {
    pub fn open() -> R<Self> {
        let kernel = Kernel {
            lengths: [32 + MAX * BLOCK_LIMIT * 292, ARENA, MAX * MAX * 4],
            code: include_bytes!(concat!(env!("OUT_DIR"), "/dense.spv")),
            groups: None,
            cache_readback: true,
            ffn: false,
        };
        // SAFETY: shader dimensions are limited by upload and submit.
        let queue = unsafe { Queue::init(None, kernel) }.map_err(|e| format!("prefill: {e:?}"))?;
        Ok(Self {
            queue,
            panels: vec![],
            used: 0,
            pending: 0,
        })
    }
    pub fn upload(&mut self, q4: bool, rows: usize, nb: usize, w: &[u8]) -> Option<usize> {
        if self.queue.failed
            || self.panels.len() >= 512
            || !(8..=MAX).contains(&rows)
            || !rows.is_multiple_of(8)
            || !(1..=BLOCK_LIMIT).contains(&nb)
            || w.len() != rows * nb * if q4 { 144 } else { 210 }
            || w.len() > ARENA - self.used
        {
            return None;
        }
        // SAFETY: no work in flight and the append fits the mapped arena.
        unsafe {
            std::ptr::copy_nonoverlapping(
                w.as_ptr(),
                self.queue.buffers[1].mapped?.as_ptr().add(self.used),
                w.len(),
            )
        };
        self.panels.push(Panel {
            offset: self.used / 4,
            rows,
            nb,
            q4,
        });
        self.used += w.len();
        Some(self.panels.len() - 1)
    }
    /// Input is dense Q8_Kx4, including the interleaved 16-element sums.
    pub fn submit(&mut self, id: usize, m: usize, x: &[u8]) -> R<()> {
        let p = self.panels.get(id).ok_or("unknown panel")?;
        if self.queue.failed
            || !(4..=MAX).contains(&m)
            || !m.is_multiple_of(4)
            || x.len() != m * p.nb * 292
        {
            return Err("bad prefill submit".into());
        }
        // SAFETY: the header and checked activation span fit binding zero.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                self.queue.buffers[0].mapped.unwrap().as_ptr(),
                32 + x.len(),
            )
        };
        // Dispatch is bounded by 16 x 512 groups, even for the largest panel.
        for (d, v) in dst[..32].as_chunks_mut::<4>().0.iter_mut().zip([
            p.rows.div_ceil(128),
            m / 4,
            1,
            p.rows,
            m,
            p.nb,
            p.q4 as usize,
            p.offset,
        ]) {
            d.copy_from_slice(&(v as u32).to_le_bytes());
        }
        dst[32..].copy_from_slice(x);
        self.queue.submit()?;
        self.pending = m * p.rows;
        Ok(())
    }
    pub fn join(&mut self) -> R<&[f32]> {
        let len = std::mem::take(&mut self.pending);
        if len == 0 {
            return Err("no prefill submission".into());
        }
        self.queue.wait()?;
        // SAFETY: a completed dispatch wrote exactly len contiguous floats.
        Ok(unsafe {
            std::slice::from_raw_parts(self.queue.buffers[2].mapped.unwrap().as_ptr().cast(), len)
        })
    }
}

#[cfg(test)]
#[test]
fn no_driver_falls_back() {
    // Only this child sees an empty driver list. Other Vulkan tests can
    // run concurrently without observing a process-wide env mutation.
    let missing = "/dev/null/oxe-no-icd.json";
    if std::env::var("VK_DRIVER_FILES").as_deref() == Ok(missing) {
        assert!(Mixed::open(None).is_err());
        return;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "mixed::no_driver_falls_back"])
        .env("VK_DRIVER_FILES", missing)
        .env("VK_ICD_FILENAMES", missing)
        .status()
        .unwrap();
    assert!(status.success());
}

#[cfg(test)]
mod tests {
    use super::*;

    include!("oracle.rs");

    #[test]
    #[ignore = "requires a Vulkan 1.3 integer-dot driver"]
    fn mixed_device_differential() {
        let mut gpu = Mixed::open(None).unwrap();
        let mut state = 123456789u32;
        let mut bytes = |n: usize| {
            (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    state as u8
                })
                .collect::<Vec<_>>()
        };
        let qwen = [1, 8, 16, 64]
            .into_iter()
            .flat_map(|m| [(false, 512, m, 8), (true, 512, m, 8)]);
        for (q4, rows, lanes, nb) in [
            (true, 24, 8, 3),
            (true, 512, 1, 8),
            (false, 512, 1, 8),
            (true, 512, 8, 8),
            (false, 512, 8, 8),
            (false, 512, 16, 16),
            (true, 512, 16, 16),
            (false, 8, 9, 1),
        ]
        .into_iter()
        .chain(qwen)
        {
            let group = if q4 { 1152 } else { 1680 };
            let w = bytes(rows / 8 * nb * group);
            let x = bytes(lanes * nb * 292);
            let acts = x.chunks_exact(nb * 292).collect::<Vec<_>>();
            for batch in acts.chunks(LANE_LIMIT) {
                let got = gpu.dots(q4, rows, nb, &w, batch).unwrap();
                let mut it = got.iter();
                for a in batch {
                    for r in 0..rows {
                        for b in 0..nb {
                            let block = &w[(r / 8 * nb + b) * group..];
                            for value in oracle(q4, block, &a[b * 292..], r % 8) {
                                assert_eq!(it.next(), Some(&value), "q4={q4} row={r} block={b}");
                            }
                        }
                    }
                }
                assert_eq!(it.next(), None);
            }
        }
    }
}
