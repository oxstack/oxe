//! HWX task streams in the Linux ANEC envelope. Only fixed, measured
//! geometries are encoded. See README for field and golden hash provenance.
use super::{Chip, Program};

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

// Kernel DMA has an implicit zero base, followed by 15 offsets and 16 lengths.
fn planes(size: u32) -> [u32; 31] {
    std::array::from_fn(|i| if i < 15 { (i as u32 + 1) * size } else { size })
}

fn h13() -> Vec<u32> {
    // FIFO header. The driver gets a separate bootstrap with NID 64.
    let mut t = vec![0; 10];
    t[0] = 0x240 << 16;
    t[2] = 0x422;
    t[4] = 0xfff86a;
    t[6] = 0x30009800;
    t[8] = 0x5024025;
    t[9] = 0x21;
    let mut write = |addr: u32, data: &[u32]| {
        t.push(addr | ((data.len() as u32 - 1) << 26));
        t.extend(data);
    };
    let mut dma = [0; 62];
    dma[0] = 64;
    dma[2..18].fill(129);
    dma[19..50].copy_from_slice(&planes(32768));
    dma[50..54].fill(128);
    write(0x1f800, &dma);
    let unit = 1 << 16 | 1;
    let mut ne = [0; 16];
    ne[..7].copy_from_slice(&[unit, 1, 34, 512, 512, unit, 1]);
    ne[7] = 0x5000b421;
    ne[8] = 0x2041;
    ne[9] = unit;
    ne[10] = 1;
    ne[13] = 0x244405;
    ne[14] = 1 << 20;
    write(0, &ne);
    let mut src = [0; 28];
    src[0] = 0x33881;
    src[1] = 0x8880;
    src[3..6].copy_from_slice(&[64, 64, 512 * 64]);
    src[14] = 0x1002031;
    src[16] = 256;
    write(0x13800, &src);
    let mut tile = [0; 18];
    for (base, offset) in [(1, 0x2030), (12, 0x2020)] {
        tile[base] = 0x500172;
        tile[base + 2..base + 6].copy_from_slice(&[16, offset, 8192, 8192]);
    }
    tile[13] = 0x2030;
    write(0x4800, &tile);
    write(0x8800, &[0; 4]);
    write(0xc800, &[130, 0x101c00, 0, 0, 0x3c00]);
    write(0x17800, &[193, 0, 64, 64, 512 * 64, 0, 0x1302031]);
    t
}

#[derive(Default)]
struct Task(Vec<u32>);
impl Task {
    fn scatter(&mut self, base: u32, mask: u16, data: &[u32]) {
        assert_eq!(mask.count_ones() as usize + 1, data.len());
        self.0.push(1 << 31 | u32::from(mask) << 15 | base);
        self.0.extend(data);
    }
    fn dense(&mut self, base: u32, data: &[u32]) {
        self.0.push((data.len() as u32 - 1) << 15 | base);
        self.0.extend(data);
    }
    fn append(
        self,
        stream: &mut Vec<u32>,
        id: u32,
        flags: u32,
        units: u32,
        control: u32,
        pages: u32,
    ) {
        stream.resize(stream.len().next_multiple_of(4), 0);
        let words = self.0.len() as u32 + 8;
        stream.extend([
            words << 16 | id,
            flags,
            units,
            0,
            control,
            0,
            pages,
            5 << 16 | 1,
        ]);
        stream.extend(self.0);
    }
}

fn h14(p: &Program, dynamic: bool) -> Vec<u32> {
    let m = p.rows as u32;
    let d = p.width as u32;
    // Transpose dense rows into channel-major SRAM. Larger spatial
    // blocks use an extra 16 bytes per channel for bank spacing.
    let (mode, groups, transform, stride) = match m {
        1 | 7 | 8 => (0, 1, 0x10230301, 16),
        32 => (1, 2, 0x30230301, 80),
        64 => (2, 4, 0x30220201, 144),
        256 => (3, 8, 0x30210101, 528),
        _ => unreachable!(),
    };
    let scratch = d * stride;
    let pages = (1 << scratch.div_ceil(65536)) - 1;
    // Approximate scheduling hints in 16 KiB transfer units. The legacy
    // 1x256 task retains its minimum hint of three.
    let stage_cost = (m * d / 16384).saturating_sub(1);
    let n = p.panel() as u32;
    let outputs = p.output_width() as u32;
    let dot_cost = (n * (d + m) / 17_000).max(3);
    let pitch = 2 * d;
    let span = 256 * m;
    let mut stream = vec![0; 4]; // empty leading frame
    let mut stage = Task::default();
    let row = 1 << 16 | d;
    stage.scatter(
        0,
        0x665c,
        &[
            row,
            m,
            m,
            row,
            mode,
            (groups << 16) | 0x4001,
            1,
            transform,
            1 << 20,
        ],
    );
    if m == 1 {
        stage.scatter(0x440, 2, &[0xe21, 206]);
    } else {
        stage.scatter(0x440, 0x42, &[0xe21, 206, pitch]);
    }
    stage.dense(0x454, &[0x1002031]);
    stage.scatter(
        0x141,
        0x141f,
        &[0x500172, scratch, 256, span, span, span, 0x500170, stride],
    );
    stage.scatter(0x341, 4, &[0x101c0c, 0x3c00]);
    // BAR relocations carry the slot above the dense count.
    stage.dense(0x444 | 0x22800000, &[0; 2]);
    stage.append(&mut stream, 0, stage_cost, 8, 0x68, pages);
    // One stage feeds all output panels. Each panel has its own
    // KDMA base and writes a disjoint slice of every output row.
    for i in 0..outputs / n {
        let last = i + 1 == outputs / n;
        let mut dot = Task::default();
        let mut dma = [0x10021; 12];
        dma[0] = ((2 + i) << 16) | if last { 0x2c0 } else { 0x240 };
        dot.scatter(0x640, 0xffe0, &dma);
        dot.dense(0x651, &[0x10021; 5]);
        dot.dense(0x657, &planes(d * n / 8));
        let unit = 1 << 16 | m;
        let kernel = if m > 64 || d >= 1024 {
            0x10200001
        } else {
            0x10200005
        };
        dot.scatter(0, 0x645c, &[unit, d, n, unit, 4, 1, kernel, 1 << 20]);
        dot.scatter(0x141, 0xc02, &[0x120, stride, 0x14a, scratch]);
        dot.scatter(0x341, 4, &[0x101c00, 0x3c00]);
        if m == 1 {
            dot.scatter(0x540, 128, &[0x1010e31, 0x1302031]);
        } else {
            dot.scatter(
                0x540,
                0x90,
                &[0x1010e31 + (i << 16), 2 * outputs, 0x1302031],
            );
        }
        // BAR5 contains the activation surface followed by packed KDMA panels.
        let (bar, base) = if dynamic {
            (5, p.surface_size() as u32)
        } else {
            (1, 0)
        };
        dot.dense(0x642 | 0x20000000 | (bar << 23), &[base + 2 * i * n * d, 0]);
        dot.dense(0x542 | 0x22000000, &[2 * i * n, 0]);
        let (units, control, live) = if last {
            (34, 0xfff868, 0)
        } else {
            (0, 0xfff800, pages)
        };
        dot.append(&mut stream, i + 1, dot_cost, units, control, live);
    }
    stream
}

impl Program {
    fn task_count(&self) -> u32 {
        1 + (self.output_width() / self.panel()) as u32
    }
    pub fn anec(&self) -> Vec<u8> {
        let (tasks, first, count, align, shape) = match self.chip {
            Chip::H13 => (h13(), 157, 1, 16, [1, 512, 1, 1, 64, 64]),
            Chip::H14 => {
                let d = self.width as u32;
                let m = self.rows as u32;
                (
                    h14(self, false),
                    38 + u32::from(m > 1),
                    self.task_count(),
                    64,
                    [1, 1, m, d, 2 * m * d, 2 * d],
                )
            }
        };
        let offset = (tasks.len() * 4).next_multiple_of(align);
        let size = offset + self.packed().len() * 2;
        let mut header = [0u32; 1024];
        header[0] = size as u32;
        header[2] = first * 4;
        header[3] = count;
        header[4] = tasks.len() as u32 * 4;
        header[6] = (size - offset) as u32;
        header[8..10].fill(1);
        header[10] = size.div_ceil(16384) as u32;
        for channel in [4, 5] {
            header[10 + channel] = (self.surface_size() / 16384) as u32;
            for (i, value) in shape.iter().enumerate() {
                header[42 + channel * 12 + i * 2] = *value;
            }
        }
        let mut image = bytes(&header);
        image.extend(bytes(&tasks));
        image.resize(4096 + offset, 0);
        image.extend(self.packed().iter().flat_map(|w| w.to_le_bytes()));
        image
    }
}

/// H14 firmware load records, including the three BAR bindings.
pub fn sections(p: &Program) -> Option<[(u32, Vec<u8>); 6]> {
    records(p, false)
}

pub(crate) fn records(p: &Program, dynamic: bool) -> Option<[(u32, Vec<u8>); 6]> {
    if p.chip != Chip::H14 {
        return None;
    }
    let mut generic = vec![0; 130];
    generic[0] = 1;
    generic[1] = 16;
    generic[129] = 2;
    for (id, dir) in [(5, 0), (4, 1)] {
        generic.extend([
            1,
            id,
            dir,
            0,
            dir + 1,
            0,
            0,
            0,
            (p.surface_size()
                + if dynamic && id == 5 {
                    p.packed().len() * 2
                } else {
                    0
                }) as u32,
            0,
            65535,
            0,
        ]);
    }
    let mut op = vec![1, 0, 0, 3];
    for (slot, tag) in [(1, 2), (4, 4), (5, 5)] {
        op.extend([slot, tag]);
    }
    op.resize(260, 0);
    let procedure = [1, 0, 24, 0, 32, 0, 1, 3, 0, 0, 1, 0, u32::MAX, 4];
    let desc = bytes(&h14(p, dynamic));
    let props = [1, 0, 0, p.task_count(), 0, 0, 0, 0, desc.len() as u32, 0];
    let weights = if dynamic {
        vec![0; 16384]
    } else {
        p.packed().iter().flat_map(|w| w.to_le_bytes()).collect()
    };
    Some([
        (1, bytes(&generic)),
        (2, weights),
        (3, desc),
        (4, bytes(&op)),
        (5, bytes(&procedure)),
        (7, bytes(&props)),
    ])
}
