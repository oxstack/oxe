//! Linux DRM. Each resident owns a file description, including all of its
//! BO handles. Closing the description reclaims handles even on partial loads.
use super::*;
use memmap2::{MmapMut, MmapOptions};
use std::{
    fs::{self, File},
    os::fd::AsRawFd,
    path::Path,
};

macro_rules! record {
    ($name:ident $nr:literal { $($field:ident:$ty:ty),* })=>{
        #[repr(C)]
        #[derive(Default)]
        struct $name { $($field:$ty),* }
        impl $name {
            const REQUEST:u32=0xc000_6400 | (size_of::<Self>() as u32)<<16 | $nr;
            fn call(&mut self,file:&File)->io::Result<()>{
                // SAFETY: _IOWR size comes from the same repr(C) record. Only
                // private constructors supply pointers, live through this call.
                let result=unsafe{libc::ioctl(file.as_raw_fd(),Self::REQUEST as _,self as *mut Self)};
                if result<0 {Err(io::Error::last_os_error())}else{Ok(())}
            }
        }
    }
}
record!(Version 0 {major:i32,minor:i32,patch:i32,name_len:usize,name:usize,date_len:usize,date:usize,desc_len:usize,desc:usize});
record!(Caps 0x40 {flags:u32,size:u32,abi:u32,family:u32,section:u32,bind:u32,io:u32,pad:u32});
record!(Alloc 0x41 {handle:u32,pad:u32,size:u64,offset:u64});
record!(Submit 0x43 {bytes:u64,count:u32,first:u32,handles:[u32;32],bootstrap:u32,pad:u32});
record!(Load 0x44 {sections:u64,binds:u64,nsections:u32,nbinds:u32,program:u32,pad:u32});
record!(Create 0x45 {program:u32,procedure:u32});
record!(Exec 0x46 {program:u32,procedure:u32,priority:u32,timeout:u32,count:u32,batch:u32,bindings:u64});
record!(Release 0x49 {program:u32,pad:u32,held:u32});

#[repr(C)]
struct Section {
    id: u32,
    handle: u32,
    size: u64,
    offset: u64,
}
#[repr(C)]
struct Bind {
    id: u32,
    handle: u32,
    dir: u32,
    pad: u32,
    size: u64,
}
#[repr(C)]
struct Port {
    id: u32,
    handle: u32,
    dir: u32,
    flags: u32,
    reserved: u64,
    size: u64,
}

fn identify(file: &File) -> io::Result<(Chip, bool)> {
    let mut name = [0u8; 16];
    let mut v = Version {
        name_len: name.len(),
        name: name.as_mut_ptr() as usize,
        ..Default::default()
    };
    v.call(file)?;
    if !matches!(name.get(..v.name_len), Some(b"ane" | b"ane_t6021")) {
        return Err(invalid());
    }
    let chip = match v.major {
        1 => Chip::H13,
        2 => Chip::H14,
        _ => return Err(invalid()),
    };
    let mut caps = Caps::default();
    match caps.call(file) {
        Ok(())
            if caps.size >= 32
                && caps.abi == v.major as u32
                && match chip {
                    Chip::H13 => caps.family == 13,
                    Chip::H14 => {
                        caps.family == 14 && (caps.section, caps.bind, caps.io) == (24, 24, 32)
                    }
                } =>
        {
            Ok((chip, true))
        }
        Ok(()) => Err(invalid()),
        // The out-of-tree ABI predates GET_CAPS.
        Err(e) if matches!(e.raw_os_error(), Some(libc::ENOTTY | libc::EINVAL)) => {
            Ok((chip, false))
        }
        Err(e) => Err(e),
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn nodes() -> impl Iterator<Item = std::path::PathBuf> {
    std::iter::empty()
}

#[cfg(target_arch = "aarch64")]
fn nodes() -> impl Iterator<Item = std::path::PathBuf> {
    fs::read_dir("/dev/accel")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            entry
                .file_name()
                .to_str()?
                .strip_prefix("accel")?
                .parse::<u32>()
                .ok()?;
            Some(entry.path())
        })
}

fn compatible(data: &[u8]) -> Option<&str> {
    data.split(|&b| b == 0)
        .filter_map(|s| std::str::from_utf8(s).ok())
        .find(|s| {
            matches!(
                *s,
                "apple,t8103-ane"
                    | "apple,t6000-ane"
                    | "apple,t6001-ane"
                    | "apple,t6002-ane"
                    | "apple,t8112-ane"
                    | "apple,t6020-ane"
                    | "apple,t6021-ane"
                    | "apple,t6022-ane"
            )
        })
}

/// Read-only diagnostics. Never allocate a BO, load firmware or submit.
pub fn probe() -> (String, bool) {
    let mut status = String::from("Apple ANE");
    for node in fs::read_dir("/proc/device-tree/soc")
        .into_iter()
        .flatten()
        .flatten()
    {
        if !node.file_name().to_string_lossy().starts_with("ane@") {
            continue;
        }
        let path = node.path();
        let data = fs::read(path.join("compatible")).unwrap_or_default();
        if let Some(s) = compatible(&data) {
            status.push_str(&format!(" {s}"));
            if fs::read(path.join("status")).is_ok_and(|s| s.starts_with(b"disabled")) {
                status.push_str(" disabled")
            }
        }
    }
    for driver in ["ane", "ane_t6021"] {
        let dir = Path::new("/sys/bus/platform/drivers").join(driver);
        if fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().ends_with(".ane"))
        {
            status.push_str(&format!(" {driver} bound"));
        } else if Path::new("/sys/module").join(driver).exists() {
            status.push_str(&format!(" {driver} loaded"))
        }
    }
    if status.contains("apple,t8112-ane")
        && !Path::new("/lib/firmware/apple/ane/h14_ane_fw_bia_j4xx.macho").exists()
    {
        status.push_str(" (H14 firmware file absent)");
    }
    let mut reason = "no accel node".to_string();
    for path in nodes() {
        match File::open(&path).and_then(|f| identify(&f)) {
            Ok((chip, _)) => {
                return (
                    format!("{status} {chip:?} {} DRM accessible", path.display()),
                    true,
                )
            }
            Err(e) => reason = format!("no accessible ANE DRM ({e})"),
        }
    }
    (format!("{status} ({reason})"), false)
}

struct Bo {
    handle: u32,
    map: MmapMut,
}
impl Bo {
    fn new(file: &File, size: usize) -> io::Result<Self> {
        let mut a = Alloc {
            size: size as u64,
            ..Default::default()
        };
        a.call(file)?;
        // SAFETY: fresh private BO mapped only once at the driver's offset.
        // No slices escape the synchronous CPU access windows between submits.
        let map = unsafe {
            MmapOptions::new()
                .offset(a.offset)
                .len(size)
                .map_mut(file)?
        };
        Ok(Self {
            handle: a.handle,
            map,
        })
    }
}

enum Command {
    Direct(Box<Submit>),
    Firmware(Create, [Port; 2]),
}
struct Resident {
    weights: Arc<[f16]>,
    input: Bo,
    output: Bo,
    _resources: Vec<Bo>,
    command: Command,
    aurora: bool,
    file: File,
}
impl Drop for Resident {
    fn drop(&mut self) {
        if let Command::Firmware(c, _) = &self.command {
            if !self.aurora {
                let _ = Release {
                    program: c.program,
                    ..Default::default()
                }
                .call(&self.file);
            }
        }
    }
}

impl Resident {
    fn mapped_bytes(&self) -> usize {
        self.input.map.len()
            + self.output.map.len()
            + self._resources.iter().map(|bo| bo.map.len()).sum::<usize>()
    }
    fn load(file: File, aurora: bool, p: &Program) -> io::Result<Self> {
        Self::build(file, aurora, p, false, None)
    }
    fn build(
        file: File,
        aurora: bool,
        p: &Program,
        dynamic: bool,
        graph: Option<&super::graph::Graph>,
    ) -> io::Result<Self> {
        let size = p.surface_size();
        let prefix = if dynamic { p.input_span() } else { size };
        let input_size = prefix + if dynamic { p.input_weights() * 2 } else { 0 };
        let guard = if p.chip == Chip::H14 { 16384 } else { 0 };
        // Published Aurora buffers are pooled by page count until a
        // firmware restart. On ENOMEM try the next larger draft input
        // allocation (including its activation prefix and guard). The
        // descriptor still exposes only the exact input span.
        let input_bytes = if graph.is_some() && p.k >= 2048 {
            input_size.max(2048 * 3072 * 2 + 49152) + guard
        } else {
            input_size + guard
        };
        let mut input = match Bo::new(&file, input_bytes) {
            Err(e) if dynamic && e.kind() == io::ErrorKind::OutOfMemory => {
                let pooled = [
                    (1024, 1024),
                    (1024, 1536),
                    (1024, 3072),
                    (2048, 2048),
                    (2048, 3072),
                    (2048, 4096),
                ]
                .map(|(k, n)| 2 * k * n + 16 * k.max(n) + guard)
                .into_iter()
                .find(|&bytes| {
                    bytes > input_bytes
                        && bytes - input_bytes <= if p.rows == 64 { 4 << 20 } else { 2 << 20 }
                });
                Bo::new(&file, pooled.ok_or(e)?)?
            }
            other => other?,
        };
        if dynamic {
            for (dst, w) in input.map[prefix..input_size]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(p.packed())
            {
                *dst = w.to_le_bytes();
            }
        }
        let output_size = if dynamic { p.output_span() } else { size };
        let mut output = Bo::new(
            &file,
            if output_size > size {
                output_size.max(2048 * 2048 * 2 + 32768) + guard
            } else {
                size + guard
            },
        )?;
        if dynamic {
            for (dst, w) in output.map[size..output_size]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&p.packed()[p.input_weights()..])
            {
                *dst = w.to_le_bytes();
            }
        }
        let mut resources = Vec::new();
        let command = if let Some(records) = hwx::load_records(p, dynamic, graph) {
            let mut sections = Vec::with_capacity(6);
            for (id, data) in records {
                let mut bo = Bo::new(&file, data.len() + guard)?;
                bo.map[..data.len()].copy_from_slice(&data);
                sections.push(Section {
                    id,
                    handle: bo.handle,
                    size: data.len() as u64,
                    offset: 0,
                });
                resources.push(bo);
            }
            let binds =
                [(5, input.handle, 0), (4, output.handle, 1)].map(|(id, handle, dir)| Bind {
                    id,
                    handle,
                    dir,
                    pad: 0,
                    size: if id == 5 { input_size } else { output_size } as u64,
                });
            let mut load = Load {
                sections: sections.as_ptr() as u64,
                binds: binds.as_ptr() as u64,
                nsections: 6,
                nbinds: 2,
                ..Default::default()
            };
            load.call(&file)?;
            let mut c = Create {
                program: load.program,
                procedure: 0,
            };
            c.call(&file)?;
            Command::Firmware(
                c,
                binds.map(|b| Port {
                    id: b.id,
                    handle: b.handle,
                    dir: b.dir,
                    flags: 0,
                    reserved: 0,
                    size: b.size,
                }),
            )
        } else {
            let image = p.anec();
            let payload = &image[4096..];
            let mut program = Bo::new(&file, payload.len().next_multiple_of(16384))?;
            program.map[..payload.len()].copy_from_slice(payload);
            let mut boot = Bo::new(&file, 16384)?;
            let first = 628;
            boot.map[..first].copy_from_slice(&payload[..first]);
            boot.map[2] = 64;
            let mut submit = Submit {
                bytes: first as u64,
                count: 1,
                first: first as u32,
                bootstrap: boot.handle,
                ..Default::default()
            };
            submit.handles[0] = program.handle;
            submit.handles[4] = output.handle;
            submit.handles[5] = input.handle;
            resources.extend([program, boot]);
            Command::Direct(Box::new(submit))
        };
        Ok(Self {
            file,
            weights: p.weights.clone(),
            input,
            output,
            _resources: resources,
            command,
            aurora,
        })
    }
    fn submit(&mut self, batch: u32) -> io::Result<()> {
        match &mut self.command {
            Command::Direct(s) => s.call(&self.file)?,
            Command::Firmware(c, ports) => {
                Exec {
                    program: c.program,
                    procedure: c.procedure,
                    priority: 2,
                    timeout: 5000,
                    count: 2,
                    batch: if batch == 1 { 0 } else { batch },
                    bindings: ports.as_ptr() as u64,
                }
                .call(&self.file)?;
            }
        }
        Ok(())
    }
}

/// One-entry resident cache. A cloned Program shares identity with its source.
pub struct Device {
    chip: Chip,
    path: std::path::PathBuf,
    resident: Option<Resident>,
}
impl Device {
    pub fn open(chip: Chip) -> io::Result<Self> {
        for path in nodes() {
            if File::options()
                .read(true)
                .write(true)
                .open(&path)
                .and_then(|f| identify(&f))
                .is_ok_and(|(c, _)| chip == c)
            {
                return Ok(Self {
                    chip,
                    path,
                    resident: None,
                });
            }
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no accessible matching ANE DRM device",
        ))
    }
    /// Dispatch one projection with direct mapped BO access. Produce the
    /// input in the chip's native layout. Both mappings start zeroed.
    /// A batch repeats the same surfaces, never distinct rows.
    pub fn with_surfaces<T>(
        &mut self,
        p: &Program,
        batch: u32,
        produce: impl FnOnce(&mut [u8]) -> io::Result<()>,
        consume: impl FnOnce(&[u8]) -> io::Result<T>,
    ) -> io::Result<T> {
        self.execute(
            p,
            batch,
            |input| {
                input.fill(0);
                produce(input)
            },
            consume,
        )
    }

    // The producer initializes the complete input, including any padding.
    fn execute<T>(
        &mut self,
        p: &Program,
        batch: u32,
        produce: impl FnOnce(&mut [u8]) -> io::Result<()>,
        consume: impl FnOnce(&[u8]) -> io::Result<T>,
    ) -> io::Result<T> {
        if self.chip != p.chip || !(1..=16).contains(&batch) {
            return Err(invalid());
        }
        if !self
            .resident
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(&r.weights, &p.weights))
        {
            self.resident = None;
            let file = File::options().read(true).write(true).open(&self.path)?;
            let (chip, aurora) = identify(&file)?;
            if chip != p.chip {
                return Err(invalid());
            }
            self.resident = Some(Resident::load(file, aurora, p)?);
        }
        let r = self.resident.as_mut().unwrap();
        if batch > 1 && (r.aurora || self.chip != Chip::H14) {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let size = p.surface_size();
        produce(&mut r.input.map[..size])?;
        r.output.map[..size].fill(0);
        if let Err(e) = r.submit(batch) {
            self.resident = None;
            return Err(e);
        }
        consume(&r.output.map[..size])
    }
    fn dispatch(&mut self, p: &Program, x: &[f16], y: &mut [f16], batch: u32) -> io::Result<()> {
        p.check(x, y)?;
        for (a, b) in x
            .chunks_exact(p.k * p.rows)
            .zip(y.chunks_exact_mut(p.n * p.rows))
        {
            self.execute(
                p,
                batch,
                |input| p.pack_input(a, input),
                |output| p.unpack_output(output, b),
            )?;
        }
        Ok(())
    }
    /// Only for omarchy-ane drivers with the ABI-2 repeated-call extension.
    /// Each repetition uses identical input/output bindings.
    pub fn repeat(&mut self, p: &Program, x: &[f16], y: &mut [f16], calls: u32) -> io::Result<()> {
        self.dispatch(p, x, y, calls)
    }
}
impl AneBackend for Device {
    fn gemm(&mut self, p: &Program, x: &[f16], y: &mut [f16]) -> io::Result<()> {
        self.dispatch(p, x, y, 1)
    }
}

/// Rectangular H14 program set retained by the caller. Each tile owns its firmware bindings.
/// Firmware may still evict programs. Splits K in FP32, pads edge channels
/// and reuses the same spatial program for consecutive row blocks.
pub struct Projection {
    k: usize,
    n: usize,
    rows: usize,
    tiles: Vec<Tile>,
    half_row: Vec<f16>,
    partial: Vec<f32>,
}
struct Tile {
    k0: usize,
    n0: usize,
    width: usize,
    outputs: usize,
    resident: Resident,
}
/// Process-wide counters for single-session lab measurements.
#[cfg(feature = "profile")]
pub mod profile {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static TOTALS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    pub(super) fn add(i: usize, n: u64) {
        TOTALS[i].fetch_add(n, Relaxed);
    }
    /// EXEC count, pack ns, synchronous EXEC ns, unpack ns (including
    /// projection reductions, excluding inter-graph accumulation).
    pub fn take() -> [u64; 4] {
        std::array::from_fn(|i| TOTALS[i].swap(0, Relaxed))
    }
}
impl Projection {
    /// Bound a single projection before dequantizing untrusted GGUF shapes.
    pub fn supports(k: usize, n: usize) -> bool {
        [k, n]
            .iter()
            .all(|&d| (64..=16384).contains(&d) && d.is_multiple_of(64))
            && k * n <= 12288 * 12288
    }
    /// Weights are output-major, as in GGUF. Limit each program to the
    /// validated 2048 input channels and bounded output panels.
    pub fn load(device: &Device, rows: usize, k: usize, n: usize, w: &[f16]) -> io::Result<Self> {
        if device.chip != Chip::H14
            || !matches!(rows, 8 | 32 | 64 | 256)
            || !Self::supports(k, n)
            || w.len() != k * n
        {
            return Err(invalid());
        }
        let load = |step| Self::load_tiles(device, rows, k, n, w, step);
        let narrow = rows == 8 && k.is_multiple_of(1536);
        if narrow && n <= 1024 {
            return load(1024);
        }
        match load(2048) {
            // A second pass may reuse smaller pooled BOs. Drop all tiles
            // from the failed attempt before allocating the replacement.
            Err(e)
                if narrow && n.is_multiple_of(1536) && e.kind() == io::ErrorKind::OutOfMemory =>
            {
                load(1024)
            }
            result => result,
        }
    }

    fn load_tiles(
        device: &Device,
        rows: usize,
        k: usize,
        n: usize,
        w: &[f16],
        step: usize,
    ) -> io::Result<Self> {
        let mut tiles = Vec::new();
        // Limit 1536-aligned draft networks to two K pitches. Narrow
        // outputs share the 1024 program across all input tiles, as does
        // the 512-channel tail of the 10752-wide down projection.
        let uniform = matches!(rows, 8 | 64) && k.is_multiple_of(1536);
        for k0 in (0..k).step_by(step) {
            let count = (k - k0).min(step);
            let width = count
                .max(if uniform { 1024 } else { 256 })
                .next_power_of_two();
            let mut n0 = 0;
            while n0 < n {
                // Reuse staged inputs across output panels on draft blocks.
                let left = n - n0;
                // Q, K and V share one activation stage and write separate
                // ranges. Wide QKV uses three 1536-channel panels.
                // Joined DFlash2 uses pooled 3072/3072/2048 panels.
                // A 4096 panel can require an unavailable 16 MiB BO.
                let cols = if (k == 1024 && n == 3072)
                    || (rows, k, n, step) == (8, 2048, 4608, 2048)
                {
                    n
                } else if uniform && (left.is_multiple_of(1536) || (rows, k, n) == (8, 3072, 8192))
                {
                    left.min(3072)
                } else if rows == 8 && width >= 1024 && left >= 3072 {
                    // Prefer 3072 for 1536-aligned projections. This avoids
                    // 16 MiB weight BOs and extra narrow tail programs.
                    if left.is_multiple_of(1536) || left < 4096 {
                        3072
                    } else {
                        4096
                    }
                } else {
                    left.min(width)
                };
                let p = pack_tile(rows, width, count, cols, k, &w[n0 * k + k0..]);
                let outputs = p.n;
                let file = File::options().read(true).write(true).open(&device.path)?;
                let (chip, aurora) = identify(&file)?;
                if chip != Chip::H14 {
                    return Err(invalid());
                }
                let mut resident = Resident::build(file, aurora, &p, aurora, None)?;
                // Only Device's replaceable slot needs the host identity.
                resident.weights = Arc::from([]);
                tiles.push(Tile {
                    k0,
                    n0,
                    width,
                    outputs,
                    resident,
                });
                n0 += cols;
            }
        }
        let scratch = tiles
            .iter()
            .map(|t| t.width.max(t.outputs))
            .max()
            .filter(|&v| v <= 4608)
            .ok_or_else(invalid)?;
        Ok(Self {
            k,
            n,
            rows,
            tiles,
            half_row: vec![f16::ZERO; scratch],
            partial: vec![0.; scratch],
        })
    }
    /// Mapped buffers including the guard pages and firmware sections.
    pub fn mapped_bytes(&self) -> usize {
        self.tiles
            .iter()
            .map(|tile| tile.resident.mapped_bytes())
            .sum()
    }
    /// Discard the result on error. Inputs and outputs are token-major.
    pub fn run(&mut self, x: &[f32], y: &mut [f32]) -> io::Result<()> {
        use half::slice::HalfFloatSliceExt;
        let m = x.len() / self.k;
        if !(1..=512).contains(&m) || x.len() != m * self.k || y.len() != m * self.n {
            return Err(invalid());
        }
        let half_row = &mut self.half_row;
        let partial = &mut self.partial;
        for (input, output) in x
            .chunks(self.rows * self.k)
            .zip(y.chunks_mut(self.rows * self.n))
        {
            for t in &mut self.tiles {
                let r = &mut t.resident;
                let count = t.width.min(self.k - t.k0);
                let cols = t.outputs.min(self.n - t.n0);
                #[cfg(feature = "profile")]
                let start = std::time::Instant::now();
                let src = &mut r.input.map[..self.rows * t.width * 2];
                src.fill(0);
                for (row, dst) in input
                    .chunks_exact(self.k)
                    .zip(src.chunks_exact_mut(t.width * 2))
                {
                    half_row[..count].convert_from_f32_slice(&row[t.k0..t.k0 + count]);
                    for (&v, lane) in half_row[..count].iter().zip(dst.as_chunks_mut::<2>().0) {
                        *lane = v.to_le_bytes();
                    }
                }
                #[cfg(feature = "profile")]
                let packed = std::time::Instant::now();
                r.submit(1)?;
                #[cfg(feature = "profile")]
                let done = std::time::Instant::now();
                for (row, src) in output
                    .chunks_exact_mut(self.n)
                    .zip(r.output.map.chunks_exact(t.outputs * 2))
                {
                    for (v, &lane) in half_row[..cols].iter_mut().zip(src.as_chunks::<2>().0) {
                        *v = f16::from_le_bytes(lane);
                    }
                    let dst = &mut row[t.n0..t.n0 + cols];
                    if t.k0 == 0 {
                        half_row[..cols].convert_to_f32_slice(dst);
                    } else {
                        half_row[..cols].convert_to_f32_slice(&mut partial[..cols]);
                        for (a, b) in dst.iter_mut().zip(partial.iter()) {
                            *a += b;
                        }
                    }
                }
                #[cfg(feature = "profile")]
                {
                    let read = done.elapsed();
                    profile::add(0, 1);
                    profile::add(1, (packed - start).as_nanos() as u64);
                    profile::add(2, (done - packed).as_nanos() as u64);
                    profile::add(3, read.as_nanos() as u64);
                }
            }
        }
        if !y.iter().all(|v| v.is_finite()) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(())
    }
}

// Each source row starts k values after the previous one, including
// channels owned by adjacent K tiles. The edge padding is always zero.
fn pack_tile(rows: usize, width: usize, count: usize, cols: usize, k: usize, w: &[f16]) -> Program {
    let outputs = cols.next_multiple_of(256);
    let mut p = Program {
        chip: Chip::H14,
        rows,
        width,
        k: width,
        n: outputs,
        weights: Arc::from([]),
    };
    let panel = p.panel();
    let mut packed = vec![f16::ZERO; width * outputs];
    for c in 0..cols {
        let start = c * k;
        for (r, &v) in w[start..start + count].iter().enumerate() {
            packed[index(panel, width, r, c)] = v;
        }
    }
    p.weights = packed.into();

    p
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "bench-interop")]
    #[test]
    #[ignore = "requires live H14 and Vulkan"]
    fn prime_probe() -> Result<(), Box<dyn std::error::Error>> {
        use std::os::fd::{FromRawFd, OwnedFd};
        record!(Export 0x2d {handle:u32,flags:u32,fd:i32});
        record!(Import 0x2e {handle:u32,flags:u32,fd:i32});
        let device = Device::open(Chip::H14)?;
        let open = || File::options().read(true).write(true).open(&device.path);
        let ane = open()?;
        let bo = Bo::new(&ane, 16384)?;
        let mut export = Export {
            handle: bo.handle,
            flags: (libc::O_CLOEXEC | libc::O_RDWR) as u32,
            fd: -1,
        };
        match export.call(&ane) {
            Ok(()) if export.fd >= 0 => {
                // SAFETY: successful PRIME_HANDLE_TO_FD transfers one new fd.
                let _fd = unsafe { OwnedFd::from_raw_fd(export.fd) };
                println!("ANE PRIME export succeeded");
            }
            Ok(()) => return Err(invalid().into()),
            Err(e) => println!("ANE PRIME export: {e}"),
        }
        let vk = oxe_gpu::resident::dma_buf_probe()?;
        // Use a fresh file with no private handles. GEM import alone cannot
        // make a handle valid for Aurora EXEC's private BO lookup.
        let other = open()?;
        let mut import = Import {
            fd: vk.as_raw_fd(),
            ..Default::default()
        };
        match import.call(&other) {
            Ok(()) => println!("Vulkan DMA-BUF imported into GEM only"),
            Err(e) => println!("Vulkan DMA-BUF exported, ANE PRIME import: {e}"),
        }
        Ok(())
    }

    #[test]
    fn dynamic_program_key_and_kdma_ranges() {
        let w = vec![f16::ONE; 256 * 768];
        let a = pack_tile(8, 256, 256, 768, 256, &w);
        let b = pack_tile(8, 256, 256, 768, 256, &vec![f16::ZERO; w.len()]);
        let records = hwx::records(&a, true).unwrap();
        assert_eq!(records, hwx::records(&b, true).unwrap());
        assert_ne!(hwx::sections(&a), hwx::sections(&b));
        let words = |i: usize| {
            records[i]
                .1
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect::<Vec<_>>()
        };
        let size = a.surface_size() as u32;
        assert_eq!(words(0)[138], size + 2 * 256 * 768);
        assert_eq!(words(0)[150], size);
        let desc = words(2);
        let offsets: Vec<_> = desc
            .windows(3)
            .filter(|w| w[0] == 0x22808642)
            .map(|w| w[1])
            .collect();
        assert_eq!(offsets, [size, size + 2 * 256 * 256, size + 4 * 256 * 256]);
    }

    #[test]
    #[ignore = "requires live Aurora H14"]
    fn fused_qkv() -> io::Result<()> {
        let device = Device::open(Chip::H14)?;
        // Equal heads and a grouped-query layout (Q=1024, K=V=512).
        for (rows, k, n) in [
            (8, 2048, 3072),
            (8, 2048, 4608),
            (8, 1024, 3072),
            (64, 1024, 3072),
            (256, 1024, 3072),
            (256, 2048, 2048),
        ] {
            let source = |c: usize, shift: usize| {
                let head = if c < 1024 {
                    0
                } else if c < 1024 + (n - 1024) / 2 {
                    1
                } else {
                    2
                };
                (31 * c + head + shift) % k
            };
            let x: Vec<_> = (0..rows * k)
                .map(|i| ((i * 73 + i / k) % 1021) as f32)
                .collect();
            let mut y = vec![0.; rows * n];
            let mut programs = Vec::new();
            // Alternate two independently packed QKV sets to catch stale
            // bindings. Each of Q,K,V selects a distinct input permutation.
            for shift in [0, 13] {
                let mut w = vec![f16::ZERO; k * n];
                for c in 0..n {
                    w[c * k + source(c, shift)] = f16::ONE;
                }
                let p = Projection::load(&device, rows, k, n, &w)?;
                assert_eq!(p.tiles.len(), 1);
                assert!(p.tiles[0].resident.aurora);
                programs.push((p, shift));
            }
            let mut elapsed = std::time::Duration::ZERO;
            for trial in 0..22 {
                let (p, shift) = &mut programs[trial % 2];
                let start = std::time::Instant::now();
                p.run(&x, &mut y)?;
                if trial >= 2 {
                    elapsed += start.elapsed();
                }
                for (i, &v) in y.iter().enumerate() {
                    let c = i % n;
                    assert_eq!(v, x[i / n * k + source(c, *shift)]);
                }
            }
            let ms = elapsed.as_secs_f64() * 50.;
            let gflop = (2 * rows * k * n) as f64 / 1e9;
            // Also price just the synchronous calls with both input BOs
            // already populated. Check output again after each submission.
            let mut exec = std::time::Duration::ZERO;
            for trial in 0..20 {
                let (p, shift) = &mut programs[trial % 2];
                let r = &mut p.tiles[0].resident;
                r.output.map[..2 * rows * n].fill(0xff);
                let start = std::time::Instant::now();
                r.submit(1)?;
                exec += start.elapsed();
                for (i, &v) in r.output.map[..2 * rows * n]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .enumerate()
                {
                    assert_eq!(
                        f16::from_le_bytes(v).to_f32(),
                        x[i / n * k + source(i % n, *shift)]
                    );
                }
            }
            let exec_ms = exec.as_secs_f64() * 50.;
            println!(
                "QKV {rows}x{k}x{n} {ms:.3} ms {:.3} TFLOP/s EXEC {exec_ms:.3} ms {:.3} TFLOP/s",
                gflop / ms,
                gflop / exec_ms
            );
        }
        Ok(())
    }

    #[test]
    fn contract() {
        assert_eq!(
            [
                Caps::REQUEST,
                Alloc::REQUEST,
                Submit::REQUEST,
                Load::REQUEST,
                Create::REQUEST,
                Exec::REQUEST,
                Release::REQUEST
            ],
            [0xc0206440, 0xc0186441, 0xc0986443, 0xc0206444, 0xc0086445, 0xc0206446, 0xc00c6449]
        );
        assert_eq!(
            [size_of::<Section>(), size_of::<Bind>(), size_of::<Port>()],
            [24, 24, 32]
        );
        assert_eq!(std::mem::offset_of!(Exec, bindings), 24);
        assert_eq!(
            compatible(b"other\0apple,t8112-ane\0"),
            Some("apple,t8112-ane")
        );
        assert_eq!(compatible(b"apple,t8112-ane-extra\0"), None);
    }

    #[test]
    fn cache_identity_batch_guard_and_failed_submit() {
        let chip = Chip::H14;
        let p = Program::new(chip, 1, 1, &[f16::ONE]).unwrap();
        let bo = |handle| Bo {
            handle,
            map: MmapMut::map_anon(chip.surface_size()).unwrap(),
        };
        let ports = [5, 4].map(|id| Port {
            id,
            handle: id,
            dir: u32::from(id == 4),
            flags: 0,
            reserved: 0,
            size: 16384,
        });
        // Anonymous surfaces and a file that cannot accept an EXEC. Reopening
        // the empty path on an unexpected cache miss also fails distinctly.
        let mut device = Device {
            chip,
            path: Default::default(),
            resident: Some(Resident {
                weights: p.weights.clone(),
                input: bo(5),
                output: bo(4),
                _resources: vec![],
                command: Command::Firmware(Create::default(), ports),
                aurora: true,
                file: File::open("/dev/null").unwrap(),
            }),
        };
        let mut out = [f16::ONE];
        let err = device
            .repeat(&p.clone(), &[f16::ONE], &mut out, 2)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
        assert!(device.resident.is_some());
        let err = device.gemm(&p, &[f16::ZERO], &mut out).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::ENOTTY));
        assert_eq!(out, [f16::ONE]);
        assert!(device.resident.is_none());
    }

    #[test]
    fn rectangular_pack_preserves_stride_and_panel_order() {
        let mut w = vec![f16::ZERO; 320 * 576];
        for (i, row) in w.chunks_mut(320).enumerate() {
            row[270] = f16::from_f32(i as f32);
        }
        let p = pack_tile(8, 256, 64, 576, 320, &w[256..]);
        assert_eq!((p.n, p.panel()), (768, 256));
        let mut x = vec![f16::ZERO; 8 * 256];
        x[14] = f16::ONE;
        x[65] = f16::ONE;
        let mut out = vec![f16::ONE; 8 * 768];
        emu::Emu.gemm(&p, &x, &mut out).unwrap();
        for (i, v) in out.iter().enumerate() {
            assert_eq!(v.to_f32(), if i < 576 { i as f32 } else { 0. });
        }
    }

    #[test]
    fn reject_invalid_dimensions_before_open() {
        assert!(Projection::supports(12288, 12288));
        assert!(Projection::supports(15360, 3072));
        assert!(!Projection::supports(usize::MAX, usize::MAX));
        assert!(!Projection::supports(16384, 16384));
        let device = Device {
            chip: Chip::H14,
            path: Default::default(),
            resident: None,
        };
        for (rows, k, n) in [
            (0, 64, 64),
            (8, usize::MAX, 64),
            (8, 64, 63),
            (8, 16384, 16384),
            (64, 64, 64),
        ] {
            assert_eq!(
                Projection::load(&device, rows, k, n, &[])
                    .err()
                    .unwrap()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }
}

/// Resident eight-row graph. No activation is mapped between tasks.
pub struct ResidentGraph {
    resident: Resident,
    k: usize,
    n: usize,
}
impl ResidentGraph {
    pub fn mapped_bytes(&self) -> usize {
        self.resident.mapped_bytes()
    }
    pub fn load(device: &Device, g: &super::graph::Graph) -> io::Result<Self> {
        let file = File::options().read(true).write(true).open(&device.path)?;
        if identify(&file)? != (Chip::H14, true) {
            return Err(invalid());
        }
        let p = &g.program;
        let mut resident = Resident::build(file, true, p, true, Some(g))?;
        resident.weights = Arc::from([]);
        Ok(Self {
            resident,
            k: p.k,
            n: p.n,
        })
    }
    pub fn run(&mut self, x: &[f16], y: &mut [f16]) -> io::Result<()> {
        if x.len() != 8 * self.k || y.len() != 8 * self.n {
            return Err(invalid());
        }
        let r = &mut self.resident;
        #[cfg(feature = "profile")]
        let start = std::time::Instant::now();
        for (a, b) in x.iter().zip(r.input.map.as_chunks_mut::<2>().0) {
            *b = a.to_le_bytes();
        }
        #[cfg(feature = "profile")]
        let packed = std::time::Instant::now();
        r.submit(1)?;
        #[cfg(feature = "profile")]
        let done = std::time::Instant::now();
        for (a, &b) in y.iter_mut().zip(r.output.map.as_chunks::<2>().0) {
            *a = f16::from_le_bytes(b);
        }
        #[cfg(feature = "profile")]
        {
            profile::add(0, 1);
            profile::add(1, (packed - start).as_nanos() as u64);
            profile::add(2, (done - packed).as_nanos() as u64);
            profile::add(3, done.elapsed().as_nanos() as u64);
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires Aurora, probes allocation only"]
fn full_graph_capacity() -> io::Result<()> {
    let dev = Device::open(Chip::H14)?;
    for (d, h) in [(2048, 8192), (3072, 10752)] {
        let file = File::options().read(true).write(true).open(&dev.path)?;
        let size = 16 * d + 3 * 2 * d * h + 2048 + 16384;
        eprintln!(
            "full {d} {h} bytes={size} {:?}",
            Bo::new(&file, size).map(|_| ())
        );
    }
    Ok(())
}

/// Eight-row H14 SwiGLU. Each output panel stays in SRAM through down;
/// the host adds the resulting partial projections in FP32 panel order.
pub struct DraftFfn {
    panels: Vec<ResidentGraph>,
    staged: Vec<Vec<u8>>,
    input: Vec<f16>,
    partial: Vec<f16>,
}
impl DraftFfn {
    pub fn load(device: &Device, d: usize, h: usize, weights: [&[f16]; 3]) -> io::Result<Self> {
        use super::graph::{Graph, Output};
        let tile = match (d, h) {
            (2048, 8192) => 1024,
            (3072, 10752) => 512,
            _ => return Err(invalid()),
        };
        if weights.iter().any(|w| w.len() != d * h) {
            return Err(invalid());
        }
        let [gate, up, down] = weights;
        // Aurora retains BOs by page count. Bound DFlash2 to twelve
        // pooled 12 MiB inputs per layer. The last slot streams the
        // remaining immutable packed panels after each synchronous EXEC.
        let fixed = if d == 3072 { 11 } else { h / tile };
        let mut panels = Vec::with_capacity(h / tile);
        let mut staged = Vec::new();
        let mut dw = Vec::with_capacity(d * tile);
        for i in (0..h).step_by(tile) {
            let range = i * d..(i + tile) * d;
            dw.clear();
            for row in down.chunks_exact(h) {
                dw.extend_from_slice(&row[i..i + tile]);
            }
            let graph = Graph::compile(
                Chip::H14,
                d,
                tile,
                Output::Down,
                &[&gate[range.clone()], &up[range], &dw],
            )?;
            if panels.len() <= fixed {
                panels.push(ResidentGraph::load(device, &graph)?);
            }
            if i / tile >= fixed {
                let p = &graph.program;
                if p.input_span() != 8 * d * 2 || p.input_weights() != p.packed().len() {
                    return Err(invalid());
                }
                staged.push(p.packed().iter().flat_map(|v| v.to_le_bytes()).collect());
            }
        }
        Ok(Self {
            panels,
            staged,
            input: vec![f16::ZERO; 8 * d],
            partial: vec![f16::ZERO; 8 * d],
        })
    }
    pub fn mapped_bytes(&self) -> usize {
        self.panels.iter().map(ResidentGraph::mapped_bytes).sum()
    }
    pub fn staged_bytes(&self) -> usize {
        self.staged.iter().map(Vec::len).sum()
    }
    /// Discard y on error. Pad short blocks with zeros.
    pub fn run(&mut self, x: &[f32], y: &mut [f32]) -> io::Result<()> {
        use half::slice::HalfFloatSliceExt;
        if x.is_empty()
            || x.len() != y.len()
            || x.len() > self.input.len()
            || !x.len().is_multiple_of(self.input.len() / 8)
        {
            return Err(invalid());
        }
        self.input[..x.len()].convert_from_f32_slice(x);
        self.input[x.len()..].fill(f16::ZERO);
        y.fill(0.);
        let fixed = self.panels.len() - usize::from(!self.staged.is_empty());
        for i in 0..fixed + self.staged.len() {
            let panel = &mut self.panels[i.min(fixed)];
            if i >= fixed {
                let weights = &self.staged[i - fixed];
                let start = self.input.len() * 2;
                panel.resident.input.map[start..start + weights.len()].copy_from_slice(weights);
            }
            panel.run(&self.input, &mut self.partial)?;
            for (s, v) in y.iter_mut().zip(&self.partial) {
                *s += v.to_f32();
            }
        }
        if !y.iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        Ok(())
    }
}
