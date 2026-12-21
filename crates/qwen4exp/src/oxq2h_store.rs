//! Qwen4 routed SwiGLU sidecar. A fixed header and variable-length OXQ2H
//! records precede a layer-major table of absolute LE u64 offsets (including
//! an end sentinel). A trailing LE CRC32 covers everything before it.
use crate::{
    qwen4_experts::{EXPERTS, FF_EXP, LAYERS, N_EMBD},
    stq,
};
use gguf::{Gguf, TensorInfo};
use oxq2h::{Coding, Expert, Profile, Rank, Weights};
use std::{
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
};

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub layers: usize,
    pub experts: usize,
    pub k: usize,
    pub n: usize,
}
pub(crate) const MODEL: Shape = Shape {
    layers: LAYERS,
    experts: EXPERTS,
    k: N_EMBD,
    n: FF_EXP,
};
const HEADER: usize = 48;

fn err(e: io::Error) -> String {
    e.to_string()
}

pub fn pack(model: &Path, output: &Path, profile: Profile, coding: Coding) -> Result<(), String> {
    let weights = gguf::qwen4::Weights::open(model)?;
    write_pack(
        &weights.files,
        &weights.tensors,
        MODEL,
        output,
        profile,
        coding,
    )
}

fn write_pack(
    files: &[Gguf],
    tensors: &[(usize, TensorInfo)],
    shape: Shape,
    output: &Path,
    profile: Profile,
    coding: Coding,
) -> Result<(), String> {
    let id = stq::fingerprint(files.iter().map(Gguf::file)).map_err(err)?;
    let mut tmp =
        tempfile::NamedTempFile::new_in(output.parent().unwrap_or(Path::new("."))).map_err(err)?;
    let mut crc = crc32fast::Hasher::new();
    let mut write = |bytes: &[u8]| {
        crc.update(bytes);
        tmp.write_all(bytes).map_err(err)
    };
    let mut header = [0; HEADER];
    header[..8].copy_from_slice(b"OXQ4H01\0");
    header[8] = u8::from(profile == Profile::Titan48);
    header[9] = match coding {
        Coding::Legacy => 0,
        Coding::Vq => 1,
        _ => return Err("unsupported Qwen4 coding".into()),
    };
    header[16..].copy_from_slice(&id);
    write(&header)?;
    let Shape {
        layers,
        experts,
        k,
        n,
    } = shape;
    let mut offsets = vec![HEADER as u64];
    let [mut gate, mut up, mut down, mut raw] = std::array::from_fn(|_| vec![0.; k * n]);
    for layer in 0..layers {
        let matrices = ["gate", "up", "down"].map(|part| {
            let name = format!("blk.{layer}.ffn_{part}_exps.weight");
            tensors.iter().find(|(_, t)| t.name == name)
        });
        for expert in 0..experts {
            for (i, out) in [&mut gate, &mut up, &mut raw].into_iter().enumerate() {
                let (shard, t) = matrices[i].ok_or("missing routed matrix")?;
                let (cols, rows) = if i == 2 { (n, k) } else { (k, n) };
                if t.shape != [cols as u64, rows as u64, experts as u64] {
                    return Err("invalid routed matrix dimensions".into());
                }
                let file = &files[*shard];
                let data = file.tensor_data(t);
                let stride = data.len() / experts;
                let start = expert * stride;
                stq::expand(t.ty.0, &data[start..start + stride], out)?;
                file.release_range(t, start, stride);
            }
            // GGUF down is [K,N]. The codec ranks all three matrices by neuron.
            for (j, row) in raw.chunks_exact(n).enumerate() {
                for (i, &v) in row.iter().enumerate() {
                    down[i * k + j] = v;
                }
            }
            let record = Weights {
                k,
                gate: Some(&gate),
                up: &up,
                down: &down,
            }
            .pack_coded(profile, Rank::Product, id, coding, |_, _, _, _| None)?;
            write(&record)?;
            offsets.push(offsets.last().unwrap() + record.len() as u64);
        }
        eprintln!("packed layer {}/{layers}", layer + 1);
    }
    for offset in offsets {
        write(&offset.to_le_bytes())?;
    }
    tmp.write_all(&crc.finalize().to_le_bytes()).map_err(err)?;
    tmp.as_file().sync_all().map_err(err)?;
    tmp.persist_noclobber(output).map_err(|e| e.to_string())?;
    Ok(())
}

pub(crate) fn discover(
    model: &Path,
    setting: Option<&std::ffi::OsStr>,
) -> Result<Option<PathBuf>, String> {
    let Some(value) = setting else {
        return Ok(None);
    };
    if value.is_empty() || value.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    if value.eq_ignore_ascii_case("auto") {
        let path = model.with_extension("qwen4.oxq2h");
        return Ok(path.try_exists().map_err(err)?.then_some(path));
    }
    Ok(Some(value.into()))
}

type Records<'a> = Vec<(std::ops::Range<usize>, Expert<'a>)>;
self_cell::self_cell! {
    struct Mapping {
        owner: memmap2::Mmap,
        #[covariant]
        dependent: Records,
    }
}

pub(crate) struct Oxq2hExpertStore {
    pub shape: Shape,
    mapping: Mapping,
    pub scratch: Vec<std::sync::Mutex<Panel>>,
}

#[derive(Default)]
pub(crate) struct Panel {
    pub input: Vec<f32>,
    pub work: oxq2h::Workspace,
}

impl Oxq2hExpertStore {
    pub(crate) fn open(
        path: &Path,
        shape: Shape,
        files: &[File],
        threads: usize,
        reclaim: impl FnOnce() -> Result<(), String>,
    ) -> Result<Self, String> {
        if usize::BITS < 64 || !path.metadata().map_err(err)?.is_file() {
            return Err("expected regular OXQ2H file on a 64-bit host".into());
        }
        let file = File::open(path).map_err(err)?;
        let meta = file.metadata().map_err(err)?;
        let count = shape.layers * shape.experts;
        let index_bytes = (count + 1) * 8;
        // Only trusted model constants (or smaller test dimensions) size this mapping.
        let max_record = 3 * shape.k * shape.n + 4096;
        if !meta.is_file()
            || meta.len() < (HEADER + index_bytes + 4) as u64
            || meta.len() > (HEADER + index_bytes + 4 + count * max_record) as u64
        {
            return Err("invalid OXQ2H file size".into());
        }
        // SAFETY: immutable model files, published atomically and never modified in place.
        let data = unsafe { memmap2::Mmap::map(&file) }.map_err(err)?;
        reclaim()?;
        let id = stq::fingerprint(files.iter()).map_err(err)?;
        let mapping = Mapping::try_new(data, |data| -> Result<Records<'_>, String> {
            let (body, crc) = data.split_at(data.len() - 4);
            if &body[..8] != b"OXQ4H01\0"
                || body[8] > 1
                || body[9] > 1
                || body[10..16] != [0; 6]
                || body[16..HEADER] != id
            {
                return Err("invalid OXQ2H header or checkpoint fingerprint".into());
            }
            let profile = if body[8] == 1 {
                Profile::Titan48
            } else {
                Profile::Titan32
            };
            let coding = if body[9] == 1 {
                Coding::Vq
            } else {
                Coding::Legacy
            };
            let end = body.len() - index_bytes;
            let mut offsets = body[end..]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|v| u64::from_le_bytes(*v) as usize);
            if offsets.next() != Some(HEADER) {
                return Err("invalid OXQ2H index start".into());
            }
            let mut records = Vec::with_capacity(count);
            let mut start = HEADER;
            let mut hash = crc32fast::Hasher::new();
            hash.update(&body[..HEADER]);
            for stop in offsets {
                let bytes = body[..end].get(start..stop).ok_or("invalid OXQ2H offset")?;
                let expert = Expert::open(bytes, id)?;
                if expert.shape() != (shape.k, shape.n)
                    || !expert.is_swiglu()
                    || expert.profile() != profile
                    || expert.coding() != coding
                {
                    return Err("unexpected OXQ2H expert layout".into());
                }
                hash.update(bytes);
                records.push((start..stop, expert));
                start = stop;
            }
            hash.update(&body[end..]);
            if start != end || crc != hash.finalize().to_le_bytes() {
                return Err("invalid OXQ2H length or CRC".into());
            }
            Ok(records)
        })?;
        let scratch = (0..threads.clamp(1, 64))
            .map(|_| Default::default())
            .collect();
        let store = Self {
            shape,
            mapping,
            scratch,
        };
        store.release_pages()?;
        Ok(store)
    }
    #[cfg(target_os = "linux")]
    pub(crate) fn advise_expert(&self, layer: usize, expert: usize) -> bool {
        if layer >= self.shape.layers || expert >= self.shape.experts {
            return false;
        }
        let (range, _) = &self.mapping.borrow_dependent()[layer * self.shape.experts + expert];
        self.mapping
            .borrow_owner()
            .advise_range(memmap2::Advice::WillNeed, range.start, range.len())
            .is_ok()
    }

    pub(crate) fn release_pages(&self) -> Result<(), String> {
        // SAFETY: immutable read-only file and quiescent graph workers. Refaults
        // restore identical bytes, including those borrowed by the record views.
        unsafe {
            self.mapping
                .borrow_owner()
                .unchecked_advise(memmap2::UncheckedAdvice::DontNeed)
        }
        .map_err(err)
    }
    pub(crate) fn forward<'w>(&self, key: usize, panel: &'w mut Panel) -> &'w [f32] {
        self.mapping.borrow_dependent()[key]
            .1
            .forward_with(&panel.input, &mut panel.work)
            .expect("validated M x K panel")
    }
}

#[cfg(test)]
pub(crate) mod tests;
