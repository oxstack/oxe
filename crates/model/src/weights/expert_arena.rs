//! Pair gate/up at the 256-row Q8_K quantization boundary.
use super::{mem_available_bytes, Layout, Mapping, WeightStore};
use crate::plan::{Ffn, Plan};
use kernels_sys::QType;
// The arena is additional anonymous memory. Check ancestor limits too,
// since MemAvailable can substantially exceed a service's remaining budget.
fn headroom() -> Option<u64> {
    let free = mem_available_bytes()?;
    if !cfg!(target_os = "linux") {
        return Some(free);
    }
    let membership = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    cgroup_headroom(
        free,
        &membership,
        std::path::Path::new("/sys/fs/cgroup"),
        |path| std::fs::read_to_string(path).ok(),
    )
}

fn cgroup_headroom(
    mut free: u64,
    membership: &str,
    root: &std::path::Path,
    read: impl Fn(&std::path::Path) -> Option<String>,
) -> Option<u64> {
    let Some(group) = membership
        .lines()
        .find_map(|line| line.strip_prefix("0::/"))
    else {
        return Some(free);
    };
    let dir = root.join(group);
    // A namespaced process can see its own limited cgroup as the mount root.
    for path in dir.ancestors().take_while(|p| p.starts_with(root)) {
        for name in ["memory.max", "memory.high"] {
            let Some(limit) = read(&path.join(name)) else {
                continue;
            };
            if limit.trim() == "max" {
                continue;
            }
            let used = read(&path.join("memory.current"))?;
            free = free.min(
                limit
                    .trim()
                    .parse::<u64>()
                    .ok()?
                    .saturating_sub(used.trim().parse().ok()?),
            );
        }
    }
    Some(free)
}

const SLOT: usize = 2 << 20;
pub(crate) const PANEL: usize = 2048 * 144;
pub(crate) struct ExpertArena {
    mapping: Mapping,
    offsets: Vec<Option<usize>>,
}
impl ExpertArena {
    pub(crate) fn load(plan: &Plan, ws: &WeightStore) -> Result<Self, String> {
        let count = plan
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, Ffn::Moe(_)))
            .count();
        if !(1..=27).contains(&count) || ws.sidecar.is_some() {
            return Err("expert arena requires 1 to 27 native MiniCPM5 MoE layers".into());
        }
        let len = (count * 160 + 1) * SLOT;
        if headroom().unwrap_or_default() < len as u64 + (2 << 30) {
            return Err("insufficient headroom for MiniCPM5 expert arena".into());
        }
        let mapping = Mapping::anon(len, true).map_err(|e| e.to_string())?;
        let mut off = mapping.base().align_offset(SLOT);
        let mut offsets = Vec::with_capacity(plan.layers.len());
        // SAFETY: fresh anonymous mapping, exclusively initialized before publication.
        let bytes = unsafe { std::slice::from_raw_parts_mut(mapping.base(), len) };
        for layer in &plan.layers {
            let Ffn::Moe(m) = &layer.ffn else {
                offsets.push(None);
                continue;
            };
            offsets.push(Some(off));
            for (i, id) in [m.gate_exps, m.up_exps, m.down_exps]
                .into_iter()
                .enumerate()
            {
                let w = ws
                    .refs
                    .get(id)
                    .and_then(Option::as_ref)
                    .ok_or("missing expert")?;
                let (rows, k) = if i == 2 { (2048, 512) } else { (512, 2048) };
                let valid = w.layout == Layout::Packed(QType::Q4K)
                    || (i == 2 && w.layout == Layout::Packed(QType::Q6K));
                if !valid
                    || (w.rows, w.k, w.n_expert) != (rows, k, 160)
                    || w.bytes != 160 * rows * w.qtype().row_bytes(k)
                {
                    return Err("unsupported MiniCPM5 packed expert shape".into());
                }
                let src = w
                    .ptr
                    .checked_sub(ws.arena.base() as usize)
                    .ok_or("expert outside cache")?;
                if src
                    .checked_add(w.bytes)
                    .is_none_or(|end| end > ws.arena.len())
                {
                    return Err("expert outside cache".into());
                }
                for (e, expert) in ws
                    .arena
                    .slice(src, w.bytes)
                    .chunks_exact(w.expert_bytes())
                    .enumerate()
                {
                    let start = off + e * SLOT;
                    let slot = &mut bytes[start..start + SLOT];
                    if i == 2 {
                        slot[4 * PANEL..4 * PANEL + expert.len()].copy_from_slice(expert);
                    } else {
                        for (p, part) in expert.as_chunks::<PANEL>().0.iter().enumerate() {
                            let pos = (2 * p + i) * PANEL;
                            slot[pos..pos + PANEL].copy_from_slice(part);
                        }
                    }
                }
            }
            off += 160 * SLOT;
        }
        Ok(Self { mapping, offsets })
    }
    pub(crate) fn slot(&self, l: usize, e: usize) -> &[u8] {
        assert!(e < 160);
        self.mapping
            .slice(self.offsets[l].unwrap() + e * SLOT, SLOT)
    }
}

use kernels_sys::oxq3p::MATRIX;
pub(crate) struct Planar {
    mapping: Mapping,
    offsets: Vec<Option<usize>>,
}

impl Planar {
    pub(crate) fn open(
        path: &std::path::Path,
        plan: &Plan,
        ws: &WeightStore,
    ) -> Result<Self, String> {
        use std::io::Read;
        let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let mut header = [0; 128];
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        let len = 128 + 27 * 160 * 3 * MATRIX;
        if &header[..8] != b"OXQ3P001"
            || &header[8..72] != ws.info.model_sha256.as_bytes()
            || file.metadata().map_err(|e| e.to_string())?.len() != len as u64
        {
            return Err("invalid OXQ3P version, model digest or length".into());
        }
        let mut off = 128;
        let mut offsets = Vec::with_capacity(plan.layers.len());
        for layer in &plan.layers {
            if matches!(layer.ffn, Ffn::Moe(_)) {
                offsets.push(Some(off));
                off += 160 * 3 * MATRIX;
            } else {
                offsets.push(None)
            }
        }
        if off != len || ws.sidecar.is_some() {
            return Err("expected native 27-layer MiniCPM5 MoE".into());
        }
        Ok(Self {
            mapping: Mapping::file(&file, len, false).map_err(|e| e.to_string())?,
            offsets,
        })
    }

    pub(crate) fn expert(&self, l: usize, e: usize) -> [&[u8]; 3] {
        assert!(e < 160);
        std::array::from_fn(|i| {
            self.mapping
                .slice(self.offsets[l].unwrap() + (3 * e + i) * MATRIX, MATRIX)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::cgroup_headroom;
    use std::path::Path;

    #[test]
    fn mount_root_limits_namespaced_and_nested_processes() {
        let root = Path::new("/sys/fs/cgroup");
        for membership in ["0::/\n", "0::/service/worker\n"] {
            let free = cgroup_headroom(16384, membership, root, |path| {
                match path
                    .strip_prefix(root)
                    .expect("walk escaped the mount")
                    .to_str()?
                {
                    "memory.max" => Some("4096\n".into()),
                    "memory.current" => Some("3072\n".into()),
                    "memory.high" => Some("max\n".into()),
                    "service/memory.high" => Some("8192\n".into()),
                    "service/memory.current" => Some("2048\n".into()),
                    _ => None,
                }
            });
            assert_eq!(free, Some(1024));
        }
    }
}
