//! `OXVD02` packed INT4 group-32-scale binary format parser and validator for
//! `OXN_OP_VTCM_DRAFT = 26`, matching `tools/vtcm_drafter_distill_v2.py` byte-for-byte.

use std::collections::HashSet;
use std::path::Path;

pub const OXVD_MAGIC: &[u8; 8] = b"OXVD02\0\0";
pub const FLAG_INT4: u32 = 2;
pub const OXVD_ABI_VER: u32 = 2;
pub const OXVD_PREFIX_BYTES: usize = 128;

pub const VDRAFT_MAGIC: u32 = 0x5654_434d; // "VTCM"
pub const VDRAFT_H: usize = 2048;
pub const VDRAFT_D: usize = 512;
pub const VDRAFT_LAYERS: usize = 2;
pub const VDRAFT_Q_HEADS: usize = 8;
pub const VDRAFT_KV_HEADS: usize = 2;
pub const VDRAFT_HEAD_DIM: usize = 64;
pub const VDRAFT_QKV_OUT: usize = (VDRAFT_Q_HEADS + 2 * VDRAFT_KV_HEADS) * VDRAFT_HEAD_DIM;
pub const VDRAFT_FF: usize = 1024;
pub const VDRAFT_VOCAB: usize = 12800;
pub const VDRAFT_WINDOW: usize = 512;
pub const VDRAFT_MAX_STEPS: usize = 4;
pub const VDRAFT_NORMS: usize = 5;
pub const VDRAFT_TILE_O: usize = 32;
pub const VDRAFT_TILE_K: usize = 32;

pub const VDRAFT_HEADER_BYTES: usize = OXVD_PREFIX_BYTES + VDRAFT_VOCAB * 4;
pub const VDRAFT_MATRIX_PARAMS: usize = 11_272_192;
pub const VDRAFT_PACKED_BYTES: usize = 6_340_608;
pub const VDRAFT_NORM_BYTES: usize = VDRAFT_NORMS * VDRAFT_D * 4;
pub const VDRAFT_PAYLOAD_BYTES: usize = VDRAFT_PACKED_BYTES + VDRAFT_NORM_BYTES;
pub const VDRAFT_FILE_BYTES: usize = VDRAFT_HEADER_BYTES + VDRAFT_PAYLOAD_BYTES;
pub const VDRAFT_TARGET_H_BYTES: usize = VDRAFT_H * 2;
pub const VDRAFT_KV_BYTES: usize = 524_288;
pub const VDRAFT_SCRATCH_BYTES: usize = 524_288;
pub const VDRAFT_VTCM_MIN_BYTES: u32 = 7_401_472;

/// Ordered matrix specification matching `SHAPES` in `tools/vtcm_drafter_distill_v2.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixSpec {
    pub name: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub weights_off: usize,
    pub scales_off: usize,
}

const fn matrix_spec(
    name: &'static str,
    rows: usize,
    cols: usize,
    weights_off: usize,
) -> MatrixSpec {
    MatrixSpec {
        name,
        rows,
        cols,
        weights_off,
        scales_off: weights_off + rows * cols / 2,
    }
}

pub const VDRAFT_MATRICES: [MatrixSpec; 10] = {
    let proj_in = matrix_spec("proj_in", VDRAFT_D, VDRAFT_H + VDRAFT_D, 0);
    let l0_qkv = matrix_spec(
        "0.qkv",
        VDRAFT_QKV_OUT,
        VDRAFT_D,
        proj_in.scales_off + proj_in.rows * proj_in.cols / 16,
    );
    let l0_oproj = matrix_spec(
        "0.o_proj",
        VDRAFT_D,
        VDRAFT_D,
        l0_qkv.scales_off + l0_qkv.rows * l0_qkv.cols / 16,
    );
    let l0_ffup = matrix_spec(
        "0.ff_up",
        VDRAFT_FF,
        VDRAFT_D,
        l0_oproj.scales_off + l0_oproj.rows * l0_oproj.cols / 16,
    );
    let l0_ffdn = matrix_spec(
        "0.ff_down",
        VDRAFT_D,
        VDRAFT_FF,
        l0_ffup.scales_off + l0_ffup.rows * l0_ffup.cols / 16,
    );
    let l1_qkv = matrix_spec(
        "1.qkv",
        VDRAFT_QKV_OUT,
        VDRAFT_D,
        l0_ffdn.scales_off + l0_ffdn.rows * l0_ffdn.cols / 16,
    );
    let l1_oproj = matrix_spec(
        "1.o_proj",
        VDRAFT_D,
        VDRAFT_D,
        l1_qkv.scales_off + l1_qkv.rows * l1_qkv.cols / 16,
    );
    let l1_ffup = matrix_spec(
        "1.ff_up",
        VDRAFT_FF,
        VDRAFT_D,
        l1_oproj.scales_off + l1_oproj.rows * l1_oproj.cols / 16,
    );
    let l1_ffdn = matrix_spec(
        "1.ff_down",
        VDRAFT_D,
        VDRAFT_FF,
        l1_ffup.scales_off + l1_ffup.rows * l1_ffup.cols / 16,
    );
    let embed = matrix_spec(
        "embed",
        VDRAFT_VOCAB,
        VDRAFT_D,
        l1_ffdn.scales_off + l1_ffdn.rows * l1_ffdn.cols / 16,
    );
    [
        proj_in, l0_qkv, l0_oproj, l0_ffup, l0_ffdn, l1_qkv, l1_oproj, l1_ffup, l1_ffdn, embed,
    ]
};

pub const VDRAFT_NORM_NAMES: [&str; VDRAFT_NORMS] = [
    "0.attn_norm",
    "0.ff_norm",
    "1.attn_norm",
    "1.ff_norm",
    "final_norm",
];

const _: () = {
    let last = VDRAFT_MATRICES[9];
    assert!(last.scales_off + last.rows * last.cols / 16 == VDRAFT_PACKED_BYTES);
    assert!(VDRAFT_PACKED_BYTES + VDRAFT_NORM_BYTES == VDRAFT_PAYLOAD_BYTES);
    assert!(
        VDRAFT_PACKED_BYTES + 12288 + VDRAFT_KV_BYTES + VDRAFT_SCRATCH_BYTES
            == VDRAFT_VTCM_MIN_BYTES as usize
    );
};

const OXVD_EXPECTED_DIMS: [u32; 14] = [
    OXVD_ABI_VER,
    VDRAFT_HEADER_BYTES as u32,
    VDRAFT_H as u32,
    VDRAFT_D as u32,
    VDRAFT_LAYERS as u32,
    VDRAFT_Q_HEADS as u32,
    VDRAFT_KV_HEADS as u32,
    VDRAFT_HEAD_DIM as u32,
    VDRAFT_FF as u32,
    VDRAFT_VOCAB as u32,
    VDRAFT_TILE_O as u32,
    VDRAFT_TILE_K as u32,
    VDRAFT_PACKED_BYTES as u32,
    VDRAFT_PAYLOAD_BYTES as u32,
];

pub use crate::vdraft::fnv1a32;

#[derive(Clone)]
pub struct OxvdPack {
    pub checksum: u32,
    pub vocab_map: Box<[u32; VDRAFT_VOCAB]>,
    pub payload: Box<[u8]>,
}

impl std::fmt::Debug for OxvdPack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OxvdPack")
            .field("checksum", &format_args!("0x{:08x}", self.checksum))
            .field("vocab_len", &self.vocab_map.len())
            .field("payload_bytes", &self.payload.len())
            .finish()
    }
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_le(bytes, off))
}

impl OxvdPack {
    /// Parse and strictly validate a complete `OXVD02` byte buffer.
    pub fn from_bytes(blob: &[u8]) -> Result<Self, String> {
        if blob.len() != VDRAFT_FILE_BYTES {
            return Err(format!(
                "OXVD02: wrong file length {} (expected {})",
                blob.len(),
                VDRAFT_FILE_BYTES
            ));
        }
        if &blob[..8] != OXVD_MAGIC {
            return Err("OXVD02: invalid magic".into());
        }
        for (i, &want) in OXVD_EXPECTED_DIMS.iter().enumerate() {
            let got = read_u32_le(blob, 8 + i * 4);
            if got != want {
                return Err(format!(
                    "OXVD02: header field {i} mismatch: got {got}, expected {want}"
                ));
            }
        }
        let checksum = read_u32_le(blob, 8 + OXVD_EXPECTED_DIMS.len() * 4);
        if blob[68..OXVD_PREFIX_BYTES].iter().any(|&b| b != 0) {
            return Err("OXVD02: non-zero header padding".into());
        }

        let mut vocab_map = vec![0u32; VDRAFT_VOCAB].into_boxed_slice();
        let mut seen = HashSet::with_capacity(VDRAFT_VOCAB);
        for (i, dst) in vocab_map.iter_mut().enumerate() {
            let id = read_u32_le(blob, OXVD_PREFIX_BYTES + i * 4);
            if !seen.insert(id) {
                return Err(format!(
                    "OXVD02: duplicate target token id {id} in vocab_map"
                ));
            }
            *dst = id;
        }
        let vocab_map: Box<[u32; VDRAFT_VOCAB]> = vocab_map
            .try_into()
            .map_err(|_| "OXVD02: vocab_map conversion failed".to_string())?;

        let payload = &blob[VDRAFT_HEADER_BYTES..];
        validate_payload(payload)?;
        let actual_crc = fnv1a32(payload);
        if actual_crc != checksum {
            return Err(format!(
                "OXVD02: payload checksum mismatch: got 0x{actual_crc:08x}, header 0x{checksum:08x}"
            ));
        }

        Ok(Self {
            checksum,
            vocab_map,
            payload: payload.to_vec().into_boxed_slice(),
        })
    }

    /// Read, parse, and validate an `OXVD02` pack from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        use std::io::Read;

        let io_error = |e| format!("OXVD02: failed to read pack: {e}");
        let file = std::fs::File::open(path).map_err(io_error)?;
        let len = file.metadata().map_err(io_error)?.len();
        if len != VDRAFT_FILE_BYTES as u64 {
            return Err(format!(
                "OXVD02: wrong file length {len} (expected {VDRAFT_FILE_BYTES})"
            ));
        }
        // Bound even a file that grows after metadata(). from_bytes checks the exact length.
        let mut blob = Vec::with_capacity(VDRAFT_FILE_BYTES + 1);
        file.take((VDRAFT_FILE_BYTES + 1) as u64)
            .read_to_end(&mut blob)
            .map_err(io_error)?;
        Self::from_bytes(&blob)
    }

    /// Serialize back to the exact `OXVD02` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(VDRAFT_FILE_BYTES);
        out.extend_from_slice(OXVD_MAGIC);
        for &d in &OXVD_EXPECTED_DIMS {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&self.checksum.to_le_bytes());
        out.resize(OXVD_PREFIX_BYTES, 0);
        for &id in self.vocab_map.iter() {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out.extend_from_slice(&self.payload);
        debug_assert_eq!(out.len(), VDRAFT_FILE_BYTES);
        out
    }

    /// Map a drafted shortlist token index (`0..12800`) to its full target vocabulary token ID.
    #[inline]
    pub fn map_shortlist_tok(&self, shortlist_idx: u32) -> Result<u32, String> {
        let idx = shortlist_idx as usize;
        if idx >= VDRAFT_VOCAB {
            return Err(format!(
                "OXVD02: shortlist index {shortlist_idx} out of range (0..{VDRAFT_VOCAB})"
            ));
        }
        Ok(self.vocab_map[idx])
    }

    /// Build a valid `OXVD02` pack from packed matrix bytes/scales and norm vectors.
    pub fn from_payload_and_vocab(
        payload: &[u8],
        vocab_map: [u32; VDRAFT_VOCAB],
    ) -> Result<Self, String> {
        validate_payload(payload)?;
        let mut seen = HashSet::with_capacity(VDRAFT_VOCAB);
        for &id in &vocab_map {
            if !seen.insert(id) {
                return Err(format!(
                    "OXVD02: duplicate target token id {id} in vocab_map"
                ));
            }
        }
        Ok(Self {
            checksum: fnv1a32(payload),
            vocab_map: Box::new(vocab_map),
            payload: payload.to_vec().into_boxed_slice(),
        })
    }
}

/// Validate quantization invariants of a raw `6,350,848 B` `OXVD02` payload.
pub fn validate_payload(payload: &[u8]) -> Result<(), String> {
    if payload.len() != VDRAFT_PAYLOAD_BYTES {
        return Err(format!(
            "OXVD02: wrong payload length {} (expected {})",
            payload.len(),
            VDRAFT_PAYLOAD_BYTES
        ));
    }
    for m in &VDRAFT_MATRICES {
        let w = &payload[m.weights_off..m.scales_off];
        if w.iter().any(|b| b & 15 == 0 || b >> 4 == 0) {
            return Err(format!(
                "OXVD02: matrix {} contains forbidden nibble 0",
                m.name
            ));
        }
        for r in 0..m.rows * m.cols / 32 {
            let s = scale(payload, m, r);
            if !s.is_finite() || s <= 0.0 {
                return Err(format!(
                    "OXVD02: matrix {} group {r} has invalid scale {s}",
                    m.name
                ));
            }
        }
    }
    for (n, &name) in VDRAFT_NORM_NAMES.iter().enumerate() {
        let base = VDRAFT_PACKED_BYTES + n * VDRAFT_D * 4;
        for i in 0..VDRAFT_D {
            let v = read_f32_le(payload, base + i * 4);
            if !v.is_finite() {
                return Err(format!(
                    "OXVD02: norm {name} element {i} is non-finite ({v})"
                ));
            }
        }
    }
    Ok(())
}

fn scale(payload: &[u8], m: &MatrixSpec, group: usize) -> f32 {
    let i = m.scales_off + group * 2;
    crate::tiles::half_to_f32(u16::from_le_bytes([payload[i], payload[i + 1]]))
}

pub fn pack_matrix_f32(weights: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    if !VDRAFT_MATRICES
        .iter()
        .any(|m| (m.rows, m.cols) == (rows, cols))
        || weights.len() != rows * cols
        || weights.iter().any(|v| !v.is_finite())
    {
        return Err("OXVD02: invalid matrix".into());
    }
    let mut packed = vec![0; rows * cols / 2];
    for tile in 0..rows / 32 {
        for k in 0..cols / 32 {
            for lane in 0..32 {
                let start = (tile * 32 + lane) * cols + k * 32;
                let group = &weights[start..start + 32];
                let peak = group.iter().fold(0f32, |p, v| p.max(v.abs()));
                let bits =
                    crate::tiles::f32_to_half(if peak == 0. { 1. } else { peak / 7. }).max(1);
                let s = crate::tiles::half_to_f32(bits);
                if !s.is_finite() {
                    return Err("OXVD02: scale overflow".into());
                }
                packed.extend(bits.to_le_bytes());
                let q = |x: f32| (x / s).round_ties_even().clamp(-7., 7.) as i8 + 8;
                let off = ((tile * cols / 32 + k) * 32 + lane) * 16;
                for (dst, pair) in packed[off..off + 16]
                    .iter_mut()
                    .zip(group.as_chunks::<2>().0)
                {
                    *dst = q(pair[0]) as u8 | (q(pair[1]) as u8) << 4;
                }
            }
        }
    }
    Ok(packed)
}

pub(crate) fn group(payload: &[u8], m: &MatrixSpec, row: usize, k: usize) -> ([i8; 32], f32) {
    let g = (row / 32 * (m.cols / 32) + k) * 32 + row % 32;
    let off = m.weights_off + g * 16;
    let q = std::array::from_fn(|i| ((payload[off + i / 2] >> (4 * (i % 2))) & 15) as i8 - 8);
    (q, scale(payload, m, g))
}

/// Cache the load only while the caller holds the same exclusive VTCM lease.
/// A failed load never publishes a generation, even when replacing a pack.
#[derive(Default)]
pub struct Resident {
    loaded_evict_epoch: Option<(u64, u32)>,
}
impl Resident {
    pub fn ensure(
        &mut self,
        ctx: &mut crate::linear::NpuCtx,
        pack: &OxvdPack,
        epoch: u64,
    ) -> Result<(), String> {
        let key = (epoch, pack.checksum);
        if self.loaded_evict_epoch == Some(key) {
            return Ok(());
        }
        self.loaded_evict_epoch = None;
        if pack.payload.len() != VDRAFT_PAYLOAD_BYTES {
            return Err("OXVD02 length".into());
        }
        let slot = ctx.stage_draft(&pack.payload)?;
        let r = ctx.draft_backend()?.vtcm_draft_load(
            0,
            slot,
            0,
            VDRAFT_PAYLOAD_BYTES as u32,
            Some(pack.checksum),
        )?;
        if r.magic != VDRAFT_MAGIC
            || r.crc != pack.checksum
            || r.payload_bytes as usize != VDRAFT_PAYLOAD_BYTES
        {
            return Err("OXVD02 load mismatch".into());
        }
        self.loaded_evict_epoch = Some(key);
        Ok(())
    }
}

#[cfg(feature = "device")]
pub struct Doorbell {
    ctx: crate::linear::NpuCtx,
    pack: std::sync::Arc<OxvdPack>,
    resident: Resident,
    inverse: std::collections::HashMap<u32, u32>,
    staging: Box<[u8]>,
    seed: Option<u32>,
    pending: bool,
    healthy: bool,
}

#[cfg(feature = "device")]
impl Doorbell {
    pub fn open(path: &Path, vocab: usize) -> Result<Self, String> {
        Self::lease(std::sync::Arc::new(OxvdPack::from_file(path)?), vocab)
    }

    /// Every new owner uploads and resets the pack, even after an identical lease.
    pub fn lease(pack: std::sync::Arc<OxvdPack>, vocab: usize) -> Result<Self, String> {
        use crate::{
            linear::{NpuConfig, NpuCtx},
            wfmt::WFmt,
            Backend,
        };
        if pack.vocab_map.iter().any(|&t| t as usize >= vocab) {
            return Err("OXVD02 token outside target vocabulary".into());
        }
        let inverse = pack
            .vocab_map
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i as u32))
            .collect();
        let mut dev = crate::device::Device::open(1)?;
        if !dev.supports_stream() || !dev.has_vtcm_draft_int4() {
            return Err("OXVD02 stream unavailable".into());
        }
        let mut ctx = NpuCtx::single_activation(
            Box::new(dev),
            NpuConfig {
                budget_bytes: 0,
                kc_max: 0,
                ycol: true,
                pack_threads: 0,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 0,
                audit: false,
                act_bytes: VDRAFT_PAYLOAD_BYTES.next_multiple_of(4096),
                out_bytes: 4096,
            },
        )?;
        // A private HOLD session has one lifetime lease. No other operation
        // may use its mappings or evict its weights.
        let mut resident = Resident::default();
        resident.ensure(&mut ctx, &pack, 0)?;
        ctx.prefill_stream(true);
        ctx.vtcm_draft_reset_kv()?;
        if !ctx.stream_ready(0) {
            return Err("OXVD02 stream inactive".into());
        }
        Ok(Self {
            ctx,
            pack,
            resident,
            inverse,
            staging: vec![0; VDRAFT_TARGET_H_BYTES].into_boxed_slice(),
            seed: None,
            pending: false,
            healthy: true,
        })
    }

    pub fn arm(&mut self, token: u32) {
        self.seed = None;
        if !self.healthy || self.pending {
            return;
        }
        if let Some(&seed) = self.inverse.get(&token) {
            if self.resident.ensure(&mut self.ctx, &self.pack, 0).is_err() {
                self.healthy = false;
                return;
            }
            // No draft state survives a request, slot switch or target rewind.
            self.healthy = self
                .ctx
                .vtcm_draft_reset_kv()
                .is_ok_and(|r| r.crc == self.pack.checksum && r.kv_pos == 0);
            self.seed = self.healthy.then_some(seed);
        }
    }

    pub fn submit(&mut self, hidden: &[f32]) {
        self.submit_vtcm_draft_async(hidden);
    }

    /// Submit the armed seed once. Drain before arming a new anchor.
    pub fn submit_vtcm_draft_async(&mut self, hidden: &[f32]) {
        let Some(seed) = self.seed.take() else { return };
        if hidden.len() != VDRAFT_H || !hidden.iter().all(|v| v.is_finite() && v.abs() <= 65504.) {
            return;
        }
        for (b, &x) in self.staging.as_chunks_mut::<2>().0.iter_mut().zip(hidden) {
            b.copy_from_slice(&crate::tiles::f32_to_half(x).to_le_bytes());
        }
        self.pending = self
            .ctx
            .stage_draft(&self.staging)
            .and_then(|slot| {
                self.ctx.draft_backend()?.stream_submit_vtcm_draft_step(
                    0,
                    slot,
                    0,
                    VDRAFT_TARGET_H_BYTES as u32,
                    4,
                    seed,
                )
            })
            .is_ok();
        self.healthy = self.pending;
    }

    pub fn finish(&mut self) -> Option<[u32; 4]> {
        self.collect_vtcm_draft_async()
    }

    /// Wait for the outstanding command and validate its identity and KV extent.
    pub fn collect_vtcm_draft_async(&mut self) -> Option<[u32; 4]> {
        self.seed = None;
        if !std::mem::take(&mut self.pending) {
            return None;
        }
        self.healthy = false;
        let r = self
            .ctx
            .draft_backend()
            .ok()?
            .stream_wait_vtcm_draft_step(0, 4)
            .ok()?;
        if r.crc != self.pack.checksum || r.magic != VDRAFT_MAGIC || r.kv_pos != 4 || r.steps != 4 {
            return None;
        }
        let mut tokens = [0; 4];
        for (t, i) in tokens.iter_mut().zip(r.tokens) {
            *t = self.pack.map_shortlist_tok(i).ok()?;
        }
        self.healthy = true;
        Some(tokens)
    }
}

#[test]
fn vdraft_v2_validation_and_eviction() {
    use crate::{
        linear::{NpuConfig, NpuCtx},
        wfmt::WFmt,
    };
    let mut bytes = vec![0x88; VDRAFT_PAYLOAD_BYTES];
    for m in VDRAFT_MATRICES {
        for pair in bytes[m.scales_off..m.scales_off + m.rows * m.cols / 16]
            .as_chunks_mut::<2>()
            .0
        {
            pair.copy_from_slice(&0x3c00u16.to_le_bytes());
        }
    }
    bytes[VDRAFT_PACKED_BYTES..].fill(0);
    let pack = OxvdPack::from_payload_and_vocab(&bytes, std::array::from_fn(|i| i as u32)).unwrap();
    let at = VDRAFT_MATRICES[0].scales_off;
    for value in [0u16, 0x8000, 0xbc00, 0x7c00, 0x7e00] {
        bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
        assert!(validate_payload(&bytes).is_err());
    }
    bytes[at..at + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
    bytes[0] = 0x80;
    assert!(validate_payload(&bytes).is_err());
    let mut ctx = NpuCtx::single_activation(
        Box::new(crate::emu::Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
        NpuConfig {
            budget_bytes: 0,
            kc_max: 0,
            ycol: true,
            pack_threads: 0,
            cpu_rows_pct: 0,
            weights: WFmt::W8,
            max_blob_bytes: 0,
            audit: false,
            act_bytes: VDRAFT_PAYLOAD_BYTES.next_multiple_of(4096),
            out_bytes: 8192,
        },
    )
    .unwrap();
    let mut resident = Resident::default();
    resident.ensure(&mut ctx, &pack, 1).unwrap();
    ctx.certified_tiles(
        &[0; crate::hmx_cert::RECORD],
        &mut vec![0; crate::hmx_cert::DOTS],
    )
    .unwrap();
    assert!(ctx.vtcm_draft_crc().is_err());
    resident.ensure(&mut ctx, &pack, 2).unwrap();
    assert_eq!(ctx.vtcm_draft_crc().unwrap().live_crc, pack.checksum);
}
