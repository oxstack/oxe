//! `OXVD01` packed INT8 per-row-scale binary format parser and validator for
//! `OXN_OP_VTCM_DRAFT = 26`, matching `tools/vtcm_drafter_distill.py` byte-for-byte.

use std::collections::HashSet;
use std::path::Path;

pub const OXVD_MAGIC: &[u8; 8] = b"OXVD01\0\0";
pub const OXVD_ABI_VER: u32 = 1;
pub const OXVD_PREFIX_BYTES: usize = 128;

pub const VDRAFT_MAGIC: u32 = 0x5654_434d; // "VTCM"
pub const VDRAFT_H: usize = 3072;
pub const VDRAFT_D: usize = 384;
pub const VDRAFT_LAYERS: usize = 2;
pub const VDRAFT_Q_HEADS: usize = 6;
pub const VDRAFT_KV_HEADS: usize = 2;
pub const VDRAFT_HEAD_DIM: usize = 64;
pub const VDRAFT_QKV_OUT: usize = (VDRAFT_Q_HEADS + 2 * VDRAFT_KV_HEADS) * VDRAFT_HEAD_DIM; // 640
pub const VDRAFT_FF: usize = 1024;
pub const VDRAFT_VOCAB: usize = 8192;
pub const VDRAFT_WINDOW: usize = 512;
pub const VDRAFT_MAX_STEPS: usize = 4;
pub(crate) const VDRAFT_ROLLBACK_SLOTS: usize = VDRAFT_MAX_STEPS;
pub const VDRAFT_NORMS: usize = 5;
pub const VDRAFT_TILE_O: usize = 32;
pub const VDRAFT_TILE_K: usize = 4;

pub const VDRAFT_HEADER_BYTES: usize = OXVD_PREFIX_BYTES + VDRAFT_VOCAB * 4; // 32_896
pub const VDRAFT_MATRIX_PARAMS: usize = 6_832_128;
pub const VDRAFT_PACKED_BYTES: usize = 6_885_888;
pub const VDRAFT_NORM_BYTES: usize = VDRAFT_NORMS * VDRAFT_D * 4; // 7_680
pub const VDRAFT_PAYLOAD_BYTES: usize = VDRAFT_PACKED_BYTES + VDRAFT_NORM_BYTES; // 6_893_568
pub const VDRAFT_FILE_BYTES: usize = VDRAFT_HEADER_BYTES + VDRAFT_PAYLOAD_BYTES; // 6_926_464
pub const VDRAFT_TARGET_H_BYTES: usize = VDRAFT_H * 2; // 6_144
pub const VDRAFT_KV_BYTES: usize = 524_288;
pub const VDRAFT_SCRATCH_BYTES: usize = 524_288;
pub const VDRAFT_VTCM_MIN_BYTES: u32 = 7_942_656;

/// Ordered matrix specification matching `SHAPES` in `tools/vtcm_drafter_distill.py`.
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
        scales_off: weights_off + rows * cols,
    }
}

pub const VDRAFT_MATRICES: [MatrixSpec; 10] = {
    let proj_in = matrix_spec("proj_in", VDRAFT_D, VDRAFT_H + VDRAFT_D, 0);
    let l0_qkv = matrix_spec(
        "0.qkv",
        VDRAFT_QKV_OUT,
        VDRAFT_D,
        proj_in.scales_off + VDRAFT_D * 4,
    );
    let l0_oproj = matrix_spec(
        "0.o_proj",
        VDRAFT_D,
        VDRAFT_D,
        l0_qkv.scales_off + VDRAFT_QKV_OUT * 4,
    );
    let l0_ffup = matrix_spec(
        "0.ff_up",
        VDRAFT_FF,
        VDRAFT_D,
        l0_oproj.scales_off + VDRAFT_D * 4,
    );
    let l0_ffdn = matrix_spec(
        "0.ff_down",
        VDRAFT_D,
        VDRAFT_FF,
        l0_ffup.scales_off + VDRAFT_FF * 4,
    );
    let l1_qkv = matrix_spec(
        "1.qkv",
        VDRAFT_QKV_OUT,
        VDRAFT_D,
        l0_ffdn.scales_off + VDRAFT_D * 4,
    );
    let l1_oproj = matrix_spec(
        "1.o_proj",
        VDRAFT_D,
        VDRAFT_D,
        l1_qkv.scales_off + VDRAFT_QKV_OUT * 4,
    );
    let l1_ffup = matrix_spec(
        "1.ff_up",
        VDRAFT_FF,
        VDRAFT_D,
        l1_oproj.scales_off + VDRAFT_D * 4,
    );
    let l1_ffdn = matrix_spec(
        "1.ff_down",
        VDRAFT_D,
        VDRAFT_FF,
        l1_ffup.scales_off + VDRAFT_FF * 4,
    );
    let embed = matrix_spec(
        "embed",
        VDRAFT_VOCAB,
        VDRAFT_D,
        l1_ffdn.scales_off + VDRAFT_D * 4,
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
    assert!(last.scales_off + last.rows * 4 == VDRAFT_PACKED_BYTES);
    assert!(VDRAFT_PACKED_BYTES + VDRAFT_NORM_BYTES == VDRAFT_PAYLOAD_BYTES);
    assert!(
        VDRAFT_PACKED_BYTES + 8192 + VDRAFT_KV_BYTES + VDRAFT_SCRATCH_BYTES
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

/// Compute FNV-1a-32 matching `oxn_vdraft_fnv1a32` and `tools/vtcm_drafter_distill.py:fnv32`.
#[inline]
pub fn fnv1a32(data: &[u8]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(16_777_619);
    }
    h
}

/// Validated `OXVD01` pack holding host `vocab_map[8192]` and the resident `6,893,568 B` payload.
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
    /// Parse and strictly validate a complete `OXVD01` byte buffer.
    pub fn from_bytes(blob: &[u8]) -> Result<Self, String> {
        if blob.len() != VDRAFT_FILE_BYTES {
            return Err(format!(
                "OXVD01: wrong file length {} (expected {})",
                blob.len(),
                VDRAFT_FILE_BYTES
            ));
        }
        if &blob[..8] != OXVD_MAGIC {
            return Err("OXVD01: invalid magic".into());
        }
        for (i, &want) in OXVD_EXPECTED_DIMS.iter().enumerate() {
            let got = read_u32_le(blob, 8 + i * 4);
            if got != want {
                return Err(format!(
                    "OXVD01: header field {i} mismatch: got {got}, expected {want}"
                ));
            }
        }
        let checksum = read_u32_le(blob, 8 + OXVD_EXPECTED_DIMS.len() * 4);
        if blob[68..OXVD_PREFIX_BYTES].iter().any(|&b| b != 0) {
            return Err("OXVD01: non-zero header padding".into());
        }

        let mut vocab_map = vec![0u32; VDRAFT_VOCAB].into_boxed_slice();
        let mut seen = HashSet::with_capacity(VDRAFT_VOCAB);
        for (i, dst) in vocab_map.iter_mut().enumerate() {
            let id = read_u32_le(blob, OXVD_PREFIX_BYTES + i * 4);
            if !seen.insert(id) {
                return Err(format!(
                    "OXVD01: duplicate target token id {id} in vocab_map"
                ));
            }
            *dst = id;
        }
        let vocab_map: Box<[u32; VDRAFT_VOCAB]> = vocab_map
            .try_into()
            .map_err(|_| "OXVD01: vocab_map conversion failed".to_string())?;

        let payload = &blob[VDRAFT_HEADER_BYTES..];
        validate_payload(payload)?;
        let actual_crc = fnv1a32(payload);
        if actual_crc != checksum {
            return Err(format!(
                "OXVD01: payload checksum mismatch: got 0x{actual_crc:08x}, header 0x{checksum:08x}"
            ));
        }

        Ok(Self {
            checksum,
            vocab_map,
            payload: payload.to_vec().into_boxed_slice(),
        })
    }

    /// Read, parse, and validate an `OXVD01` pack from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        use std::io::Read;

        let io_error = |e| format!("OXVD01: failed to read {}: {e}", path.display());
        let file = std::fs::File::open(path).map_err(io_error)?;
        let len = file.metadata().map_err(io_error)?.len();
        if len != VDRAFT_FILE_BYTES as u64 {
            return Err(format!(
                "OXVD01: wrong file length {len} (expected {VDRAFT_FILE_BYTES})"
            ));
        }
        // Bound even a file that grows after metadata(). from_bytes checks the exact length.
        let mut blob = Vec::with_capacity(VDRAFT_FILE_BYTES + 1);
        file.take((VDRAFT_FILE_BYTES + 1) as u64)
            .read_to_end(&mut blob)
            .map_err(io_error)?;
        Self::from_bytes(&blob)
    }

    /// Serialize back to the exact `OXVD01` binary format.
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

    /// Map a drafted shortlist token index (`0..8192`) to its full target vocabulary token ID.
    #[inline]
    pub fn map_shortlist_tok(&self, shortlist_idx: u32) -> Result<u32, String> {
        let idx = shortlist_idx as usize;
        if idx >= VDRAFT_VOCAB {
            return Err(format!(
                "OXVD01: shortlist index {shortlist_idx} out of range (0..{VDRAFT_VOCAB})"
            ));
        }
        Ok(self.vocab_map[idx])
    }

    /// Build a valid `OXVD01` pack from packed matrix bytes/scales and norm vectors.
    pub fn from_payload_and_vocab(
        payload: &[u8],
        vocab_map: [u32; VDRAFT_VOCAB],
    ) -> Result<Self, String> {
        validate_payload(payload)?;
        let mut seen = HashSet::with_capacity(VDRAFT_VOCAB);
        for &id in &vocab_map {
            if !seen.insert(id) {
                return Err(format!(
                    "OXVD01: duplicate target token id {id} in vocab_map"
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

/// Validate quantization invariants of a raw `6,893,568 B` `OXVD01` payload.
pub fn validate_payload(payload: &[u8]) -> Result<(), String> {
    if payload.len() != VDRAFT_PAYLOAD_BYTES {
        return Err(format!(
            "OXVD01: wrong payload length {} (expected {})",
            payload.len(),
            VDRAFT_PAYLOAD_BYTES
        ));
    }
    for m in &VDRAFT_MATRICES {
        let w = &payload[m.weights_off..m.scales_off];
        if w.contains(&0) {
            return Err(format!(
                "OXVD01: matrix {} contains forbidden biased byte 0",
                m.name
            ));
        }
        for r in 0..m.rows {
            let s = read_f32_le(payload, m.scales_off + r * 4);
            if !s.is_finite() || s <= 0.0 {
                return Err(format!(
                    "OXVD01: matrix {} row {r} has invalid scale {s}",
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
                    "OXVD01: norm {name} element {i} is non-finite ({v})"
                ));
            }
        }
    }
    Ok(())
}

/// Pack a row-major `[rows, cols]` f32 weight matrix into `[O/32, K/4, 32, 4]` biased-u8 + `O` f32 scales.
pub fn pack_matrix_f32(weights: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    if rows == 0
        || cols == 0
        || !rows.is_multiple_of(VDRAFT_TILE_O)
        || !cols.is_multiple_of(VDRAFT_TILE_K)
    {
        return Err("pack_matrix_f32: shape must be non-zero multiples of (32, 4)".into());
    }
    if weights.len() != rows * cols {
        return Err("pack_matrix_f32: weight length mismatch".into());
    }
    let mut out = vec![0u8; rows * cols + rows * 4];
    let (w_out, s_out) = out.split_at_mut(rows * cols);
    let k_tiles = cols / VDRAFT_TILE_K;
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        let mut max_abs = 0.0f32;
        for &v in row {
            if !v.is_finite() {
                return Err("pack_matrix_f32: non-finite weight".into());
            }
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs == 0.0 {
            1.0f32
        } else {
            max_abs / 127.0f32
        };
        s_out[r * 4..(r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
        let rt = r / VDRAFT_TILE_O;
        let rl = r % VDRAFT_TILE_O;
        for kt in 0..k_tiles {
            let base = (rt * k_tiles + kt) * (VDRAFT_TILE_O * VDRAFT_TILE_K) + rl * VDRAFT_TILE_K;
            for kl in 0..VDRAFT_TILE_K {
                let q = (row[kt * VDRAFT_TILE_K + kl] / scale)
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i32;
                w_out[base + kl] = (q + 128) as u8;
            }
        }
    }
    Ok(out)
}

/// Dequantize a single row `r` from a packed matrix inside an `OXVD01` payload.
#[inline]
pub fn dequant_packed_row(payload: &[u8], spec: &MatrixSpec, row: usize, dst: &mut [f32]) {
    debug_assert!(row < spec.rows && dst.len() == spec.cols);
    let scale = read_f32_le(payload, spec.scales_off + row * 4);
    let k_tiles = spec.cols / VDRAFT_TILE_K;
    let rt = row / VDRAFT_TILE_O;
    let rl = row % VDRAFT_TILE_O;
    for kt in 0..k_tiles {
        let base = spec.weights_off
            + (rt * k_tiles + kt) * (VDRAFT_TILE_O * VDRAFT_TILE_K)
            + rl * VDRAFT_TILE_K;
        for kl in 0..VDRAFT_TILE_K {
            let q = payload[base + kl] as i32 - 128;
            dst[kt * VDRAFT_TILE_K + kl] = (q as f32) * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_sparse_pack_is_rejected_before_reading() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let len = 1_u64 << 33;
        file.as_file().set_len(len).unwrap();
        let err = OxvdPack::from_file(file.path()).err().unwrap();
        assert!(err.contains(&format!("wrong file length {len}")));
    }

    fn make_synthetic_pack() -> OxvdPack {
        let mut payload = vec![0u8; VDRAFT_PAYLOAD_BYTES];
        let mut state: u32 = 0x1234_5678;
        let mut next_f32 = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        for m in &VDRAFT_MATRICES {
            let inv = 1.0 / (m.cols as f32).sqrt();
            let mut w = vec![0.0f32; m.rows * m.cols];
            for v in &mut w {
                *v = next_f32() * inv;
            }
            let packed = pack_matrix_f32(&w, m.rows, m.cols).unwrap();
            payload[m.weights_off..m.weights_off + packed.len()].copy_from_slice(&packed);
        }
        for n in 0..VDRAFT_NORMS {
            let base = VDRAFT_PACKED_BYTES + n * VDRAFT_D * 4;
            for i in 0..VDRAFT_D {
                payload[base + i * 4..base + (i + 1) * 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
        }
        let mut vocab = [0u32; VDRAFT_VOCAB];
        for (i, v) in vocab.iter_mut().enumerate() {
            *v = (i as u32) * 3 + 7;
        }
        OxvdPack::from_payload_and_vocab(&payload, vocab).unwrap()
    }

    #[test]
    fn oxvd01_roundtrip_and_corruption_rejection() {
        let pack = make_synthetic_pack();
        let bytes = pack.to_bytes();
        assert_eq!(bytes.len(), VDRAFT_FILE_BYTES);
        let parsed = OxvdPack::from_bytes(&bytes).expect("valid OXVD01 roundtrip");
        assert_eq!(parsed.checksum, pack.checksum);
        assert_eq!(parsed.vocab_map, pack.vocab_map);
        assert_eq!(parsed.payload, pack.payload);
        assert_eq!(parsed.map_shortlist_tok(0).unwrap(), 7);
        assert_eq!(parsed.map_shortlist_tok(8191).unwrap(), 8191 * 3 + 7);
        assert!(parsed.map_shortlist_tok(8192).is_err());

        // Short length rejected
        assert!(OxvdPack::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        // Bad magic rejected
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(OxvdPack::from_bytes(&bad).is_err());
        // Non-zero header padding rejected
        let mut bad = bytes.clone();
        bad[100] = 1;
        assert!(OxvdPack::from_bytes(&bad).is_err());
        // Duplicate vocab_map entry rejected
        let mut bad = bytes.clone();
        let first = bad[OXVD_PREFIX_BYTES..OXVD_PREFIX_BYTES + 4].to_vec();
        bad[OXVD_PREFIX_BYTES + 4..OXVD_PREFIX_BYTES + 8].copy_from_slice(&first);
        assert!(OxvdPack::from_bytes(&bad).is_err());
        // Corrupted payload CRC rejected
        let mut bad = bytes.clone();
        bad[VDRAFT_HEADER_BYTES] ^= 0x01;
        assert!(OxvdPack::from_bytes(&bad).is_err());
        // Zero biased weight byte rejected even with recomputed CRC
        let mut bad = bytes.clone();
        bad[VDRAFT_HEADER_BYTES] = 0;
        let new_crc = fnv1a32(&bad[VDRAFT_HEADER_BYTES..]);
        bad[64..68].copy_from_slice(&new_crc.to_le_bytes());
        assert!(OxvdPack::from_bytes(&bad).is_err());
        // Negative/zero scale rejected even with recomputed CRC
        let mut bad = bytes.clone();
        let soff = VDRAFT_HEADER_BYTES + VDRAFT_MATRICES[0].scales_off;
        bad[soff..soff + 4].copy_from_slice(&0.0f32.to_le_bytes());
        let new_crc = fnv1a32(&bad[VDRAFT_HEADER_BYTES..]);
        bad[64..68].copy_from_slice(&new_crc.to_le_bytes());
        assert!(OxvdPack::from_bytes(&bad).is_err());
    }
}
