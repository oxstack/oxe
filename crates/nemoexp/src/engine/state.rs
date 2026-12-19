//! CPU checkpoints. All dimensions come from the validated plan, never the reader.
//! The segmented store wraps its KV blocks in its own checksums.
use super::*;
use crate::{descriptor::Mixer, graph::Kv};
use half::{f16, slice::HalfFloatSliceExt};
use std::io::{self, Read, Write};

const MAGIC: &[u8; 11] = b"NEMOSTATE01";
const VERSION: u32 = 1;
const KV_LAYOUT: u32 = 1;
const MTP: usize = 40;

fn io_error(e: io::Error) -> String {
    format!("Nano state: {e}")
}

struct Checked<T> {
    stream: T,
    crc: crc32fast::Hasher,
}
impl<T: Write> Write for Checked<T> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.stream.write(buf)?;
        self.crc.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}
impl<T: Read> Read for Checked<T> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.stream.read(buf)?;
        self.crc.update(&buf[..n]);
        Ok(n)
    }
}

fn gdp_lengths(s: Shape) -> (usize, usize) {
    (s.heads * s.dk * s.dv, 3 * s.heads * (4 * s.dk + 3 * s.dv))
}

impl NemoSession {
    pub fn state_id(&self) -> String {
        format!(
            "nano-cpu-v{VERSION} kv=f16-index-v{KV_LAYOUT} mtp={} {} {}",
            self.graph.shared.mtp_enabled,
            std::env::consts::ARCH,
            blake3::Hash::from(self.graph.shared.plan.fingerprint)
        )
    }

    fn layers(&self, mixer: Mixer) -> impl Iterator<Item = usize> + '_ {
        self.graph
            .shared
            .plan
            .blocks
            .iter()
            .enumerate()
            .filter(move |(i, (b, _))| {
                b.mixer == mixer && (*i != MTP || self.graph.shared.mtp_enabled)
            })
            .map(|(i, _)| i)
    }

    pub fn kv_row_bytes(&self) -> usize {
        let s = self.graph.s;
        self.layers(Mixer::Dsa).count() * 2 * (2 * s.att + s.idx)
    }

    // A single canonical header also validates the exact checkpoint position,
    // hidden width, GDP lengths, KV strides and MTP configuration on read.
    fn header(&self, n: usize, full: bool) -> Vec<u8> {
        let s = self.graph.s;
        let (state, conv) = gdp_lengths(s);
        let mut h = MAGIC.to_vec();
        h.extend(VERSION.to_le_bytes());
        h.extend(self.graph.shared.plan.fingerprint);
        h.extend(KV_LAYOUT.to_le_bytes());
        h.extend([
            u8::from(full),
            u8::from(self.graph.shared.mtp_enabled),
            u8::from(cfg!(target_endian = "little")),
        ]);
        for v in [
            n,
            s.d,
            s.vocab,
            state,
            conv,
            s.att,
            s.idx,
            self.layers(Mixer::Gdp).count(),
            self.layers(Mixer::Dsa).count(),
        ] {
            h.extend((v as u64).to_le_bytes());
        }
        h
    }

    pub fn state_size(&self) -> usize {
        let n = self.tokens.len();
        let (state, conv) = gdp_lengths(self.graph.s);
        self.header(n, true).len()
            + 1
            + 4
            + n * (4 + self.kv_row_bytes())
            + if n == 0 {
                0
            } else {
                4 * self.graph.s.d + self.layers(Mixer::Gdp).count() * (1 + 4 * (state + conv))
            }
    }

    pub fn save_state(&self, w: &mut dyn Write) -> Result<()> {
        self.write_checkpoint(None, true, w)
    }

    pub fn save_live_snapshot(&self, w: &mut dyn Write) -> Result<()> {
        self.write_checkpoint(None, false, w)
    }

    pub fn save_snapshot(&self, snap: &Snapshot, w: &mut dyn Write) -> Result<()> {
        if snap.fingerprint != self.graph.shared.plan.fingerprint
            || !self.tokens.starts_with(&snap.tokens)
        {
            return Err("Nano snapshot does not match live prefix".into());
        }
        self.write_checkpoint(Some(snap), false, w)
    }

    fn write_checkpoint(
        &self,
        snap: Option<&Snapshot>,
        full: bool,
        stream: &mut dyn Write,
    ) -> Result<()> {
        let (tokens, last, bank, depth) = match snap {
            Some(s) => (&s.tokens, &s.last, &s.gdp, s.depth),
            None => (&self.tokens, &self.last, &self.bank, self.depth),
        };
        let n = tokens.len();
        let mut w = Checked {
            stream,
            crc: crc32fast::Hasher::new(),
        };
        w.write_all(&self.header(n, full)).map_err(io_error)?;
        // Zero is a transient probe cooldown. Preserve the existing 1..=3
        // checkpoint format and probe one row on cold restore.
        w.write_all(&[depth.max(1) as u8]).map_err(io_error)?;
        w.write_all(bytemuck::cast_slice(tokens))
            .map_err(io_error)?;
        w.write_all(bytemuck::cast_slice(last)).map_err(io_error)?;
        if n > 0 {
            for i in self.layers(Mixer::Gdp) {
                let g = &bank[i];
                w.write_all(&[g.oldest as u8]).map_err(io_error)?;
                w.write_all(bytemuck::cast_slice(&g.state))
                    .map_err(io_error)?;
                w.write_all(bytemuck::cast_slice(&g.conv))
                    .map_err(io_error)?;
            }
        }
        if full {
            self.save_rows(0, n, &mut w)?;
        }
        w.stream
            .write_all(&w.crc.finalize().to_le_bytes())
            .map_err(io_error)
    }

    // MTP's first row predicts from hidden[0] and token[1]. A zero slot at
    // position zero keeps every segment the same number of bytes per token.
    pub fn save_rows(&self, a: usize, b: usize, w: &mut dyn Write) -> Result<()> {
        if a > b || b > self.tokens.len() {
            return Err("invalid Nano KV range".into());
        }
        let s = self.graph.s;
        for i in self.layers(Mixer::Dsa) {
            let kv = &self.graph.kv[i];
            let lag = usize::from(i == MTP);
            if lag == 1 && a == 0 && b > 0 {
                w.write_all(&vec![0; 2 * (2 * s.att + s.idx)])
                    .map_err(io_error)?;
            }
            for (data, stride) in [(&kv.rows, 2 * s.att), (&kv.index, s.idx)] {
                let part = data
                    .get(a.saturating_sub(lag) * stride..b.saturating_sub(lag) * stride)
                    .ok_or("incomplete Nano KV")?;
                w.write_all(bytemuck::cast_slice(part.reinterpret_cast()))
                    .map_err(io_error)?;
            }
        }
        Ok(())
    }

    /// Segmented restores follow the server protocol. Load consecutive blocks,
    /// then commit exactly one recurrent checkpoint. Reset on any block error.
    pub fn load_rows(&mut self, a: usize, b: usize, r: &mut dyn Read) -> Result<()> {
        if a > b || b > self.ctx {
            return Err("invalid Nano KV range".into());
        }
        let shared = self.shared();
        if b > self.reserved {
            let mut arena = shared.lock()?;
            self.ensure(&mut arena, b - self.tokens.len())?;
        }
        read_rows(&shared, &mut self.graph.kv, a, b, r)
    }

    pub fn load_snapshot(&mut self, r: &mut dyn Read, n: usize) -> Result<()> {
        self.read_checkpoint(r, n, false)
    }

    pub fn load_state(&mut self, r: &mut dyn Read, n: usize) -> Result<()> {
        self.read_checkpoint(r, n, true)
    }

    fn read_checkpoint(&mut self, stream: &mut dyn Read, n: usize, full: bool) -> Result<()> {
        if n > self.ctx {
            return Err("Nano checkpoint exceeds context".into());
        }
        let mut r = Checked {
            stream,
            crc: crc32fast::Hasher::new(),
        };
        let expected = self.header(n, full);
        let mut header = vec![0; expected.len()];
        r.read_exact(&mut header).map_err(io_error)?;
        if header != expected {
            return Err("Nano checkpoint identity, layout or position mismatch".into());
        }
        let mut byte = [0];
        r.read_exact(&mut byte).map_err(io_error)?;
        let depth = usize::from(byte[0]);
        if !(1..=INITIAL_DEPTH).contains(&depth) {
            return Err("invalid Nano draft depth".into());
        }
        let s = self.graph.s;
        let (state, conv) = gdp_lengths(s);
        let mut tokens = vec![0u32; n];
        r.read_exact(bytemuck::cast_slice_mut(&mut tokens))
            .map_err(io_error)?;
        if tokens.iter().any(|&t| t as usize >= s.vocab) {
            return Err("invalid Nano checkpoint token".into());
        }
        let mut last = vec![0f32; if n == 0 { 0 } else { s.d }];
        r.read_exact(bytemuck::cast_slice_mut(&mut last))
            .map_err(io_error)?;
        let mut bank = vec![Gdp::default(); MTP];
        if n > 0 {
            for i in self.layers(Mixer::Gdp) {
                r.read_exact(&mut byte).map_err(io_error)?;
                let g = &mut bank[i];
                g.oldest = usize::from(byte[0]);
                if g.oldest != n % 3 {
                    return Err("invalid Nano convolution ring".into());
                }
                g.state.resize(state, 0.);
                g.conv.resize(conv, 0.);
                r.read_exact(bytemuck::cast_slice_mut(&mut g.state))
                    .map_err(io_error)?;
                r.read_exact(bytemuck::cast_slice_mut(&mut g.conv))
                    .map_err(io_error)?;
            }
        }
        let shared = self.shared();
        if full {
            if self.tokens.is_empty() {
                // No live prefix to preserve. Reuse the already charged KV.
                let reserved = self.reserved;
                let result = self.load_rows(0, n, &mut r).and_then(|_| finish(r));
                if result.is_err() {
                    self.truncate(0);
                    if self.reserved > reserved {
                        for kv in &mut self.graph.kv {
                            kv.rows.shrink_to(reserved * 2 * s.att);
                            kv.index.shrink_to(reserved * s.idx);
                            kv.decode_index.shrink_to(reserved * s.idx);
                        }
                        let growth = (self.reserved - reserved) as u64 * KV_BYTES;
                        shared.lock()?.release(growth, shared.available);
                        self.reserved = reserved;
                    }
                }
                result?;
            } else {
                // Keep the live bank and rollback window intact until EOF and CRC.
                let next = n
                    .next_multiple_of(CHUNK)
                    .min(self.ctx)
                    .max(weights::initial(self.ctx, shared.grow));
                let bytes = next as u64 * KV_BYTES;
                let mut arena = shared.lock()?;
                arena.charge(bytes, shared.available)?;
                let mut staged: Vec<Kv> = (0..self.graph.kv.len()).map(|_| Kv::default()).collect();
                let result = (|| {
                    for i in self.layers(Mixer::Dsa) {
                        staged[i].reserve(s, next)?;
                    }
                    read_rows(&shared, &mut staged, 0, n, &mut r)?;
                    finish(r)
                })();
                if let Err(e) = result {
                    drop(staged);
                    arena.release(bytes, shared.available);
                    return Err(e);
                }
                self.graph.kv = staged;
                arena.release(self.reserved as u64 * KV_BYTES, shared.available);
                self.reserved = next;
            }
        } else {
            finish(r)?;
            for i in self.layers(Mixer::Dsa) {
                let len = n.saturating_sub(usize::from(i == MTP));
                let kv = &self.graph.kv[i];
                if kv.rows.len() < len * 2 * s.att || kv.index.len() < len * s.idx {
                    return Err("missing Nano checkpoint KV".into());
                }
            }
            for (i, kv) in self.graph.kv.iter_mut().enumerate() {
                kv.truncate(s, n.saturating_sub(usize::from(i == MTP)));
            }
        }
        self.bank = bank;
        self.tokens = tokens;
        self.last = last;
        self.depth = depth;
        self.control = Default::default();
        self.window = None;
        Ok(())
    }
}

fn finish(r: Checked<&mut dyn Read>) -> Result<()> {
    let mut sum = [0; 4];
    r.stream.read_exact(&mut sum).map_err(io_error)?;
    if sum != r.crc.finalize().to_le_bytes() || r.stream.read(&mut [0]).map_err(io_error)? != 0 {
        return Err("Nano checkpoint checksum or length mismatch".into());
    }
    Ok(())
}

fn read_rows(
    shared: &NemoShared,
    kv: &mut [Kv],
    a: usize,
    b: usize,
    r: &mut dyn Read,
) -> Result<()> {
    let s = shared.shape;
    for (i, (k, (block, _))) in kv.iter_mut().zip(&shared.plan.blocks).enumerate() {
        if block.mixer != Mixer::Dsa || (i == MTP && !shared.mtp_enabled) {
            continue;
        }
        let lag = usize::from(i == MTP);
        if lag == 1 && a == 0 && b > 0 {
            let mut pad = vec![0; 2 * (2 * s.att + s.idx)];
            r.read_exact(&mut pad).map_err(io_error)?;
            if pad.iter().any(|&v| v != 0) {
                return Err("invalid Nano MTP padding".into());
            }
        }
        // A restore can overwrite an existing suffix, even on a short read.
        k.decode_index.truncate(a.saturating_sub(lag) * s.idx);
        for (data, stride) in [(&mut k.rows, 2 * s.att), (&mut k.index, s.idx)] {
            let start = a.saturating_sub(lag) * stride;
            if data.len() < start {
                return Err("gap in Nano KV blocks".into());
            }
            data.resize(b.saturating_sub(lag) * stride, f16::ZERO);
            r.read_exact(bytemuck::cast_slice_mut(
                data[start..].reinterpret_cast_mut(),
            ))
            .map_err(io_error)?;
        }
    }
    Ok(())
}
