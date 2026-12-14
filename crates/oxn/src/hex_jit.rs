// SPDX-License-Identifier: MIT
//! Host-side v73 code generation. This module neither maps executable memory nor
//! dispatches code on the DSP. All instruction words are in host byte order.
mod elf;
pub use elf::shared_object;

type Result<T> = std::result::Result<T, &'static str>;

/// Registers are numbered 0..31. Arithmetic operands are destination first.
/// The subset deliberately excludes duplex, predication and new-value forwarding.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    Add(u8, u8, u8),
    AddI(u8, u8, i16),
    Nop,
    Return,
    /// Start at the next packet.
    Loop0(u16),
    /// Aligned 128-byte VMEM, vector register then scalar base.
    Load(u8, u8),
    Store(u8, u8),
    VAddW(u8, u8, u8),
    /// Signed halfwords to a pair of word vectors (even low destination).
    VMpyH(u8, u8, u8),
    VShuffH(u8, u8),
    Clear,
    ClearHf,
    Bias(u8),
    /// Activation base/range followed by weight base/range. Always two slots.
    DotUb(u8, u8, u8, u8),
    DotHf(u8, u8, u8, u8),
    AfterUb(u8, u8, bool),
    AfterUh(u8, u8),
    AfterHf(u8, u8),
    CvtHf(u8),
    StoreCvt(u8, u8),
}

const MID: u32 = 1 << 14;
const LOOP: u32 = 2 << 14;
const END: u32 = 3 << 14;

fn reg(n: u8) -> Result<u32> {
    if n >= 32 {
        return Err("register out of range");
    }
    Ok(n.into())
}
fn fields(s: u8, t: u8) -> Result<u32> {
    Ok(reg(s)? << 16 | reg(t)? << 8)
}

/// Encode one packet transactionally. Only independent scalar adds may
/// precede a matrix pair. Other specialized operations issue alone.
pub fn packet(out: &mut Vec<u32>, ops: &[Op], endloop0: bool) -> Result<()> {
    use Op::*;
    if !(1..=4).contains(&ops.len()) || (endloop0 && ops.len() < 2) {
        return Err("invalid packet size");
    }
    let mut words = [0; 4];
    let mut writes = 0;
    let mut len = ops.len();
    for (i, &op) in ops.iter().enumerate() {
        match op {
            Add(d, ..) | AddI(d, ..) => {
                let bit = 1u32 << reg(d)?;
                if writes & bit != 0 {
                    return Err("duplicate destination");
                }
                writes |= bit;
            }
            Nop => (),
            DotHf(..) | DotUb(..) if i + 1 == ops.len() && i <= 2 && !endloop0 => len += 1,
            DotHf(..) | DotUb(..) => return Err("invalid matrix pair position"),
            _ if ops.len() != 1 => return Err("requires solo issue"),
            _ => (),
        }
        words[i] = match op {
            Nop => 0x7f000000,
            Return => 0x529f0000,
            Add(d, s, t) => 0xf3000000 | fields(s, t)? | reg(d)?,
            AddI(d, s, k) => {
                let k = u32::from(k as u16);
                0xb0000000 | (k >> 9) << 21 | reg(s)? << 16 | (k & 511) << 5 | reg(d)?
            }
            Loop0(n) => {
                if !(1..=1023).contains(&n) {
                    return Err("loop count out of range");
                }
                let n = u32::from(n);
                0x69000008 | (n >> 5) << 16 | (n & 28) << 3 | (n & 3)
            }
            Load(v, s) => 0x28000000 | reg(s)? << 16 | reg(v)?,
            Store(v, s) => 0x28200000 | reg(s)? << 16 | reg(v)?,
            VAddW(d, s, t) => 0x1c400000 | fields(t, s)? | reg(d)?,
            VMpyH(d, s, t) => {
                if d % 2 != 0 {
                    return Err("odd vector pair");
                }
                0x1c0000e0 | fields(t, s)? | reg(d)?
            }
            VShuffH(d, s) => 0x1e0100e0 | reg(s)? << 8 | reg(d)?,
            Clear => 0xa6e00011,
            ClearHf => 0xa6e00013,
            Bias(s) => 0x920003fe | reg(s)? << 16,
            DotUb(a, ar, w, wr) | DotHf(a, ar, w, wr) => {
                let (act, wt) = if matches!(op, DotHf(..)) {
                    (0xe2, 0xef)
                } else {
                    (0xe0, 0xe0)
                };
                words[i + 1] = 0x92002000 | wt | fields(w, wr)?;
                0x92000000 | act | fields(a, ar)?
            }
            AfterUb(s, t, retain) => 0xa6e00006 | fields(s, t)? | u32::from(retain) << 3,
            AfterUh(s, t) => 0xa6e0200b | fields(s, t)?,
            AfterHf(s, t) => 0xa6e02004 | fields(s, t)?,
            CvtHf(s) => 0xa6e01a10 | reg(s)? << 16,
            StoreCvt(s, t) => 0xa6e00018 | fields(s, t)?,
        };
    }
    for (i, w) in words[..len].iter_mut().enumerate() {
        *w |= if i + 1 == len {
            END
        } else if i == 0 && endloop0 {
            LOOP
        } else {
            MID
        };
    }
    out.extend_from_slice(&words[..len]);
    Ok(())
}

/// Reject unknown words as well as HVX. This is a T0 opcode allowlist for
/// this emitter, not a general Hexagon decoder or control-flow validator.
pub fn verify_t0(words: &[u32]) -> Result<()> {
    if words.is_empty() {
        return Err("empty T0 stream");
    }
    for packet in words.split_inclusive(|w| w & END == END) {
        if packet.len() > 4 || packet.last().unwrap() & END != END {
            return Err("incomplete or oversized packet");
        }
        let mut pair = None;
        for (i, &word) in packet.iter().enumerate() {
            let parse = word & END;
            let w = word & !END;
            if parse == 0 || (parse == LOOP && i != 0) {
                return Err("bad parse bits");
            }
            // Ignore only Rs and Rt. A weight must immediately follow
            // its matching activation and close the packet.
            let mx = w & !0x001f1f00;
            if let Some(weight) = pair.take() {
                if parse != END || mx != weight {
                    return Err("invalid weight");
                }
            } else if matches!(mx, 0x920000e0 | 0x920000e2) {
                if parse != MID {
                    return Err("split pair");
                }
                pair = Some(if mx == 0x920000e0 {
                    0x920020e0
                } else {
                    0x920020ef
                });
            } else if !known_t0_instruction(w, parse) {
                return Err("HVX or unknown instruction on T0");
            }
        }
    }
    Ok(())
}

fn known_t0_instruction(w: u32, parse: u32) -> bool {
    let scalar = w >> 28 == 0xb // add immediate
        || w & !0x001f1f1f == 0xf3000000 // add register
        || w & !0x001f00e3 == 0x69000008 // loop0
        || matches!(w, 0x7f000000 | 0x529f0000); // nop, jumpr r31
    let constant = (w & !0x13fff == 0 && parse == MID) || w & !0x00df3fff == 0x78000000;
    let matrix = matches!(w, 0xa6e00011 | 0xa6e00013)
        || matches!(w & !0x001f0000, 0x920003fe | 0xa6e01a10)
        || matches!(
            w & !0x001f1f00,
            0xa6e00006 | 0xa6e0000e | 0xa6e0200b | 0xa6e02004 | 0xa6e00018
        );
    scalar || constant || matrix
}

// A2_tfrsi, with an extender only when the positive value exceeds i16.
// Private callers materialize at most 1 MiB (one 32 x 16384 FP16 panel).
fn constant(out: &mut Vec<u32>, d: u32, k: u32) {
    let imm = if k <= 32767 {
        (k & 511) << 5 | ((k >> 9) & 31) << 16 | (k >> 14) << 22
    } else {
        out.push(MID | ((k >> 6) & 0x3fff) | ((k >> 20) << 16));
        (k & 63) << 5
    };
    out.push(0x78000000 | END | imm | d);
}

/// Generate the leaf and its named shared object as a single operation.
/// Returns the SONAME and the corresponding file bytes.
pub fn kernel_image(m: u32, n: u32, k: u32) -> Result<(String, Vec<u8>)> {
    let code = microkernel(m, n, k)?;
    let name = format!("oxn_fp16_{m}x{n}x{k}");
    Ok((
        format!("liboxn_jit_{name}.so"),
        shared_object(&name, &code)?,
    ))
}

/// FP16 tiled block, equivalent layout to oxn_hmx_dot_block with row-major
/// output tiles. r0=output, r1=activation, r2=weights, r3=scales in VTCM.
/// Caller supplies aligned disjoint buffers and owns the matrix unit.
pub fn microkernel(m: u32, n: u32, k: u32) -> Result<Vec<u32>> {
    use Op::*;
    for dim in [m, n, k] {
        if dim == 0 || dim > 16384 || dim % 32 != 0 {
            return Err("expected whole 32-element tiles");
        }
    }
    // Bound both VTCM footprint and straight-line code before allocation.
    let footprint = 2 * (m * k + n * k + m * n);
    if footprint > 8 * 1024 * 1024 - 4096 {
        return Err("block exceeds VTCM budget");
    }
    let rows = m / 32;
    let cols = n / 32;
    let chunks = k.div_ceil(1024);
    let tail = k % 1024 * 64;
    let mut code = Vec::with_capacity((16 + rows * (3 + cols * (3 + 4 * chunks))) as usize);
    packet(&mut code, &[Bias(3)], false)?;
    if k >= 1024 {
        constant(&mut code, 4, 65536);
        constant(&mut code, 5, 65535);
    }
    if tail != 0 {
        constant(&mut code, 6, tail - 1);
        constant(&mut code, 11, tail);
    }
    constant(&mut code, 7, 0);
    if rows > 1 {
        constant(&mut code, 10, k * 64)
    }
    for row in 0..rows {
        packet(&mut code, &[AddI(8, 1, 0), AddI(9, 2, 0)], false)?;
        for _ in 0..cols {
            packet(&mut code, &[ClearHf], false)?;
            for chunk in 0..chunks {
                let last = chunk + 1 == chunks;
                let (step, range) = if last && tail != 0 { (11, 6) } else { (4, 5) };
                // All reads see the old pointers. Rewind A on the last
                // multiply, so the next output tile needs no setup cycle.
                let next_a = if last { AddI(8, 1, 0) } else { Add(8, 8, step) };
                packet(
                    &mut code,
                    &[next_a, Add(9, 9, step), DotHf(8, range, 9, range)],
                    false,
                )?;
            }
            packet(&mut code, &[AfterHf(0, 7)], false)?;
            packet(&mut code, &[AddI(0, 0, 2048)], false)?;
        }
        if row + 1 < rows {
            packet(&mut code, &[Add(1, 1, 10)], false)?;
        }
    }
    packet(&mut code, &[Return], false)?;
    verify_t0(&code)?;
    Ok(code)
}

#[cfg(test)]
mod tests;
