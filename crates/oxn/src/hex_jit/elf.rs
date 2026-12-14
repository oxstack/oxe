// SPDX-License-Identifier: MIT
//! Minimal little-endian ELF32 following open_abi/v73.ld and ggml/htp-swiv.py.
use super::Result;

fn words(buf: &mut Vec<u8>, values: &[u32]) {
    for value in values {
        buf.extend(value.to_le_bytes());
    }
}
fn string(buf: &mut Vec<u8>, s: &str) -> u32 {
    let offset = buf.len() as u32;
    buf.extend(s.as_bytes());
    buf.push(0);
    offset
}
fn align(buf: &mut Vec<u8>, alignment: usize) {
    buf.resize(buf.len().next_multiple_of(alignment), 0);
}
fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = !0u32;
    for &b in parts.iter().flat_map(|p| p.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

/// Wrap a trusted position-independent leaf in liboxn_jit_<name>.so.
/// The sole dynamic symbol is named after the leaf. No relocations or CRT.
pub fn shared_object(name: &str, code: &[u32]) -> Result<Vec<u8>> {
    // Bounds keep all section sizes and file offsets well within ELF32.
    if name.is_empty()
        || name.len() > 96
        || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err("invalid leaf name");
    }
    if code.is_empty() || code.len() > 256 * 1024 {
        return Err("invalid text size");
    }
    let mut strings = vec![0];
    let libc = string(&mut strings, "libc.so");
    let gcc = string(&mut strings, "libgcc.so");
    let soname = string(&mut strings, &format!("liboxn_jit_{name}.so"));
    let symbol = string(&mut strings, name);

    const PHOFF: u32 = 52;
    const SYM: u32 = PHOFF + 3 * 32;
    const STR: u32 = SYM + 2 * 16;
    let mut file = vec![0; STR as usize];
    file.extend(&strings);
    align(&mut file, 4);
    let hash = file.len() as u32;
    // SysV hash with one bucket, null symbol and one defined symbol.
    words(&mut file, &[1, 2, 1, 0, 0]);
    align(&mut file, 16);
    let text = file.len() as u32;
    let size = code.len() as u32 * 4;
    words(&mut file, code);
    let rx = file.len() as u32;
    align(&mut file, 4096);
    let rw = file.len() as u32;
    for (tag, value) in [
        (1, libc),
        (1, gcc),
        (14, soname),
        (4, hash),
        (5, STR),
        (6, SYM),
        (10, strings.len() as u32),
        (11, 16),
        (0, 0),
    ] {
        words(&mut file, &[tag, value]);
    }
    let dynamic = file.len() as u32 - rw;
    let mut headers = b"\x7fELF\x01\x01\x01".to_vec();
    headers.resize(16, 0);
    let mut names = vec![0];
    let mut sections = vec![0; 40];
    // name, type, flags, offset, size, link, info, alignment, entry size
    for (label, ty, flags, off, len, link, info, alignment, ent) in [
        (".dynsym", 11, 2, SYM, 32, 2, 1, 4, 16),
        (".dynstr", 3, 2, STR, strings.len() as u32, 0, 0, 1, 0),
        (".hash", 5, 2, hash, 20, 1, 0, 4, 4),
        (".text", 1, 6, text, size, 0, 0, 16, 0),
        (".dynamic", 6, 3, rw, dynamic, 2, 0, 4, 8),
    ] {
        words(
            &mut sections,
            &[
                string(&mut names, label),
                ty,
                flags,
                off,
                off,
                len,
                link,
                info,
                alignment,
                ent,
            ],
        );
    }
    let shstr = string(&mut names, ".shstrtab");
    words(
        &mut sections,
        &[
            shstr,
            3,
            0,
            0,
            file.len() as u32,
            names.len() as u32,
            0,
            0,
            1,
            0,
        ],
    );
    file.extend(names);
    align(&mut file, 4);
    let shoff = file.len() as u32;
    let swiv = shoff + 8 * 40;
    words(&mut sections, &[0, 0xd3574956, 0, 0, swiv, 16, 0, 0, 0, 0]);
    file.extend(sections);

    // Pack adjacent Elf32_Half fields low half first. ET_DYN, EM_HEXAGON.
    words(
        &mut headers,
        &[
            3 | (164 << 16),
            1,
            0,
            PHOFF,
            shoff,
            0x73,
            52 | (32 << 16),
            3 | (40 << 16),
            8 | (6 << 16),
        ],
    );
    for (ty, off, len, flags, alignment) in [
        (1, 0, rx, 5, 4096),
        (1, rw, dynamic, 6, 4096),
        (2, rw, dynamic, 6, 4),
    ] {
        words(
            &mut headers,
            &[ty, off, off, off, len, len, flags, alignment],
        );
    }
    headers.resize(SYM as usize + 16, 0);
    // GLOBAL FUNC, default visibility, section 4.
    words(&mut headers, &[symbol, text, size, 0x12 | (4 << 16)]);
    file[..headers.len()].copy_from_slice(&headers);
    let crc = crc32(&[
        &file[..rx as usize],
        &file[rw as usize..(rw + dynamic) as usize],
    ]);
    file.extend(b"SWIV");
    words(&mut file, &[crc, 0, 0]);
    Ok(file)
}

#[test]
fn standard_crc() {
    assert_eq!(crc32(&[b"1234", b"56789"]), 0xcbf43926);
}
