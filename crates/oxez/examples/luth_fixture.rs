use std::io::{self, Read, Seek, SeekFrom, Write};

fn main() -> io::Result<()> {
    let mut dst = io::BufWriter::new(io::stdout().lock());
    let mut raw = [0u8; 32 * 210];
    if let Some(path) = std::env::args_os().nth(1) {
        // A zero stride tags a full MiniCPM5 Q6_K output head. Frame each
        // tile independently so neither side needs a second corpus copy.
        let mut file = io::BufReader::new(std::fs::File::open(path)?);
        let tensor = oxez::census::directory(&mut file)?
            .into_iter()
            .find(|t| {
                t.name == "output.weight"
                    && t.id == oxez::Kind::Q6K as u32
                    && t.size == 130560 * 8 * 210
            })
            .ok_or_else(|| io::Error::other("expected 130560 x 2048 Q6_K output.weight"))?;
        file.seek(SeekFrom::Start(tensor.offset))?;
        dst.write_all(&0u32.to_le_bytes())?;
        table(&mut dst)?;
        for _ in 0..tensor.size / raw.len() as u64 {
            file.read_exact(&mut raw)?;
            let tile = oxez::luth::encode(&raw).unwrap();
            dst.write_all(&(tile.stride() as u32).to_le_bytes())?;
            dst.write_all(tile.streams())?;
            dst.write_all(&raw)?;
        }
    } else {
        for (i, x) in raw.iter_mut().enumerate() {
            *x = ((i * 37 + i / 17) & 7) as u8;
        }
        let tile = oxez::luth::encode(&raw).unwrap();
        dst.write_all(&(tile.stride() as u32).to_le_bytes())?;
        table(&mut dst)?;
        dst.write_all(tile.streams())?;
        dst.write_all(&raw)?;
    }
    dst.flush()
}

fn table(dst: &mut impl Write) -> io::Result<()> {
    for v in oxez::luth::table() {
        dst.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}
