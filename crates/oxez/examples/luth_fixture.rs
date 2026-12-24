use std::io::{self, Write};
fn main() -> io::Result<()> {
    let raw: Vec<_> = (0..32 * 210)
        .map(|i| ((i * 37 + i / 17) & 7) as u8)
        .collect();
    let tile = oxez::luth::encode(&raw).unwrap();
    let mut dst = io::stdout().lock();
    dst.write_all(&(tile.stride() as u32).to_le_bytes())?;
    for v in oxez::luth::table() {
        dst.write_all(&v.to_le_bytes())?
    }
    dst.write_all(tile.streams())?;
    dst.write_all(&raw)
}
