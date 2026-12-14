// SPDX-License-Identifier: MIT
//! Write an offline, shape-specific FP16 leaf to a new file.
use std::{fs::File, io::Write};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut dims = std::env::args().skip(1);
    if dims.len() != 3 {
        return Err("usage: hex_jit M N K".into());
    }
    let mut dim = || dims.next().unwrap().parse::<u32>();
    let (name, image) = oxn::hex_jit::kernel_image(dim()?, dim()?, dim()?)?;
    File::create_new(&name)?.write_all(&image)?;
    println!("{name}");
    Ok(())
}
