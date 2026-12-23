//! Redirect stdout to oxe.toml. The measurement report goes to stderr.
fn main() -> std::io::Result<()> {
    let report = oxe_core::calibrate::calibrate()?;
    eprintln!("{report:#?}");
    print!("{}", report.config);
    Ok(())
}
