fn main() {
    println!("cargo:rerun-if-changed=src/mtp_screen.S");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") {
        cc::Build::new()
            .file("src/mtp_screen.S")
            .flag("-march=armv8.2-a+dotprod")
            .compile("nemo_screen");
    }
}
