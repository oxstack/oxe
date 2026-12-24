fn main() {
    println!("cargo:rerun-if-changed=src/oxe_silicon_burst_engine.c");
    println!("cargo:rerun-if-changed=include/oxe_engine.h");
    println!("cargo:rerun-if-changed=include/oxe_silicon_abi.h");
    println!("cargo:rerun-if-changed=src/reference.c");
    cc::Build::new()
        .include("include")
        .std("c99")
        .define("_POSIX_C_SOURCE", "200809L")
        .flag("-ffp-contract=off")
        .file("src/oxe_silicon_burst_engine.c")
        .file("src/reference.c")
        .compile("oxe_reference");
}
