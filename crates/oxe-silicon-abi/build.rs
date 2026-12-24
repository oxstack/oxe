fn main() {
    println!("cargo:rerun-if-changed=include/oxe_silicon_abi.h");
    println!("cargo:rerun-if-changed=src/reference.c");
    cc::Build::new()
        .include("include")
        .std("c99")
        .file("src/reference.c")
        .compile("oxe_reference");
}
