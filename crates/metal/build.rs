fn main() {
    if std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin") {
        cc::Build::new()
            .cpp(true)
            .flag("-std=c++17")
            .flag("-fobjc-arc")
            .file("src/graph.mm")
            .file("src/moe.mm")
            .compile("oxe_graph");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rerun-if-changed=src/graph.mm");
        println!("cargo:rerun-if-changed=src/moe.mm");
    }
}
