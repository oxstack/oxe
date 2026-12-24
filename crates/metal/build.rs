fn main() {
    if std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin") {
        let mut build = cc::Build::new();
        if cfg!(feature = "mini-fused-gate") {
            build.define("MINI_FUSED_GATE", None);
        }
        if cfg!(feature = "mini-gpu-gate") {
            build.define("MINI_GPU_GATE", None);
        }
        if cfg!(feature = "mini-gemv") {
            build.define("MINI_GEMV", None);
        }
        if cfg!(feature = "mini-experimental") {
            build.define("MINI_EXPERIMENTAL", None);
        }
        if cfg!(feature = "mini-stage8") {
            build.define("MINI_STAGE8", None);
        }
        if cfg!(any(feature = "mini-stage8", feature = "mini-shared-gqa")) {
            build.define("MINI_SHARED_GQA", None);
        }
        build
            .define(
                "PROFILE_ENV",
                Some(format!("\"{}\"", "OXE_METAL_RESIDENT_PROFILE").as_str()),
            )
            .define(
                "LAYER_STREAM_ENV",
                Some(format!("\"{}\"", "OXE_METAL_LAYER_STREAM").as_str()),
            )
            .cpp(true)
            .flag("-std=c++17")
            .flag("-fobjc-arc")
            .file("src/graph.mm")
            .file("src/moe.mm")
            .compile("oxe_graph");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rerun-if-changed=src/graph.mm");
        println!("cargo:rerun-if-changed=src/profile.h");
        println!("cargo:rerun-if-changed=src/layer_stream.h");
        println!("cargo:rerun-if-changed=src/moe.mm");
    }
}
