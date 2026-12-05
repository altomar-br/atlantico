use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=src/metal/bridge.m");
        println!("cargo:rerun-if-changed=src/metal/kernels.metal");

        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR ausente"));
        let obj = out_dir.join("atlantico_metal_bridge.o");
        let lib = out_dir.join("libatlantico_metal_bridge.a");

        let status = Command::new("clang")
            .args([
                "-c",
                "-O3",
                "-fobjc-arc",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-x",
                "objective-c",
                "src/metal/bridge.m",
                "-o",
            ])
            .arg(&obj)
            .status()
            .expect("falha ao invocar clang para src/metal/bridge.m");
        assert!(
            status.success(),
            "clang falhou ao compilar src/metal/bridge.m"
        );

        let ar = Command::new("ar")
            .args(["crs"])
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("falha ao invocar ar para libatlantico_metal_bridge.a");
        assert!(
            ar.success(),
            "ar falhou ao empacotar libatlantico_metal_bridge.a"
        );

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=atlantico_metal_bridge");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
