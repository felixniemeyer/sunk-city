use std::{env, path::PathBuf, process::Command};

fn main() {
    let source = "shaders/planar.comp";
    println!("cargo:rerun-if-changed={source}");
    let target = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("planar.spv");
    let status = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.1", "-o"])
        .arg(target)
        .arg(source)
        .status()
        .expect("install glslangValidator to compile the planar CA");
    assert!(status.success(), "planar shader compilation failed");
}
