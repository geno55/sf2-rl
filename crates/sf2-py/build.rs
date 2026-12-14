use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    println!("cargo:rerun-if-changed=../sf2-defs/src/lib.rs");
    println!("cargo:rerun-if-changed=../sf2-sim/src/lib.rs");
    println!("cargo:rerun-if-changed=../sf2-env/src/lib.rs");

    let sha = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "dev-uncommitted".to_string());

    println!("cargo:rustc-env=SF2_ENGINE_GIT_SHA={sha}");
}
