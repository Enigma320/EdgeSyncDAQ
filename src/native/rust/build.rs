//! Build script: links system encoder libraries and optional Basler Pylon shim.

use std::env;
use std::path::Path;
use std::process::Command;

fn run_tool(program: &str, args: &[&str], output: &str) {
    match Command::new(program).args(args).status() {
        Ok(status) if status.success() => {}
        Ok(status) => panic!("{program} failed with status {status} while building {output}"),
        Err(error) => panic!("failed to run {program} for {output}: {error}"),
    }
}

fn main() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let version_path = manifest_dir.join("../../../src/edgesyncdaq/_version.py");
    println!("cargo:rerun-if-changed={}", version_path.display());
    let version_source = std::fs::read_to_string(&version_path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", version_path.display()));
    let version = version_source
        .lines()
        .find_map(|line| {
            let rest = line.trim().strip_prefix("__version__")?;
            let (_, value) = rest.split_once('=')?;
            Some(value.trim().trim_matches('"').to_string())
        })
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| panic!("__version__ not found in {}", version_path.display()));
    println!("cargo:rustc-env=EDGESYNCDAQ_VERSION={version}");

    println!("cargo:rustc-check-cfg=cfg(have_pylon)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=csrc/pylon_shim.cpp");
    println!("cargo:rerun-if-changed=csrc/pylon_shim.hpp");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_PYLON");
    println!("cargo:rustc-link-lib=turbojpeg");
    println!("cargo:rustc-link-lib=png16");

    let pylon_requested = env::var_os("CARGO_FEATURE_PYLON").is_some();
    let pylon_root = Path::new("/opt/pylon");
    if pylon_requested && pylon_root.join("include").exists() {
        let out_dir = match env::var("OUT_DIR") {
            Ok(value) => value,
            Err(_) => return,
        };
        let object = format!("{out_dir}/pylon_shim.o");
        let archive = format!("{out_dir}/libedgesync_pylon_shim.a");
        run_tool(
            "g++",
            &[
                "-std=c++20",
                "-O2",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-I/opt/pylon/include",
                "-c",
                "csrc/pylon_shim.cpp",
                "-o",
                &object,
            ],
            &object,
        );
        run_tool("ar", &["crus", &archive, &object], &archive);
        println!("cargo:rustc-link-search=native={out_dir}");
        println!("cargo:rustc-link-lib=static=edgesync_pylon_shim");
        println!("cargo:rustc-link-search=native=/opt/pylon/lib");
        println!("cargo:rustc-link-lib=pylonc");
        println!("cargo:rustc-cfg=have_pylon");
    } else if pylon_requested {
        println!("cargo:warning=Basler Pylon SDK not found at /opt/pylon; compiling HIL fallback");
    }
}
