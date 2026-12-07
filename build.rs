use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn find_cuda_path() -> PathBuf {
    if let Ok(p) = env::var("CUDA_PATH") {
        let pb = PathBuf::from(p);
        if pb.join("bin").join("nvcc.exe").exists() {
            return pb;
        }
    }
    let default = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2");
    if default.join("bin").join("nvcc.exe").exists() {
        return default;
    }
    panic!("CUDA_PATH not found. Please set CUDA_PATH to CUDA 13.x installation.");
}

fn find_vs_vc_bin() -> (PathBuf, PathBuf) {
    let vswhere = Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    let vs_root = if vswhere.exists() {
        let out = Command::new(vswhere)
            .args([
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ])
            .output()
            .expect("failed to run vswhere");
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            PathBuf::from(s)
        } else {
            PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools")
        }
    } else {
        PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools")
    };

    let msvc_dir = vs_root.join("VC").join("Tools").join("MSVC");
    let mut versions: Vec<PathBuf> = fs::read_dir(&msvc_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", msvc_dir.display(), e))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    versions.sort();
    let latest_msvc = versions.pop().expect("no MSVC toolchain version found");
    let host_bin = latest_msvc.join("bin").join("Hostx64").join("x64");
    (host_bin, vs_root)
}

fn mtime(p: &Path) -> SystemTime {
    fs::metadata(p)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda_dir = manifest_dir.join("cuda");
    let cutlass_inc = manifest_dir.join("third_party").join("cutlass").join("include");
    let cutlass_util_inc = manifest_dir
        .join("third_party")
        .join("cutlass")
        .join("tools")
        .join("util")
        .join("include");

    let cuda_path = find_cuda_path();
    let nvcc = cuda_path.join("bin").join("nvcc.exe");
    let (msvc_bin, _vs_root) = find_vs_vc_bin();
    let lib_exe = msvc_bin.join("lib.exe");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cuda");

    // Collect headers to determine latest header mtime for incremental rebuilds
    let mut cu_files: Vec<PathBuf> = Vec::new();
    let mut newest_header = SystemTime::UNIX_EPOCH;
    if let Ok(entries) = fs::read_dir(&cuda_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                match ext {
                    "cu" => {
                        println!("cargo:rerun-if-changed={}", p.display());
                        cu_files.push(p);
                    }
                    "cuh" | "h" | "hpp" => {
                        println!("cargo:rerun-if-changed={}", p.display());
                        let t = mtime(&p);
                        if t > newest_header {
                            newest_header = t;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    cu_files.sort();

    // Persistent object cache inside target/cuda_obj so cargo rebuilds skip unchanged .cu files
    let obj_dir = out_dir.join("cuda_obj");
    fs::create_dir_all(&obj_dir).expect("create cuda_obj dir");

    let build_rs_mtime = mtime(&manifest_dir.join("build.rs"));
    let mut objs: Vec<PathBuf> = Vec::new();
    let mut any_recompiled = false;

    for cu in &cu_files {
        let stem = cu.file_stem().unwrap().to_str().unwrap();
        let obj = obj_dir.join(format!("{}.obj", stem));

        let cu_mtime = mtime(cu);
        let needs_build = if obj.exists() {
            let obj_mtime = mtime(&obj);
            cu_mtime > obj_mtime || newest_header > obj_mtime || build_rs_mtime > obj_mtime
        } else {
            true
        };

        if needs_build {
            let mut cmd = Command::new(&nvcc);
            cmd.arg("-c")
                .arg(cu)
                .arg("-o")
                .arg(&obj)
                .arg("-ccbin")
                .arg(&msvc_bin)
                .arg("-gencode")
                .arg("arch=compute_89,code=sm_89")
                .arg("-gencode")
                .arg("arch=compute_120a,code=sm_120a")
                .arg("-O3")
                .arg("--use_fast_math")
                .arg("-std=c++20")
                .arg("--expt-relaxed-constexpr")
                .arg("-diag-suppress=20012")
                .arg("-Xcompiler")
                .arg("/O2 /EHsc /MD /Zc:preprocessor /utf-8 /wd4819")
                .arg(format!("-I{}", cuda_dir.display()))
                .arg(format!("-I{}", cutlass_inc.display()))
                .arg(format!("-I{}", cutlass_util_inc.display()));

            let status = cmd.status().unwrap_or_else(|e| {
                panic!("failed to invoke nvcc for {}: {}", cu.display(), e)
            });
            if !status.success() {
                panic!("nvcc failed compiling {}", cu.display());
            }
            any_recompiled = true;
        }
        objs.push(obj);
    }

    let static_lib = out_dir.join("h3cuda.lib");
    if any_recompiled || !static_lib.exists() {
        let mut cmd = Command::new(&lib_exe);
        cmd.arg("/NOLOGO")
            .arg(format!("/OUT:{}", static_lib.display()));
        for obj in &objs {
            cmd.arg(obj);
        }
        let status = cmd.status().expect("failed to invoke MSVC lib.exe");
        if !status.success() {
            panic!("lib.exe failed creating {}", static_lib.display());
        }
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=h3cuda");

    let cuda_lib = cuda_path.join("lib").join("x64");
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=cublasLt");
}
