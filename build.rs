use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn mtime(p: &Path) -> SystemTime {
    fs::metadata(p)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

// ============================================================================
// CUDA Backend Build (default)
// ============================================================================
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

fn build_cuda(manifest_dir: &Path, out_dir: &Path) {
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

// ============================================================================
// AMD ROCm / HIP Backend Build (RDNA3: gfx1100/1101/1102 + RDNA4: gfx1200/1201)
// ============================================================================
fn has_hipcc(root: &Path) -> bool {
    if cfg!(windows) {
        root.join("bin").join("hipcc.exe").exists()
    } else {
        root.join("bin").join("hipcc").exists()
    }
}

fn find_rocm_path() -> PathBuf {
    for var in ["ROCM_PATH", "HIP_PATH"] {
        if let Ok(p) = env::var(var) {
            let pb = PathBuf::from(p.trim());
            if has_hipcc(&pb) {
                return pb;
            }
        }
    }

    if cfg!(windows) {
        // Check standard AMD ROCm Windows installation paths (latest version first)
        let rocm_base = Path::new(r"C:\Program Files\AMD\ROCm");
        if let Ok(entries) = fs::read_dir(rocm_base) {
            let mut versions: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && has_hipcc(p))
                .collect();
            versions.sort();
            if let Some(latest) = versions.pop() {
                return latest;
            }
        }

        // Check C:\ROCm or local Python rocm-sdk-devel installation
        let fallbacks = [
            PathBuf::from(r"C:\ROCm"),
            PathBuf::from(r"C:\work\rocm721_env\.venv\Lib\site-packages\_rocm_sdk_devel"),
            PathBuf::from(r"C:\work\openai-compatible-chat-qwen3-tts-windows\.venv-tts\Lib\site-packages\_rocm_sdk_devel"),
        ];
        for fb in fallbacks {
            if has_hipcc(&fb) {
                return fb;
            }
        }
    } else {
        let opt_rocm = PathBuf::from("/opt/rocm");
        if has_hipcc(&opt_rocm) {
            return opt_rocm;
        }
    }

    panic!(
        "ROCm / HIP SDK not found! Set ROCM_PATH (or HIP_PATH) to a directory containing bin/hipcc (e.g. ...\\_rocm_sdk_devel). Optional: set H3_HIP_ARCH=gfx1100 or gfx1100,gfx1101,gfx1102,gfx1200,gfx1201."
    );
}

fn build_hip(manifest_dir: &Path, out_dir: &Path) {
    let hip_dir = manifest_dir.join("hip");
    let rocm_path = find_rocm_path();
    let hipcc = if cfg!(windows) {
        rocm_path.join("bin").join("hipcc.exe")
    } else {
        rocm_path.join("bin").join("hipcc")
    };

    let arch_env = env::var("H3_HIP_ARCH")
        .unwrap_or_else(|_| "gfx1100,gfx1101,gfx1102,gfx1200,gfx1201".to_string());
    let arches: Vec<&str> = arch_env
        .split([',', ';', ' '])
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=hip");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=H3_HIP_ARCH");

    let mut hip_files: Vec<PathBuf> = Vec::new();
    let mut newest_header = SystemTime::UNIX_EPOCH;
    if let Ok(entries) = fs::read_dir(&hip_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                match ext {
                    "hip" | "cpp" => {
                        println!("cargo:rerun-if-changed={}", p.display());
                        hip_files.push(p);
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
    hip_files.sort();
    assert!(!hip_files.is_empty(), "no .hip source files found in {}", hip_dir.display());

    let obj_dir = out_dir.join("hip_obj");
    fs::create_dir_all(&obj_dir).expect("create hip_obj dir");

    let arch_stamp_path = obj_dir.join(".arch_stamp");
    let stamp_val = format!("{}|{}", arch_env.trim(), rocm_path.display());
    let prev_arch = fs::read_to_string(&arch_stamp_path).unwrap_or_default();
    let arch_changed = prev_arch.trim() != stamp_val.trim();

    // ROCm 10.x Windows split-wheel layout: hipcc/amdhip64 live in _rocm_sdk_core,
    // while rocblas headers & import libs live in sibling _rocm_sdk_devel / _rocm_sdk_libraries.
    let mut extra_rocm_roots: Vec<PathBuf> = Vec::new();
    if let Ok(dp) = env::var("ROCM_DEVEL_PATH") {
        let pb = PathBuf::from(dp.trim());
        if pb.is_dir() && pb != rocm_path {
            extra_rocm_roots.push(pb);
        }
    }
    if let Some(parent) = rocm_path.parent() {
        for sib in ["_rocm_sdk_devel", "_rocm_sdk_libraries", "_rocm_sdk_core"] {
            let pb = parent.join(sib);
            if pb.is_dir() && pb != rocm_path && !extra_rocm_roots.contains(&pb) {
                extra_rocm_roots.push(pb);
            }
        }
    }

    let build_rs_mtime = mtime(&manifest_dir.join("build.rs"));
    let obj_ext = if cfg!(windows) { "obj" } else { "o" };
    let mut objs: Vec<PathBuf> = Vec::new();
    let mut any_recompiled = false;

    let bitcode_candidates = [
        rocm_path.join("lib").join("llvm").join("amdgcn").join("bitcode"),
        rocm_path.join("amdgcn").join("bitcode"),
        rocm_path.join("lib").join("amdgcn").join("bitcode"),
    ];
    let bitcode_dir = bitcode_candidates
        .into_iter()
        .find(|p| p.join("ocml.bc").exists());

    for src in &hip_files {
        let stem = src.file_stem().unwrap().to_str().unwrap();
        let obj = obj_dir.join(format!("{}.{}", stem, obj_ext));

        let src_mtime = mtime(src);
        let needs_build = if !arch_changed && obj.exists() {
            let obj_mtime = mtime(&obj);
            src_mtime > obj_mtime || newest_header > obj_mtime || build_rs_mtime > obj_mtime
        } else {
            true
        };

        if needs_build {
            let mut cmd = Command::new(&hipcc);
            cmd.env("ROCM_PATH", &rocm_path)
                .env("HIP_PATH", &rocm_path)
                .arg("-c")
                .arg("-x")
                .arg("hip")
                .arg(src)
                .arg("-o")
                .arg(&obj)
                .arg(format!("--rocm-path={}", rocm_path.display()))
                .arg("-O3")
                .arg("-ffast-math")
                .arg("-fgpu-flush-denormals-to-zero")
                .arg("-std=c++20")
                .arg("-mno-wavefrontsize64")
                .arg("-D__HIP_PLATFORM_AMD__")
                .arg(format!("-I{}", hip_dir.display()))
                .arg(format!("-I{}", rocm_path.join("include").display()));

            for extra in &extra_rocm_roots {
                let inc = extra.join("include");
                if inc.is_dir() {
                    cmd.arg(format!("-I{}", inc.display()));
                }
            }

            if let Some(ref bc) = bitcode_dir {
                cmd.arg(format!("--rocm-device-lib-path={}", bc.display()));
            }

            for arch in &arches {
                cmd.arg(format!("--offload-arch={}", arch));
            }

            if cfg!(windows) {
                cmd.arg("-fms-extensions")
                    .arg("-fms-compatibility")
                    .arg("-D_CRT_SECURE_NO_WARNINGS")
                    .arg("-D_USE_MATH_DEFINES");
            } else {
                cmd.arg("-fPIC");
            }

            let status = cmd.status().unwrap_or_else(|e| {
                panic!("failed to invoke hipcc for {}: {}", src.display(), e)
            });
            if !status.success() {
                panic!("hipcc failed compiling {}", src.display());
            }
            any_recompiled = true;
        }
        objs.push(obj);
    }

    if arch_changed {
        let _ = fs::write(&arch_stamp_path, &stamp_val);
    }

    if cfg!(windows) {
        let static_lib = out_dir.join("h3hip.lib");
        if any_recompiled || !static_lib.exists() {
            let llvm_lib = rocm_path.join("lib").join("llvm").join("bin").join("llvm-lib.exe");
            let archiver = if llvm_lib.exists() {
                llvm_lib
            } else {
                let (msvc_bin, _) = find_vs_vc_bin();
                msvc_bin.join("lib.exe")
            };

            let mut cmd = Command::new(&archiver);
            cmd.arg("/NOLOGO")
                .arg(format!("/OUT:{}", static_lib.display()));
            for obj in &objs {
                cmd.arg(obj);
            }
            let status = cmd.status().unwrap_or_else(|e| {
                panic!("failed to invoke archiver {}: {}", archiver.display(), e)
            });
            if !status.success() {
                panic!("archiver failed creating {}", static_lib.display());
            }
        }
    } else {
        let static_lib = out_dir.join("libh3hip.a");
        if any_recompiled || !static_lib.exists() {
            let mut cmd = Command::new("ar");
            cmd.arg("rcs").arg(&static_lib);
            for obj in &objs {
                cmd.arg(obj);
            }
            let status = cmd.status().expect("failed to invoke ar");
            if !status.success() {
                panic!("ar failed creating {}", static_lib.display());
            }
        }
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=h3hip");

    let rocm_lib = rocm_path.join("lib");
    println!("cargo:rustc-link-search=native={}", rocm_lib.display());
    for extra in &extra_rocm_roots {
        let lib = extra.join("lib");
        if lib.is_dir() {
            println!("cargo:rustc-link-search=native={}", lib.display());
        }
    }
    println!("cargo:rustc-link-lib=amdhip64");
    println!("cargo:rustc-link-lib=rocblas");
    if !cfg!(windows) {
        println!("cargo:rustc-link-lib=stdc++");
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let use_hip = env::var_os("CARGO_FEATURE_HIP").is_some();
    let use_cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();

    if use_hip && use_cuda {
        panic!(
            "Features `cuda` and `hip` are mutually exclusive! Build HIP with: cargo build --release --no-default-features --features hip"
        );
    }

    if use_hip {
        build_hip(&manifest_dir, &out_dir);
    } else {
        build_cuda(&manifest_dir, &out_dir);
    }
}
