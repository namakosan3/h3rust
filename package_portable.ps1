param(
    [switch]$Build,
    [switch]$Hip,
    [string]$OutZip = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if ($Build) {
    $env:PATH = "$env:USERPROFILE\.cargo\bin;" + $env:PATH
    if ($Hip) {
        Write-Host "[1/3] Building AMD RDNA3/RDNA4 HIP Fat Binary (cargo build --release --no-default-features --features hip)..."
        cargo build --release --no-default-features --features hip
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release --no-default-features --features hip failed" }
    } else {
        Write-Host "[1/3] Building CUDA release binary (cargo build --release)..."
        cargo build --release
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }
    }
}

$Exe = Join-Path $Root "target\release\h3rust.exe"
$Bat = Join-Path $Root ($(if ($Hip) { "setup_h3rust_amd.bat" } else { "setup_h3rust.bat" }))
$Guide = Join-Path $Root "USAGE_GUIDE.md"
$Readme = Join-Path $Root "README.md"
$License = Join-Path $Root "LICENSE"
$Notice = Join-Path $Root "NOTICE"

foreach ($f in @($Exe, $Bat, $Guide, $Readme, $License, $Notice)) {
    if (-not (Test-Path -LiteralPath $f)) {
        throw "Required file missing: $f (run with -Build to compile h3rust.exe)"
    }
}

$GitRev = "local"
try {
    $rev = (git -C $Root rev-parse --short HEAD 2>$null).Trim()
    if ($rev) { $GitRev = $rev }
} catch {}

$DistDir = Join-Path $Root "dist"
$StageDir = Join-Path $DistDir ($(if ($Hip) { "h3rust-rocm10-amd" } else { "h3rust" }))
if (Test-Path -LiteralPath $StageDir) { Remove-Item -Recurse -Force -LiteralPath $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

Copy-Item -LiteralPath $Exe -Destination (Join-Path $StageDir "h3rust.exe")
$BatName = if ($Hip) { "setup_h3rust_amd.bat" } else { "setup_h3rust.bat" }
Copy-Item -LiteralPath $Bat -Destination (Join-Path $StageDir $BatName)
Copy-Item -LiteralPath $Guide -Destination (Join-Path $StageDir "USAGE_GUIDE.md")
Copy-Item -LiteralPath $Readme -Destination (Join-Path $StageDir "README.md")
Copy-Item -LiteralPath $License -Destination (Join-Path $StageDir "LICENSE")
Copy-Item -LiteralPath $Notice -Destination (Join-Path $StageDir "NOTICE")

if ($Hip) {
$Quickstart = @"
================================================================================
 h3rust Portable — AMD RDNA3 / RDNA4 Edition (Windows 10/11 x64)
 Supported GPUs:
   - RDNA4: RX 9070 XT (gfx1201) / RX 9070 (gfx1200)
   - RDNA3: RX 7900 XTX / XT / GRE (gfx1100), RX 7800 XT / 7700 XT (gfx1101),
            RX 7600 (gfx1102)
 Backend: ROCm 10.2.0 / HIP Fat Binary (AMD clang 24, Wave32 WMMA)
 Build commit: $GitRev
================================================================================

[Requirements]
- Windows 10 (1803+) or Windows 11 x64
- AMD Radeon RDNA3 (RX 7000 series) or RDNA4 (RX 9000 series) with recent Adrenalin driver
- System RAM: 32 GiB+ recommended (64 GiB ideal for long cuts / resident mode)
- Free disk space: ~45 GiB (standard INT8) / ~40 GiB (--w6a8) / ~1.5 GiB (--runtime-only)
- NO Python, PyTorch, ROCm SDK, or Visual Studio required!

[Setup Steps]
1. Extract this "h3rust-rocm10-amd" folder to any drive with >= 45 GiB free space
   (e.g. C:\work\h3rust_amd).
2. Double-click "setup_h3rust_amd.bat" (or run it in PowerShell / cmd):
     .\setup_h3rust_amd.bat                 (Standard: ROCm 10.2.0 DLLs + GPU-matched Tensile + FFmpeg + Tokenizer + Ref2VA INT8 + Turbo LoRA)
     .\setup_h3rust_amd.bat --w6a8          (Official ComfyUI W6A8 DiT 14.9 GiB)
     .\setup_h3rust_amd.bat --with-fl2va    (Also downloads FL2VA DiT model)
     .\setup_h3rust_amd.bat --runtime-only  (ROCm 10.2.0 DLLs + Tensile + FFmpeg + Tokenizer only; reuse existing ComfyUI models via H3_MODELS_DIR)
     .\setup_h3rust_amd.bat --arch gfx1100  (Optional: force specific device arch, or --all-arches for all 5)
   * Interrupted downloads automatically resume on re-run.
   * h3rust.exe automatically detects .\rocblas\library and .\hipblaslt\library\<arch> (no env vars needed).
3. Optional Web Studio UI:
   Extract h3rust-web-portable-win64.zip into this same folder and run start_h3rust_web.bat.
4. Run a test generation:
     [Speed Priority: Express3 / dense-fp8 / INT8-VAE]
     .\h3rust.exe generate --lora turbo:1.0 --express3 --dense-fp8 --video-vae-int8 --prompt "your prompt" --out output\test

     [RDNA3 Fast Sparse Mode (~25-30% faster on long cuts, Step 1 Dense + Step 2+ Sparse)]
     .\h3rust.exe generate --lora turbo:1.0 --express3 --dense-fp8 --sparse-tau 0.75 --dense-first-step --previz-band-sec 1.5 --pv-skip -12.0 --video-vae-int8 --prompt "your prompt" --out output\test

     [Balanced: Turbo4 / dense-fp8-hq / INT8-VAE]
     .\h3rust.exe generate --lora turbo:1.0 --preset turbo4 --dense-fp8-hq --video-vae-int8 --prompt "your prompt" --out output\test

     [Quality Priority: Turbo4 / dense-fp8-hq / FP16-VAE]
     .\h3rust.exe generate --lora turbo:1.0 --preset turbo4 --dense-fp8-hq --no-video-vae-int8 --prompt "your prompt" --out output\test

See USAGE_GUIDE.md for full CLI options and manifest batch mode.
"@
} else {
$Quickstart = @"
================================================================================
 h3rust Portable (Windows 10/11 x64 | RTX 5090 / 5070 Ti / 5060 Ti / 4090)
 Build commit: $GitRev
================================================================================

[Requirements]
- Windows 10 (1803+) or Windows 11 x64
- NVIDIA RTX 50/40 series (16 GiB+ VRAM: RTX 5060 Ti / 5070 Ti / 4090 / 5090) with CUDA 13-capable Driver
- Free disk space: ~45 GiB (standard INT8) / ~40 GiB (--w6a8, recommended for 16-24 GiB GPUs)
- NO Python, PyTorch, CUDA Toolkit, or Visual Studio required!

[Setup Steps]
1. Extract this "h3rust" folder to any drive with >= 45 GiB free space
   (e.g. D:\h3rust).
2. Double-click "setup_h3rust.bat" (or run it in PowerShell / cmd):
     .\setup_h3rust.bat                 (Standard: DLLs + FFmpeg + Tokenizer + Ref2VA INT8 + Turbo LoRA)
     .\setup_h3rust.bat --w6a8          (Official ComfyUI W6A8 DiT 14.9 GiB — lighter & ideal for 16-24 GiB GPUs)
     .\setup_h3rust.bat --with-fl2va    (Also downloads FL2VA DiT model; combine with --w6a8 for W6A8)
     .\setup_h3rust.bat --runtime-only  (DLLs + FFmpeg + Tokenizer only; reuse existing models via H3_MODELS_DIR)
   * Interrupted downloads automatically resume on re-run.
3. Run a test generation:
     [Default - Preset B: Quality Priority (~168s cached for 294f 1280x704 on RTX 5090)]
     .\h3rust.exe generate --lora turbo:1.0 --prompt "your prompt" --out output\test

     [Speed Priority - Preset A (~142s cached for 294f 1280x704 on RTX 5090)]
     .\h3rust.exe generate --lora turbo:1.0 --dense-fp8 --prompt "your prompt" --out output\test

     [Best Previz Fidelity - Preset F (~195s cached for 294f 1280x704 on RTX 5090)]
     .\h3rust.exe generate --lora turbo:1.0 --dense-fp8 --previz-scale 0.75 --prompt "your prompt" --out output\test

See USAGE_GUIDE.md for full CLI options, manifest batch mode, and 16 GiB / 24 GiB GPU notes.
"@
}
[System.IO.File]::WriteAllText(
    (Join-Path $StageDir "QUICKSTART.txt"),
    $Quickstart,
    (New-Object System.Text.UTF8Encoding($false))
)

if (-not $OutZip) {
    $ZipName = if ($Hip) { "h3rust-portable-win64-rocm10-amd.zip" } else { "h3rust-portable-win64.zip" }
    $OutZip = Join-Path $DistDir $ZipName
}
if (Test-Path -LiteralPath $OutZip) { Remove-Item -Force -LiteralPath $OutZip }

Write-Host "[2/3] Creating portable ZIP: $OutZip"
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $StageDir,
    $OutZip,
    [System.IO.Compression.CompressionLevel]::Optimal,
    $true
)

Write-Host "[3/3] Verifying archive..."
$ZipItem = Get-Item -LiteralPath $OutZip
$Hash = (Get-FileHash -LiteralPath $OutZip -Algorithm SHA256).Hash
Write-Host ("  ZIP   : " + $ZipItem.FullName)
Write-Host ("  Size  : " + [Math]::Round($ZipItem.Length / 1MB, 2) + " MiB (" + $ZipItem.Length + " bytes)")
Write-Host ("  SHA256: " + $Hash)
Write-Host "  Files inside ZIP:"
$arc = [System.IO.Compression.ZipFile]::OpenRead($OutZip)
try {
    foreach ($e in $arc.Entries) {
        if ($e.Length -gt 0) {
            Write-Host ("    {0,-32} {1,10} bytes" -f $e.FullName, $e.Length)
        }
    }
} finally {
    $arc.Dispose()
}
