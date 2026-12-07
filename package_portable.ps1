param(
    [switch]$Build,
    [string]$OutZip = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if ($Build) {
    $env:PATH = "$env:USERPROFILE\.cargo\bin;" + $env:PATH
    Write-Host "[1/3] Building release binary (cargo build --release)..."
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }
}

$Exe = Join-Path $Root "target\release\h3rust.exe"
$Bat = Join-Path $Root "setup_h3rust.bat"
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
$StageDir = Join-Path $DistDir "h3rust"
if (Test-Path -LiteralPath $StageDir) { Remove-Item -Recurse -Force -LiteralPath $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

Copy-Item -LiteralPath $Exe -Destination (Join-Path $StageDir "h3rust.exe")
Copy-Item -LiteralPath $Bat -Destination (Join-Path $StageDir "setup_h3rust.bat")
Copy-Item -LiteralPath $Guide -Destination (Join-Path $StageDir "USAGE_GUIDE.md")
Copy-Item -LiteralPath $Readme -Destination (Join-Path $StageDir "README.md")
Copy-Item -LiteralPath $License -Destination (Join-Path $StageDir "LICENSE")
Copy-Item -LiteralPath $Notice -Destination (Join-Path $StageDir "NOTICE")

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
[System.IO.File]::WriteAllText(
    (Join-Path $StageDir "QUICKSTART.txt"),
    $Quickstart,
    (New-Object System.Text.UTF8Encoding($false))
)

if (-not $OutZip) {
    $OutZip = Join-Path $DistDir "h3rust-portable-win64.zip"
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
