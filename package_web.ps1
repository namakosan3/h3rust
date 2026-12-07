param(
    [switch]$Build,
    [string]$OutZip = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$WebRoot = Join-Path $Root "web_studio"
Set-Location $Root

if ($Build) {
    $env:PATH = "$env:USERPROFILE\.cargo\bin;" + $env:PATH
    Write-Host "[1/3] Building h3rust-web.exe (cargo build --release)..."
    cargo build --manifest-path (Join-Path $WebRoot "Cargo.toml") --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed for web_studio" }
}

$Exe = Join-Path $WebRoot "target\release\h3rust-web.exe"
$StartBat = Join-Path $WebRoot "start_h3rust_web.bat"
$EnvEx = Join-Path $WebRoot ".env.example"
$Readme = Join-Path $WebRoot "README_WEB.md"
$McpGuide = Join-Path $WebRoot "MCP_GUIDE.md"
$Installer = Join-Path $Root "install_h3rust_web.bat"

foreach ($f in @($Exe, $StartBat, $EnvEx, $Readme, $McpGuide, $Installer)) {
    if (-not (Test-Path -LiteralPath $f)) {
        throw "Required file missing: $f (run with -Build to compile h3rust-web.exe)"
    }
}

$DistDir = Join-Path $Root "dist"
$StageDir = Join-Path $DistDir "h3rust-web"
if (Test-Path -LiteralPath $StageDir) { Remove-Item -Recurse -Force -LiteralPath $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

# Portable ZIP contains the self-contained web frontend files (drop directly into the h3rust folder!)
Copy-Item -LiteralPath $Exe -Destination (Join-Path $StageDir "h3rust-web.exe")
Copy-Item -LiteralPath $StartBat -Destination (Join-Path $StageDir "start_h3rust_web.bat")
Copy-Item -LiteralPath $EnvEx -Destination (Join-Path $StageDir ".env.example")
Copy-Item -LiteralPath $Readme -Destination (Join-Path $StageDir "README_WEB.md")
Copy-Item -LiteralPath $McpGuide -Destination (Join-Path $StageDir "MCP_GUIDE.md")

# Copy separate standalone installer to dist\ alongside the ZIP
Copy-Item -LiteralPath $Installer -Destination (Join-Path $DistDir "install_h3rust_web.bat")

if (-not $OutZip) {
    $OutZip = Join-Path $DistDir "h3rust-web-portable-win64.zip"
}
if (Test-Path -LiteralPath $OutZip) { Remove-Item -Force -LiteralPath $OutZip }

Write-Host "[2/3] Creating separate portable ZIP: $OutZip"
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $StageDir,
    $OutZip,
    [System.IO.Compression.CompressionLevel]::Optimal,
    $false
)

Write-Host "[3/3] Verifying archive & separate installer..."
$ZipItem = Get-Item -LiteralPath $OutZip
$Hash = (Get-FileHash -LiteralPath $OutZip -Algorithm SHA256).Hash
Write-Host ("  ZIP       : " + $ZipItem.FullName)
Write-Host ("  Size      : " + [Math]::Round($ZipItem.Length / 1KB, 1) + " KiB (" + $ZipItem.Length + " bytes)")
Write-Host ("  SHA256    : " + $Hash)
Write-Host ("  Installer : " + (Join-Path $DistDir "install_h3rust_web.bat") + " (separate from ZIP)")
Write-Host "  Files inside ZIP (extract directly into h3rust folder):"
$arc = [System.IO.Compression.ZipFile]::OpenRead($OutZip)
try {
    foreach ($e in $arc.Entries) {
        if ($e.Length -gt 0) {
            Write-Host ("    {0,-28} {1,10} bytes" -f $e.FullName, $e.Length)
        }
    }
} finally {
    $arc.Dispose()
}
