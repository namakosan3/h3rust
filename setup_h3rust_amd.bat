@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ============================================================================
REM h3rust Portable One-Click Environment Setup - AMD RDNA3 / RDNA4 (ROCm 10.2.0 / HIP)
REM Place h3rust.exe (HIP build) and setup_h3rust_amd.bat in the same folder
REM and run this file on Windows 10/11 x64 with an AMD RX 7900/7800/7700/7600 or RX 9070/9060.
REM No Python, PyTorch, ROCm SDK, or Visual Studio installation required!
REM
REM Options:
REM   setup_h3rust_amd.bat                Standard setup (ROCm 10.2.0 DLLs + GPU-matched Tensile + FFmpeg + Tokenizer + Ref2VA INT8 + Turbo LoRA, ~44 GiB)
REM   setup_h3rust_amd.bat --w6a8         Use official ComfyUI W6A8 DiT (~14.9 GiB, ~40 GiB total)
REM   setup_h3rust_amd.bat --with-fl2va   Also download FL2VA DiT model (+19.5 GiB INT8 / +14.9 GiB with --w6a8)
REM   setup_h3rust_amd.bat --runtime-only Only install ROCm 10.2.0 DLLs + Tensile + FFmpeg + Tokenizer (~1.5 GiB)
REM   setup_h3rust_amd.bat --arch gfx1201 Force specific device arch (gfx1100/gfx1101/gfx1102/gfx1200/gfx1201)
REM   setup_h3rust_amd.bat --all-arches   Install Tensile libs for all 5 RDNA3/RDNA4 architectures
REM ============================================================================

set "ROOT=%~dp0"
set "TMPDIR=%ROOT%_setup_tmp"
set "MODELS=%ROOT%models"
set "WITH_FL2VA=0"
set "USE_W6A8=0"
set "RUNTIME_ONLY=0"
set "NO_PAUSE=0"
set "SKIP_SPACE_CHECK=0"
set "TARGET_ARCH="
set "ALL_ARCHES=0"

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--with-fl2va" set "WITH_FL2VA=1"
if /I "%~1"=="--w6a8" set "USE_W6A8=1"
if /I "%~1"=="--runtime-only" set "RUNTIME_ONLY=1"
if /I "%~1"=="--no-pause" set "NO_PAUSE=1"
if /I "%~1"=="--skip-space-check" set "SKIP_SPACE_CHECK=1"
if /I "%~1"=="--all-arches" set "ALL_ARCHES=1"
if /I "%~1"=="--arch" (
    set "TARGET_ARCH=%~2"
    shift
)
if /I "%~1"=="-h" goto show_help
if /I "%~1"=="--help" goto show_help
shift
goto parse_args

:show_help
echo Usage: setup_h3rust_amd.bat [--w6a8] [--with-fl2va] [--runtime-only] [--arch gfxXXXX] [--all-arches] [--no-pause] [--skip-space-check]
echo   --w6a8             Download official ComfyUI W6A8 DiT (14.89 GiB) instead of INT8 (19.53 GiB)
echo   --with-fl2va       Also download FL2VA DiT model (+19.5 GiB INT8, or +14.9 GiB with --w6a8)
echo   --runtime-only     Only install ROCm 10.2.0 DLLs/Tensile, FFmpeg, and Qwen tokenizer (skip .safetensors)
echo   --arch gfxXXXX     Install device library for a specific arch (gfx1100/gfx1101/gfx1102/gfx1200/gfx1201)
echo   --all-arches       Install device libraries for all 5 RDNA3/RDNA4 architectures
echo   --no-pause         Do not pause at exit
echo   --skip-space-check Skip free disk space pre-check
exit /b 0

:args_done
echo ============================================================================
echo  h3rust Portable Environment Setup - AMD RDNA3 / RDNA4 (ROCm 10.2.0 / HIP)
echo  Target folder: %ROOT%
echo ============================================================================
echo.

where curl.exe >nul 2>&1
if errorlevel 1 (
    echo [ERROR] curl.exe not found. Windows 10 1803+ or Windows 11 is required.
    goto fail
)
where tar.exe >nul 2>&1
if errorlevel 1 (
    echo [ERROR] tar.exe not found. Windows 10 1803+ or Windows 11 is required.
    goto fail
)

if "%SKIP_SPACE_CHECK%"=="1" goto step_dirs
echo [0/5] Checking available disk space...
powershell -NoProfile -Command "$root = [System.IO.Path]::GetPathRoot($env:ROOT); $drv = New-Object System.IO.DriveInfo($root); $free = [int64]$drv.AvailableFreeSpace; $need = [int64](2500MB); if ($env:RUNTIME_ONLY -ne '1') { $ditRef = if ($env:USE_W6A8 -eq '1') { @('diffusion_models\minimax_h3_ref2va_pruned_w6a8.safetensors', [int64]15983746636) } else { @('diffusion_models\minimax_h3_ref2va_pruned_int8_convrot.safetensors', [int64]20970379616) }; $ditFl = if ($env:USE_W6A8 -eq '1') { @('diffusion_models\minimax_h3_fl2va_pruned_w6a8.safetensors', [int64]15983746636) } else { @('diffusion_models\minimax_h3_fl2va_pruned_int8_convrot.safetensors', [int64]20970379616) }; $files = @( @('vae\minimax_h3_audio_vae_fp32.safetensors', [int64]605254808), @('loras\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors', [int64]1956193000), @('vae\minimax_h3_video_vae_fp16.safetensors', [int64]5207808496), @('text_encoders\qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', [int64]15687142551), $ditRef ); if ($env:WITH_FL2VA -eq '1') { $files += ,$ditFl }; foreach ($f in $files) { $p = Join-Path $env:MODELS $f[0]; $have = if (Test-Path -LiteralPath $p) { [int64](Get-Item -LiteralPath $p).Length } else { [int64]0 }; $rem = $f[1] - $have; if ($rem -gt 0) { $need += $rem } } }; $freeGb = [Math]::Round($free / 1GB, 2); $needGb = [Math]::Round($need / 1GB, 2); if ($free -lt $need) { Write-Host ('      [ERROR] Not enough free space on ' + $root + ' (free: ' + $freeGb + ' GiB, needed: ~' + $needGb + ' GiB).'); exit 1 } else { Write-Host ('      [OK] Free space on ' + $root + ': ' + $freeGb + ' GiB (remaining needed: ~' + $needGb + ' GiB).') }"
if errorlevel 1 goto fail
echo.

:step_dirs
if not exist "%TMPDIR%" mkdir "%TMPDIR%"
if not exist "%MODELS%\diffusion_models" mkdir "%MODELS%\diffusion_models"
if not exist "%MODELS%\text_encoders" mkdir "%MODELS%\text_encoders"
if not exist "%MODELS%\vae" mkdir "%MODELS%\vae"
if not exist "%MODELS%\loras" mkdir "%MODELS%\loras"
if not exist "%MODELS%\tokenizer" mkdir "%MODELS%\tokenizer"

REM ----------------------------------------------------------------------------
REM [1/5] Check Visual C++ 2015-2022 Redistributable (VCRUNTIME140.dll + _1.dll)
REM ----------------------------------------------------------------------------
echo [1/5] Checking Visual C++ Runtime (VCRUNTIME140.dll / VCRUNTIME140_1.dll)...
set "VCRT_OK=0"
if exist "%SystemRoot%\System32\vcruntime140.dll" if exist "%SystemRoot%\System32\vcruntime140_1.dll" set "VCRT_OK=1"
if "%VCRT_OK%"=="1" (
    echo       [OK] Visual C++ 2015-2022 Runtime already present.
) else (
    echo       Downloading Microsoft Visual C++ Redistributable x64...
    curl.exe -fL --retry 5 --retry-delay 3 --progress-bar -o "%TMPDIR%\vc_redist.x64.exe" "https://aka.ms/vs/17/release/vc_redist.x64.exe"
    if errorlevel 1 goto fail
    echo       Installing VC++ Redistributable silently...
    "%TMPDIR%\vc_redist.x64.exe" /install /quiet /norestart
    del /q "%TMPDIR%\vc_redist.x64.exe" 2>nul
)

REM ----------------------------------------------------------------------------
REM [2/5] AMD ROCm 10.2.0 Windows Runtime DLLs + Per-Arch Device Libraries
REM ----------------------------------------------------------------------------
echo.
echo [2/5] Checking AMD ROCm 10.2.0 Runtime DLLs and Tensile/kpack libraries...
set "ROCM_BASE=https://stable.repo.amd.com/rocm/core/whl-next"
set "ROCM_CORE_URL=%ROCM_BASE%/rocm-sdk-core/rocm_sdk_core-10.2.0-py3-none-win_amd64.whl"
set "ROCM_LIBS_URL=%ROCM_BASE%/rocm-sdk-libraries/rocm_sdk_libraries-10.2.0-py3-none-win_amd64.whl"

if exist "%ROOT%amdhip64_7.dll" if exist "%ROOT%rocm_kpack.dll" if exist "%ROOT%amd_comgr.dll" if exist "%ROOT%hiprtc0717.dll" goto step_rocm_libs
echo       Downloading AMD ROCm 10.2.0 Core runtime wheel (~830 MiB)...
curl.exe -fL -C - --retry 8 --retry-delay 5 --progress-bar -o "%TMPDIR%\rocm_sdk_core_10.whl" "%ROCM_CORE_URL%"
if errorlevel 1 goto fail
echo       Extracting amdhip64_7.dll / rocm_kpack.dll / amd_comgr.dll / hiprtc0717.dll...
powershell -NoProfile -Command "Add-Type -AssemblyName System.IO.Compression.FileSystem; $zip = [System.IO.Compression.ZipFile]::OpenRead($env:TMPDIR + '\rocm_sdk_core_10.whl'); $want = @('amdhip64_7.dll','rocm_kpack.dll','amd_comgr.dll','hiprtc0717.dll','hiprtc-builtins0717.dll'); try { foreach ($e in $zip.Entries) { $name = [System.IO.Path]::GetFileName($e.FullName); if ($e.FullName -like '_rocm_sdk_core/bin/*' -and $want -contains $name) { $dst = Join-Path $env:ROOT $name; [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dst, $true) } } } finally { $zip.Dispose() }"
if errorlevel 1 goto fail
del /q "%TMPDIR%\rocm_sdk_core_10.whl" 2>nul

:step_rocm_libs
if exist "%ROOT%rocblas.dll" if exist "%ROOT%libhipblaslt.dll" if exist "%ROOT%libtensilelite-host.dll" if exist "%ROOT%origami.dll" goto step_rocm_devices
echo       Downloading AMD ROCm 10.2.0 BLAS host libraries wheel (~125 MiB)...
curl.exe -fL -C - --retry 8 --retry-delay 5 --progress-bar -o "%TMPDIR%\rocm_sdk_libs_10.whl" "%ROCM_LIBS_URL%"
if errorlevel 1 goto fail
echo       Extracting rocblas.dll / libhipblaslt.dll / libtensilelite-host.dll / origami.dll...
powershell -NoProfile -Command "Add-Type -AssemblyName System.IO.Compression.FileSystem; $zip = [System.IO.Compression.ZipFile]::OpenRead($env:TMPDIR + '\rocm_sdk_libs_10.whl'); $want = @('rocblas.dll','libhipblaslt.dll','libtensilelite-host.dll','origami.dll'); try { foreach ($e in $zip.Entries) { if (-not $e.Name) { continue }; $fn = $e.FullName; if ($fn -like '_rocm_sdk_libraries/bin/*' -and $want -contains $e.Name -and $fn.Split('/').Count -eq 3) { [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $env:ROOT $e.Name), $true) } } } finally { $zip.Dispose() }"
if errorlevel 1 goto fail
del /q "%TMPDIR%\rocm_sdk_libs_10.whl" 2>nul

:step_rocm_devices
set "ARCH_LIST="
if "%ALL_ARCHES%"=="1" (
    set "ARCH_LIST=gfx1100 gfx1101 gfx1102 gfx1200 gfx1201"
) else if not "%TARGET_ARCH%"=="" (
    set "ARCH_LIST=%TARGET_ARCH%"
) else (
    for /f "usebackq delims=" %%A in (`powershell -NoProfile -Command "$out = (& (Join-Path $env:ROOT 'h3rust.exe') info 2>$null | Out-String); $found = @(); foreach ($a in @('gfx1201','gfx1200','gfx1100','gfx1101','gfx1102')) { if ($out -match $a) { $found += $a } }; if ($found.Count -eq 0) { 'gfx1201 gfx1100' } else { ($found -join ' ') }"`) do set "ARCH_LIST=%%A"
)
echo       Target ROCm 10.2.0 device architecture(s): %ARCH_LIST%

for %%A in (%ARCH_LIST%) do (
    if exist "%ROOT%rocblas\library\Kernels.so-000-%%A.hsaco" if exist "%ROOT%hipblaslt\library\%%A\Kernels.so-000-%%A.hsaco" (
        echo       [SKIP] Device libraries for %%A already present.
    ) else (
        echo       Downloading ROCm 10.2.0 device wheel for %%A...
        curl.exe -fL -C - --retry 8 --retry-delay 5 --progress-bar -o "%TMPDIR%\rocm_dev_%%A.whl" "%ROCM_BASE%/rocm-sdk-device-%%A/rocm_sdk_device_%%A-10.2.0-py3-none-win_amd64.whl"
        if errorlevel 1 goto fail
        echo       Extracting %%A rocBLAS / hipBLASLt / kpack libraries...
        powershell -NoProfile -Command "Add-Type -AssemblyName System.IO.Compression.FileSystem; $arch = '%%A'; $zip = [System.IO.Compression.ZipFile]::OpenRead($env:TMPDIR + '\rocm_dev_' + $arch + '.whl'); $rbDir = Join-Path $env:ROOT 'rocblas\library'; $hbDir = Join-Path $env:ROOT ('hipblaslt\library\' + $arch); $kpDir = Join-Path $env:ROOT '.kpack'; New-Item -ItemType Directory -Force -Path $rbDir,$hbDir,$kpDir | Out-Null; try { foreach ($e in $zip.Entries) { if (-not $e.Name) { continue }; $fn = $e.FullName; if ($fn -like '_rocm_sdk_libraries/bin/rocblas/library/*') { [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $rbDir $e.Name), $true) } elseif ($fn -like ('_rocm_sdk_libraries/bin/hipblaslt/library/' + $arch + '/*')) { [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $hbDir $e.Name), $true) } elseif ($fn -like '_rocm_sdk_libraries/.kpack/blas_lib_*') { [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $kpDir $e.Name), $true) } } } finally { $zip.Dispose() }"
        if errorlevel 1 goto fail
        del /q "%TMPDIR%\rocm_dev_%%A.whl" 2>nul
    )
)

:step_rocm_check
if not exist "%ROOT%amdhip64_7.dll" (
    echo [ERROR] Failed to extract amdhip64_7.dll!
    goto fail
)
if not exist "%ROOT%rocblas.dll" (
    echo [ERROR] Failed to extract rocblas.dll!
    goto fail
)
if not exist "%ROOT%origami.dll" (
    echo [ERROR] Failed to extract origami.dll!
    goto fail
)
echo       [OK] Installed ROCm 10.2.0 runtime DLLs and device libraries (%ARCH_LIST%) next to h3rust.exe.

REM ----------------------------------------------------------------------------
REM [3/5] FFmpeg + FFprobe (BtbN GPL Windows build: AMD AMF + NVENC enabled)
REM ----------------------------------------------------------------------------
:step_ffmpeg
echo.
echo [3/5] Checking FFmpeg / FFprobe...
if exist "%ROOT%ffmpeg.exe" if exist "%ROOT%ffprobe.exe" (
    echo       [SKIP] ffmpeg.exe and ffprobe.exe already present.
    goto step_tokenizer
)
echo       Downloading FFmpeg Windows GPL build (AMD AMF enabled, GitHub CDN, ~196 MiB)...
set "FFMPEG_URL=https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
curl.exe -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "%TMPDIR%\ffmpeg.zip" "%FFMPEG_URL%"
if errorlevel 1 goto fail

if exist "%TMPDIR%\ffmpeg_ext" rmdir /s /q "%TMPDIR%\ffmpeg_ext"
mkdir "%TMPDIR%\ffmpeg_ext"
echo       Extracting ffmpeg.exe and ffprobe.exe...
tar.exe -xf "%TMPDIR%\ffmpeg.zip" -C "%TMPDIR%\ffmpeg_ext"
if errorlevel 1 goto fail

for /r "%TMPDIR%\ffmpeg_ext" %%F in (ffmpeg.exe ffprobe.exe) do (
    if exist "%%F" copy /y "%%F" "%ROOT%" >nul
)
rmdir /s /q "%TMPDIR%\ffmpeg_ext" 2>nul
del /q "%TMPDIR%\ffmpeg.zip" 2>nul

if not exist "%ROOT%ffmpeg.exe" (
    echo [ERROR] Failed to extract ffmpeg.exe!
    goto fail
)
if not exist "%ROOT%ffprobe.exe" (
    echo [ERROR] Failed to extract ffprobe.exe!
    goto fail
)
echo       [OK] Installed ffmpeg.exe and ffprobe.exe next to h3rust.exe.

REM ----------------------------------------------------------------------------
REM [4/5] Qwen Tokenizer (vocab.json + merges.txt)
REM ----------------------------------------------------------------------------
:step_tokenizer
echo.
echo [4/5] Checking Qwen Tokenizer (vocab.json, merges.txt)...
call :dl_file "https://raw.githubusercontent.com/comfyanonymous/ComfyUI/master/comfy/text_encoders/qwen25_tokenizer/vocab.json" "%MODELS%\tokenizer\vocab.json" 2776833 "vocab.json"
if errorlevel 1 goto fail
call :dl_file "https://raw.githubusercontent.com/comfyanonymous/ComfyUI/master/comfy/text_encoders/qwen25_tokenizer/merges.txt" "%MODELS%\tokenizer\merges.txt" 1671853 "merges.txt"
if errorlevel 1 goto fail

REM ----------------------------------------------------------------------------
REM [5/5] MiniMax H3 Models (Hugging Face: Comfy-Org/MiniMax-H3)
REM ----------------------------------------------------------------------------
echo.
if "%RUNTIME_ONLY%"=="1" (
    echo [5/5] --runtime-only specified: skipping .safetensors model downloads.
    goto verify
)

echo [5/5] Downloading MiniMax H3 models from Hugging Face (Comfy-Org/MiniMax-H3)...
echo       (Interrupted downloads automatically resume on re-run.)
set "HF_BASE=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main"

call :dl_file "%HF_BASE%/vae/minimax_h3_audio_vae_fp32.safetensors" "%MODELS%\vae\minimax_h3_audio_vae_fp32.safetensors" 605254808 "Audio VAE FP32 (577 MiB)"
if errorlevel 1 goto fail

call :dl_file "%HF_BASE%/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors" "%MODELS%\loras\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors" 1956193000 "Turbo 4-step LoRA (1.82 GiB)"
if errorlevel 1 goto fail

call :dl_file "%HF_BASE%/vae/minimax_h3_video_vae_fp16.safetensors" "%MODELS%\vae\minimax_h3_video_vae_fp16.safetensors" 5207808496 "Video VAE FP16 (4.85 GiB)"
if errorlevel 1 goto fail

call :dl_file "%HF_BASE%/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" "%MODELS%\text_encoders\qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" 15687142551 "Qwen3-VL-32B NVFP4 (14.6 GiB)"
if errorlevel 1 goto fail

if "%USE_W6A8%"=="1" (
    call :dl_file "%HF_BASE%/diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors" "%MODELS%\diffusion_models\minimax_h3_ref2va_pruned_w6a8.safetensors" 15983746636 "Ref2VA DiT W6A8 ConvRot (14.9 GiB)"
    if errorlevel 1 goto fail
    if "%WITH_FL2VA%"=="1" (
        call :dl_file "%HF_BASE%/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors" "%MODELS%\diffusion_models\minimax_h3_fl2va_pruned_w6a8.safetensors" 15983746636 "FL2VA DiT W6A8 ConvRot (14.9 GiB)"
        if errorlevel 1 goto fail
    )
) else (
    call :dl_file "%HF_BASE%/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" "%MODELS%\diffusion_models\minimax_h3_ref2va_pruned_int8_convrot.safetensors" 20970379616 "Ref2VA DiT INT8 ConvRot (19.5 GiB)"
    if errorlevel 1 goto fail
    if "%WITH_FL2VA%"=="1" (
        call :dl_file "%HF_BASE%/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors" "%MODELS%\diffusion_models\minimax_h3_fl2va_pruned_int8_convrot.safetensors" 20970379616 "FL2VA DiT INT8 ConvRot (19.5 GiB)"
        if errorlevel 1 goto fail
    )
)

REM ----------------------------------------------------------------------------
REM Verification
REM ----------------------------------------------------------------------------
:verify
if exist "%TMPDIR%" rmdir /s /q "%TMPDIR%" 2>nul
echo.
echo ============================================================================
echo  Verifying installation...
echo ============================================================================
"%ROOT%ffmpeg.exe" -version | findstr /B /C:"ffmpeg version"
if exist "%ROOT%h3rust.exe" (
    "%ROOT%h3rust.exe" info
    if errorlevel 1 (
        echo [WARN] h3rust.exe info returned an error. Check that an AMD RDNA3/RDNA4 GPU and recent Adrenalin driver are installed.
        goto fail
    )
) else (
    echo [NOTE] Place h3rust.exe in %ROOT% to complete the portable folder.
)

echo.
echo ============================================================================
echo  Setup complete (AMD RDNA3 / RDNA4 ROCm/HIP). Example commands:
echo    [Speed Priority: Express3 / dense-fp8 / INT8-VAE]
echo      "%ROOT%h3rust.exe" generate --lora turbo:1.0 --express3 --dense-fp8 --video-vae-int8 --prompt "your prompt" --out output\test
echo    [Balanced: Turbo4 / dense-fp8-hq / INT8-VAE]
echo      "%ROOT%h3rust.exe" generate --lora turbo:1.0 --preset turbo4 --dense-fp8-hq --video-vae-int8 --prompt "your prompt" --out output\test
echo    [Quality Priority: Turbo4 / dense-fp8-hq / FP16-VAE]
echo      "%ROOT%h3rust.exe" generate --lora turbo:1.0 --preset turbo4 --dense-fp8-hq --no-video-vae-int8 --prompt "your prompt" --out output\test
echo ============================================================================
if "%NO_PAUSE%"=="0" echo %cmdcmdline% | find /i "/c" >nul && pause
exit /b 0

REM ----------------------------------------------------------------------------
REM Helper: dl_file <url> <dest_path> <expected_bytes> <label>
REM ----------------------------------------------------------------------------
:dl_file
set "DL_URL=%~1"
set "DL_DST=%~2"
set "DL_EXP=%~3"
set "DL_LBL=%~4"

if not exist "%DL_DST%" (
    echo       [GET] %DL_LBL%...
    goto dl_exec
)
for /f %%S in ('powershell -NoProfile -Command "$len = [int64](Get-Item -LiteralPath $env:DL_DST).Length; $exp = [int64]$env:DL_EXP; if ($len -eq $exp) { 'EQ' } elseif ($len -gt $exp) { 'GT' } else { [string]$len }"') do set "DL_CUR=%%S"
if "!DL_CUR!"=="EQ" (
    echo       [SKIP] %DL_LBL% already complete.
    exit /b 0
)
if "!DL_CUR!"=="GT" (
    echo       [RESET] %DL_LBL% larger than expected, re-downloading...
    del /q "%DL_DST%" 2>nul
) else (
    echo       [RESUME] %DL_LBL% ^(!DL_CUR! / %DL_EXP% bytes^)...
)

:dl_exec
curl.exe -fL -C - --retry 8 --retry-delay 5 --progress-bar -o "%DL_DST%" "%DL_URL%"
if errorlevel 1 (
    echo [ERROR] Download failed: %DL_LBL%
    exit /b 1
)

for /f %%S in ('powershell -NoProfile -Command "(Get-Item -LiteralPath $env:DL_DST).Length"') do set "DL_FINAL=%%S"
if not "!DL_FINAL!"=="%DL_EXP%" (
    echo [WARN] Size mismatch for %DL_LBL%: got !DL_FINAL!, expected %DL_EXP%.
    echo        Re-run setup_h3rust_amd.bat to resume or verify.
    exit /b 1
)
echo       [OK] %DL_LBL% verified ^(!DL_FINAL! bytes^).
exit /b 0

:fail
echo.
echo [FAILED] Setup did not complete. Fix the issue above and re-run setup_h3rust_amd.bat.
if "%NO_PAUSE%"=="0" echo %cmdcmdline% | find /i "/c" >nul && pause
exit /b 1
