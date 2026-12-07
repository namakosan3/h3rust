@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ============================================================================
REM h3rust Portable One-Click Environment Setup (Windows 10/11 x64)
REM Place h3rust.exe and setup_h3rust.bat in the same folder and run this file.
REM No Python, PyTorch, CUDA Toolkit, or Visual Studio installation required!
REM
REM Options:
REM   setup_h3rust.bat                Standard setup (DLLs + FFmpeg + Tokenizer + Ref2VA INT8 + Turbo LoRA, ~43 GiB)
REM   setup_h3rust.bat --w6a8         Use official ComfyUI W6A8 DiT (~14.9 GiB, recommended for 16-24 GiB GPUs, ~39 GiB total)
REM   setup_h3rust.bat --with-fl2va   Also download FL2VA DiT model (+19.5 GiB INT8 / +14.9 GiB with --w6a8)
REM   setup_h3rust.bat --runtime-only Only install cuBLAS 13 DLLs + FFmpeg + Tokenizer (~0.5 GiB)
REM ============================================================================

set "ROOT=%~dp0"
set "TMPDIR=%ROOT%_setup_tmp"
set "MODELS=%ROOT%models"
set "WITH_FL2VA=0"
set "USE_W6A8=0"
set "RUNTIME_ONLY=0"
set "NO_PAUSE=0"
set "SKIP_SPACE_CHECK=0"

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--with-fl2va" set "WITH_FL2VA=1"
if /I "%~1"=="--w6a8" set "USE_W6A8=1"
if /I "%~1"=="--runtime-only" set "RUNTIME_ONLY=1"
if /I "%~1"=="--no-pause" set "NO_PAUSE=1"
if /I "%~1"=="--skip-space-check" set "SKIP_SPACE_CHECK=1"
if /I "%~1"=="-h" goto show_help
if /I "%~1"=="--help" goto show_help
shift
goto parse_args

:show_help
echo Usage: setup_h3rust.bat [--w6a8] [--with-fl2va] [--runtime-only] [--no-pause] [--skip-space-check]
echo   --w6a8             Download official ComfyUI W6A8 DiT (14.89 GiB) instead of INT8 (19.53 GiB)
echo                      Recommended for 16 GiB / 24 GiB GPUs (RTX 5060 Ti / 5070 Ti / 4090)
echo   --with-fl2va       Also download FL2VA DiT model (+19.5 GiB INT8, or +14.9 GiB with --w6a8)
echo   --runtime-only     Only install cuBLAS 13 DLLs, FFmpeg, and Qwen tokenizer (skip .safetensors)
echo   --no-pause         Do not pause at exit
echo   --skip-space-check Skip free disk space pre-check
exit /b 0

:args_done
echo ============================================================================
echo  h3rust Portable Environment Setup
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
powershell -NoProfile -Command "$root = [System.IO.Path]::GetPathRoot($env:ROOT); $drv = New-Object System.IO.DriveInfo($root); $free = [int64]$drv.AvailableFreeSpace; $need = [int64](1500MB); if ($env:RUNTIME_ONLY -ne '1') { $ditRef = if ($env:USE_W6A8 -eq '1') { @('diffusion_models\minimax_h3_ref2va_pruned_w6a8.safetensors', [int64]15983746636) } else { @('diffusion_models\minimax_h3_ref2va_pruned_int8_convrot.safetensors', [int64]20970379616) }; $ditFl = if ($env:USE_W6A8 -eq '1') { @('diffusion_models\minimax_h3_fl2va_pruned_w6a8.safetensors', [int64]15983746636) } else { @('diffusion_models\minimax_h3_fl2va_pruned_int8_convrot.safetensors', [int64]20970379616) }; $files = @( @('vae\minimax_h3_audio_vae_fp32.safetensors', [int64]605254808), @('loras\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors', [int64]1956193000), @('vae\minimax_h3_video_vae_fp16.safetensors', [int64]5207808496), @('text_encoders\qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', [int64]15687142551), $ditRef ); if ($env:WITH_FL2VA -eq '1') { $files += ,$ditFl }; foreach ($f in $files) { $p = Join-Path $env:MODELS $f[0]; $have = if (Test-Path -LiteralPath $p) { [int64](Get-Item -LiteralPath $p).Length } else { [int64]0 }; $rem = $f[1] - $have; if ($rem -gt 0) { $need += $rem } } }; $freeGb = [Math]::Round($free / 1GB, 2); $needGb = [Math]::Round($need / 1GB, 2); if ($free -lt $need) { Write-Host ('      [ERROR] Not enough free space on ' + $root + ' (free: ' + $freeGb + ' GiB, needed: ~' + $needGb + ' GiB).'); exit 1 } else { Write-Host ('      [OK] Free space on ' + $root + ': ' + $freeGb + ' GiB (remaining needed: ~' + $needGb + ' GiB).') }"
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
REM [2/5] CUDA 13.2 cuBLAS Runtime DLLs (cublas64_13.dll, cublasLt64_13.dll)
REM ----------------------------------------------------------------------------
echo.
echo [2/5] Checking CUDA 13.2 cuBLAS DLLs...
if exist "%ROOT%cublas64_13.dll" if exist "%ROOT%cublasLt64_13.dll" (
    echo       [SKIP] cublas64_13.dll and cublasLt64_13.dll already present.
    goto step_ffmpeg
)
echo       Downloading NVIDIA official libcublas 13.3.0.5 Windows archive (~369 MiB)...
set "CUBLAS_URL=https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-13.3.0.5-archive.zip"
curl.exe -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "%TMPDIR%\libcublas.zip" "%CUBLAS_URL%"
if errorlevel 1 goto fail

if exist "%TMPDIR%\cublas_ext" rmdir /s /q "%TMPDIR%\cublas_ext"
mkdir "%TMPDIR%\cublas_ext"
echo       Extracting cublas64_13.dll and cublasLt64_13.dll...
tar.exe -xf "%TMPDIR%\libcublas.zip" -C "%TMPDIR%\cublas_ext"
if errorlevel 1 goto fail

for /r "%TMPDIR%\cublas_ext" %%F in (cublas64_13.dll cublasLt64_13.dll) do (
    if exist "%%F" copy /y "%%F" "%ROOT%" >nul
)
rmdir /s /q "%TMPDIR%\cublas_ext" 2>nul
del /q "%TMPDIR%\libcublas.zip" 2>nul

if not exist "%ROOT%cublas64_13.dll" (
    echo [ERROR] Failed to extract cublas64_13.dll!
    goto fail
)
if not exist "%ROOT%cublasLt64_13.dll" (
    echo [ERROR] Failed to extract cublasLt64_13.dll!
    goto fail
)
echo       [OK] Installed cublas64_13.dll and cublasLt64_13.dll next to h3rust.exe.

REM ----------------------------------------------------------------------------
REM [3/5] FFmpeg + FFprobe (NVENC-enabled Windows build)
REM ----------------------------------------------------------------------------
:step_ffmpeg
echo.
echo [3/5] Checking FFmpeg / FFprobe...
if exist "%ROOT%ffmpeg.exe" if exist "%ROOT%ffprobe.exe" (
    echo       [SKIP] ffmpeg.exe and ffprobe.exe already present.
    goto step_tokenizer
)
echo       Downloading FFmpeg Windows GPL build (NVENC-enabled, GitHub CDN, ~196 MiB)...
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
        echo [WARN] h3rust.exe info returned an error. Check that an RTX 40/50 series GPU and CUDA 13 driver are installed.
        goto fail
    )
) else (
    echo [NOTE] Place h3rust.exe in %ROOT% to complete the portable folder.
)

echo.
echo ============================================================================
echo  Setup complete. Example commands:
echo    [Default - Preset B: Quality Priority (~168s cached for 294f 1280x704 on RTX 5090)]
echo      "%ROOT%h3rust.exe" generate --lora turbo:1.0 --prompt "your prompt" --out output\test
echo    [Speed Priority - Preset A (all-step FP8++)]
echo      "%ROOT%h3rust.exe" generate --lora turbo:1.0 --dense-fp8 --prompt "your prompt" --out output\test
echo    [Best Previz Fidelity - Preset F]
echo      "%ROOT%h3rust.exe" generate --lora turbo:1.0 --dense-fp8 --previz-scale 0.75 --prompt "your prompt" --out output\test
echo ============================================================================
if "%NO_PAUSE%"=="0" echo %cmdcmdline% | find /i "/c" >nul && pause
exit /b 0

REM ----------------------------------------------------------------------------
REM Helper: dl_file <url> <dest_path> <expected_bytes> <label>
REM Uses $env:DL_DST in PowerShell (safe for spaces/apostrophes & >2GB 64-bit sizes).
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
    echo        Re-run setup_h3rust.bat to resume or verify.
    exit /b 1
)
echo       [OK] %DL_LBL% verified ^(!DL_FINAL! bytes^).
exit /b 0

:fail
echo.
echo [FAILED] Setup did not complete. Fix the issue above and re-run setup_h3rust.bat.
if "%NO_PAUSE%"=="0" echo %cmdcmdline% | find /i "/c" >nul && pause
exit /b 1
