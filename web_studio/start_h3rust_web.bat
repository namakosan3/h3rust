@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
set "HOST=127.0.0.1"
set "PORT=7860"

if exist "%ROOT%.env" (
    for /f "usebackq tokens=1,* delims==" %%A in ("%ROOT%.env") do (
        if /I "%%~A"=="H3RUST_WEB_HOST" if not "%%~B"=="" set "HOST=%%~B"
        if /I "%%~A"=="H3RUST_WEB_PORT" if not "%%~B"=="" set "PORT=%%~B"
    )
)

echo Starting h3rust Web Studio at http://%HOST%:%PORT% ...
start "" "http://%HOST%:%PORT%"
"%ROOT%h3rust-web.exe"
pause
