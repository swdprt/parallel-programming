@echo off
rem Build and run the experiment series for lab 4 (Jacobi method, CUDA) on Windows.
rem Run from "x64 Native Tools Command Prompt for VS":  run_experiments.bat
rem Optional environment variables: REPEATS, EPS, SIZES, BLOCK_N, CPU_MAX_N, ARCH (e.g. sm_86)
setlocal
cd /d "%~dp0"

if "%REPEATS%"=="" set REPEATS=3
if "%EPS%"=="" set EPS=1e-8
if "%SIZES%"=="" set SIZES=256 512 1024 2048 4096 8192
if "%BLOCK_N%"=="" set BLOCK_N=4096
if "%CPU_MAX_N%"=="" set CPU_MAX_N=4096
set BLOCKS=32 64 128 256 512 1024
set MAX_ITER=100000

echo === Environment ===
(date /t & time /t & nvidia-smi & nvcc --version) > gpu_info.txt 2>&1
type gpu_info.txt
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv >> gpu_info.txt 2>nul

echo === Build ===
if defined ARCH goto build_arch
nvcc -O3 -arch=native -o jacobi_cuda.exe jacobi_cuda.cu 2>nul
if not errorlevel 1 goto built
nvcc -O3 -o jacobi_cuda.exe jacobi_cuda.cu
if errorlevel 1 goto fail
goto built
:build_arch
nvcc -O3 -arch=%ARCH% -o jacobi_cuda.exe jacobi_cuda.cu
if errorlevel 1 goto fail
:built
echo Build finished.

if not exist logs mkdir logs
echo series,mode,n,block,grid,iterations,loop_ms,total_ms,residual,max_err,run> results.csv

echo === Series 1: time vs. problem size (block=256) ===
for %%n in (%SIZES%) do (
  if %%n LEQ %CPU_MAX_N% call :run size %%n 0 cpu
  call :run size %%n 256 row_thread
  call :run size %%n 256 row_block
)

echo === Series 2: time vs. block size (n=%BLOCK_N%) ===
for %%b in (%BLOCKS%) do (
  call :run block %BLOCK_N% %%b row_thread
  call :run block %BLOCK_N% %%b row_block
)

echo === Series 3: time vs. block size (n=1024) ===
for %%b in (%BLOCKS%) do (
  call :run block 1024 %%b row_thread
  call :run block 1024 %%b row_block
)

if exist logs\tmp_out.txt del logs\tmp_out.txt
if exist logs\tmp_console.txt del logs\tmp_console.txt
echo === Done. Results: results.csv, gpu_info.txt ===
exit /b 0

:run
set SERIES=%~1
set RN=%~2
set RBLK=%~3
set RMODE=%~4
for /l %%r in (1,1,%REPEATS%) do (
  jacobi_cuda.exe gen:%RN% logs\tmp_out.txt %EPS% %MAX_ITER% %RBLK% %RMODE% > logs\tmp_console.txt 2>&1
  for /f "tokens=1* delims=," %%a in ('findstr /b "RESULT," logs\tmp_console.txt') do (
    >>results.csv echo %SERIES%,%%b,%%r
    echo [%SERIES%] %RMODE% n=%RN% block=%RBLK% run=%%r: %%b
  )
)
exit /b 0

:fail
echo Build failed.
exit /b 1
