@echo off
rem COMSOL 2D cross-check of the beam FE model (Section 4.4, Fig. 4).
rem Run on a Windows PC with COMSOL 6.1 and a valid license. Edit COMSOLBIN below.
rem If COMSOL's security setting blocks file writes from the batch class, the
rem class prints its results ("KAPPA,..." lines) and this script captures the console in
rem out\console_log.txt (shown live in the window as well).
setlocal
set "COMSOLBIN=C:\Program Files\COMSOL\COMSOL61\Multiphysics\bin\win64"
cd /d "%~dp0"
if not exist out mkdir out
if exist BilayerXcheck.class del BilayerXcheck.class

echo [%date% %time%] compiling BilayerXcheck.java ...
"%COMSOLBIN%\comsolcompile.exe" BilayerXcheck.java > out\compile_log.txt 2>&1
if not exist BilayerXcheck.class (
  echo.
  echo *** COMPILE FAILED. See out\compile_log.txt ***
  type out\compile_log.txt
  pause
  exit /b 1
)

echo [%date% %time%] running COMSOL batch (4 cases) ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "& '%COMSOLBIN%\comsolbatch.exe' -inputfile BilayerXcheck.class -batchlog out\batch_log.txt 2>&1 | Tee-Object -FilePath out\console_log.txt"
echo [%date% %time%] finished.
echo.
dir /b out
echo.
echo Done. Results are in out\console_log.txt
pause
