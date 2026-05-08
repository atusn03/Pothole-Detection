@echo off
setlocal EnableExtensions

rem ================================================================
rem Auto 2-stage training pipeline for train_upgraded.py
rem Stage 1: strong augmentation (stage1 profile)
rem Stage 2: fine-tune from stage1 best.pt (stage2 profile)
rem ================================================================

for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"

set "SCRIPT=%ROOT%\Source\model184\train_upgraded.py"
set "DATA=%ROOT%\dataset_processed\data_processed.yaml"
set "MODEL=%ROOT%\Source\model184\yolov12_evc_sa_p2.yaml"
set "PROJECT=%ROOT%\runs\pothole"

set "EXP=yolov12_p2_auto2stage"
set "STAGE1_NAME=%EXP%_stage1"
set "STAGE2_NAME=%EXP%_stage2"

set "STAGE1_EPOCHS=90"
set "STAGE1_IMGSZ=512"
set "STAGE1_BATCH=8"

set "STAGE2_EPOCHS=60"
set "STAGE2_IMGSZ=640"
set "STAGE2_BATCH=4"

set "DEVICE=0"
set "WORKERS=2"

set "PYTHON_CMD="
where py >nul 2>nul && set "PYTHON_CMD=py -3"
if not defined PYTHON_CMD (
  where python >nul 2>nul && set "PYTHON_CMD=python"
)

if not defined PYTHON_CMD (
  echo [ERROR] Khong tim thay Python (py/python) trong PATH.
  exit /b 1
)

if not exist "%SCRIPT%" (
  echo [ERROR] Khong tim thay script: %SCRIPT%
  exit /b 1
)

if not exist "%DATA%" (
  echo [ERROR] Khong tim thay data yaml: %DATA%
  exit /b 1
)

if not exist "%MODEL%" (
  echo [ERROR] Khong tim thay model yaml: %MODEL%
  exit /b 1
)

echo.
echo [1/2] Stage1 training...
call %PYTHON_CMD% "%SCRIPT%" ^
  --profile stage1 ^
  --data "%DATA%" ^
  --model "%MODEL%" ^
  --epochs %STAGE1_EPOCHS% ^
  --imgsz %STAGE1_IMGSZ% ^
  --batch %STAGE1_BATCH% ^
  --device %DEVICE% ^
  --workers %WORKERS% ^
  --project "%PROJECT%" ^
  --name "%STAGE1_NAME%"

if errorlevel 1 (
  echo [ERROR] Stage1 bi loi. Dung pipeline.
  exit /b 1
)

set "STAGE1_BEST=%PROJECT%\%STAGE1_NAME%\weights\best.pt"
if not exist "%STAGE1_BEST%" (
  echo [ERROR] Khong tim thay best.pt sau stage1: %STAGE1_BEST%
  exit /b 1
)

echo.
echo [2/2] Stage2 fine-tuning...
call %PYTHON_CMD% "%SCRIPT%" ^
  --profile stage2 ^
  --data "%DATA%" ^
  --weights "%STAGE1_BEST%" ^
  --epochs %STAGE2_EPOCHS% ^
  --imgsz %STAGE2_IMGSZ% ^
  --batch %STAGE2_BATCH% ^
  --device %DEVICE% ^
  --workers %WORKERS% ^
  --project "%PROJECT%" ^
  --name "%STAGE2_NAME%"

if errorlevel 1 (
  echo [ERROR] Stage2 bi loi.
  exit /b 1
)

echo.
echo [DONE] Pipeline hoan tat.
echo Stage1 best: %STAGE1_BEST%
echo Stage2 best: %PROJECT%\%STAGE2_NAME%\weights\best.pt
exit /b 0
