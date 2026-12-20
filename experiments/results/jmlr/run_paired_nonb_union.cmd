@echo off
cd /d "%~dp0..\..\.." || exit /b 1
setlocal
set "OMP_NUM_THREADS=1"
rem Keep the shipped archives available for report-only reproduction.
if not exist "replay-output\." (
    mkdir replay-output || exit /b 1
)
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid union --record-fixed-caps --panels lobo/lcbench --exclude nb201/cifar10-valid --output replay-output\phase2c_paired_nonb_union.json > replay-output\phase2c_paired_nonb_union.log 2>&1
exit /b %errorlevel%
