@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --panels lowo/lcbench --output experiments\results\jmlr\phase2c_crossfit_lcb.json > experiments\results\jmlr\phase2c_crossfit_lcb.log 2>&1
echo crossfit_lcb rc=%ERRORLEVEL% >> experiments\results\jmlr\run_pending.status
