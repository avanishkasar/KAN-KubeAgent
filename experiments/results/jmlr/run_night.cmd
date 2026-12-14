@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
set P=lobo/lcbench,lowo/lcbench,lobo/own_v2,pooled,lobo/pd1,lowo/pd1,lobo/nb201,lowo/own_v2
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --panels %P% --output experiments\results\jmlr\phase2c_cf3_points.json >> experiments\results\jmlr\phase2c_cf3_points.log 2>&1
echo cf3_points rc=%ERRORLEVEL% >> experiments\results\jmlr\run_pending.status
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 5 --panels lobo/lcbench,lobo/own_v2,pooled,lobo/pd1,lowo/pd1,lobo/nb201,lowo/own_v2,lowo/lcbench --output experiments\results\jmlr\phase2c_crossfit5.json >> experiments\results\jmlr\phase2c_crossfit5.log 2>&1
echo crossfit5 rc=%ERRORLEVEL% >> experiments\results\jmlr\run_pending.status
