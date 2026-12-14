@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
set KAN_EXTRA_FEATURES=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --no-ebm --crossfit 3 --patience-grid both --veto --panels lobo/lcbench,pooled,lobo/pd1,lobo/own_v2,lowo/pd1,lowo/own_v2,lobo/nb201,lowo/lcbench --output experiments\results\jmlr\phase2c_extra.json > experiments\results\jmlr\phase2c_extra2.log 2>&1
echo extra rc=%ERRORLEVEL% >> experiments\results\jmlr\run_pending.status
