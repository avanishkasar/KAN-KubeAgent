@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --no-ebm --crossfit 5 --patience-grid both --veto --panels lobo/lcbench,pooled,lobo/pd1 --output experiments\results\jmlr\phase2c_cf5_relpat.json > experiments\results\jmlr\phase2c_cf5_relpat.log 2>&1
echo cf5rel rc=%ERRORLEVEL% >> experiments\results\jmlr\run_pending.status
