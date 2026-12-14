@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --no-ebm --crossfit 3 --patience-grid both --prechelt --output experiments\results\jmlr\phase2c_prechelt.json > experiments\results\jmlr\phase2c_prechelt.log 2>&1
echo prechelt rc=%errorlevel% >> experiments\results\jmlr\run_pending.status
