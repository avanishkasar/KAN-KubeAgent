@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --no-ebm --crossfit 3 --patience-grid wide --output experiments\results\jmlr\phase2c_widepat.json > experiments\results\jmlr\phase2c_widepat.log 2>&1
echo widepat rc=%errorlevel% >> experiments\results\jmlr\run_pending.status
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --no-ebm --crossfit 3 --patience-grid rel --output experiments\results\jmlr\phase2c_relonly.json > experiments\results\jmlr\phase2c_relonly.log 2>&1
echo relonly rc=%errorlevel% >> experiments\results\jmlr\run_pending.status
