@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --no-ebm --crossfit 3 --patience-grid both --veto --delay-control --output experiments\results\jmlr\phase2c_delay.json > experiments\results\jmlr\phase2c_delay.log 2>&1
echo delay rc=%errorlevel% >> experiments\results\jmlr\run_pending.status
