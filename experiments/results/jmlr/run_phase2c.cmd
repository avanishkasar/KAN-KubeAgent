@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 2 --seeds 5 --n-bootstrap 5000 >> experiments\results\jmlr\phase2c.log 2>&1
echo phase2c rc=%errorlevel% >> experiments\results\jmlr\run_pending.status
