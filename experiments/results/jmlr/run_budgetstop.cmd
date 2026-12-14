@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
python -m experiments.jmlr.phase2c_budgetstop --workers 2 --n-bootstrap 5000 --output experiments\results\jmlr\phase2c_budgetstop.json > experiments\results\jmlr\phase2c_budgetstop.log 2>&1
echo budgetstop rc=%ERRORLEVEL% >> experiments\results\jmlr\run_pending.status
