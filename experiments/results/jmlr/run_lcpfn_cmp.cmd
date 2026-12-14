@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
python -m experiments.jmlr.phase2c_lcpfn --workers 2 --n-bootstrap 5000 > experiments\results\jmlr\phase2c_lcpfn.log 2>&1
echo lcpfn_cmp rc=%ERRORLEVEL% >> experiments\results\jmlr\run_pending.status
