@echo off
cd /d "%~dp0..\..\.." || exit /b 1
setlocal
set "OMP_NUM_THREADS=1"
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid both --record-fixed-caps --panels lobo/lcbench --exclude nb201/cifar10-valid --output experiments\results\jmlr\phase2c_paired_nonb_both.json > experiments\results\jmlr\phase2c_paired_nonb_both.log 2>&1
exit /b %errorlevel%
