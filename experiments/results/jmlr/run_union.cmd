@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid union --panels lobo/lcbench,pooled,lobo/own_v2,lobo/pd1,lobo/nb201,lowo/pd1,lowo/own_v2,lowo/lcbench --output experiments\results\jmlr\phase2c_union.json > experiments\results\jmlr\phase2c_union.log 2>&1
echo union rc=%errorlevel% >> experiments\results\jmlr\run_pending.status
