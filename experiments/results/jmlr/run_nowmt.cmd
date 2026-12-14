@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 2 --seeds 5 --n-bootstrap 5000 --exclude pd1/translate_wmt__xformer_translate__64 --panels lobo/pd1,lowo/pd1,pooled,lobo/own_v2,lobo/lcbench,lobo/nb201 --output experiments\results\jmlr\phase2c_nowmt.json > experiments\results\jmlr\phase2c_nowmt.log 2>&1
echo nowmt rc=%ERRORLEVEL% >> experiments\results\jmlr\run_pending.status
