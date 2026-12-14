@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --no-ebm --crossfit 3 --patience-grid both --veto --exclude pd1/translate_wmt__xformer_translate__64 --panels lobo/pd1,lowo/pd1,pooled,lobo/lcbench,lobo/own_v2,lobo/nb201 --output experiments\results\jmlr\phase2c_nowmt_rel.json > experiments\results\jmlr\phase2c_nowmt_rel.log 2>&1
echo nowmtrel rc=%ERRORLEVEL% >> experiments\results\jmlr\run_pending.status
