@echo off
cd /d %~dp0..\..\..
python -u experiments\jmlr\lcpfn_scores.py 2 >> experiments\results\jmlr\lcpfn_scores.log 2>&1
echo lcpfn rc=%errorlevel% >> experiments\results\jmlr\run_pending.status
