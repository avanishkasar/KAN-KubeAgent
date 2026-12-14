@echo off
cd /d %~dp0..\..\..
set OMP_NUM_THREADS=1
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase2_public --phase2b --seeds 5 --workers 3 --pysr --resume --cpu-hours 12 >> experiments\results\jmlr\phase2_nb201_pd1.log 2>&1
echo phase2b rc=%errorlevel% >> experiments\results\jmlr\run_pending.status
.venv-p1\Scripts\python.exe -u -m experiments.jmlr.phase1_replay --data v2 --headline-only --workers 3 --resume >> experiments\results\jmlr\phase1_replay_v2_source_symbolic.log 2>&1
echo leakfix rc=%errorlevel% >> experiments\results\jmlr\run_pending.status
