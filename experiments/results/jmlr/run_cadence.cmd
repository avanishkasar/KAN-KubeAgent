@echo off
setlocal
pushd "%~dp0..\..\.." || exit /b 1
set "OMP_NUM_THREADS=1"
python -m experiments.jmlr.phase2c_cadence %*
set "cadence_rc=%ERRORLEVEL%"
popd
exit /b %cadence_rc%
