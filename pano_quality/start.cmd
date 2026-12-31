@echo off
pushd "%~dp0" || exit /b 1
python -X utf8 run.py
popd
pause
