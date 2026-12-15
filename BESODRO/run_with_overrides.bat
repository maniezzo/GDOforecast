@echo off
setlocal
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"kappa\":0.5,\"gamma\": 0.5}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"kappa\":0.5,\"gamma\": 1}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"kappa\":0.5,\"gamma\": 2}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
