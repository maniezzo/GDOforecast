@echo off
setlocal
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"gamma\":0.5,\"totdispfact\": 1.25,\"maxt\": 1200}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"gamma\":1,\"totdispfact\": 1.25,\"maxt\": 900}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"gamma\":2,\"totdispfact\": 1.25,\"maxt\": 900}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py