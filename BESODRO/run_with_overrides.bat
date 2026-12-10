@echo off
setlocal
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"b\":3,\"totdispfact\": 1.25,\"maxt\": 1200}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"b\":6,\"totdispfact\": 1.25,\"maxt\": 1200}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"b\":9,\"totdispfact\": 1.25,\"maxt\": 1200}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
