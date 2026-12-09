@echo off
setlocal
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"m\":25,\"totdispfact\": 1.25,\"maxt\": 1200}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"m\":125,\"totdispfact\": 1.25,\"maxt\": 900}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"m\":75,\"d",10,\"totdispfact\": 1.25,\"maxt\": 900}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"m\":75,\"d",40,\"totdispfact\": 1.25,\"maxt\": 900}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py