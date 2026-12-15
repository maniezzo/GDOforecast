@echo off
setlocal
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"numscen\":50,\"m\": 75}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"numscen\":100,\"m\": 75}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"numscen\":125,\"m\": 75}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
