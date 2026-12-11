@echo off
setlocal
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"numCustomers\":100,\"numCenters\": 10}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"numCustomers\":150,\"numCenters\": 15}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py
