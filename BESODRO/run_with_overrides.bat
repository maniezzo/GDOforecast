@echo off
setlocal
c:/venv/OpAn311/Scripts/python update_config.py config.json "{\"seed\":666,\"numCustomers\":50,\"numRep\":3,\"isUseCase\":false}"
if errorlevel 1 exit /b 1
c:/venv/OpAn311/Scripts/python main.py