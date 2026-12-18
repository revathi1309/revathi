@echo off
rem Starts the ASCII Portrait Studio and opens it in your browser.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating the Python environment, this happens once...
    py -3.12 -m venv --system-site-packages .venv 2>nul || py -3 -m venv --system-site-packages .venv || goto :fail
    .venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
)
.venv\Scripts\python.exe app.py --open
goto :eof
:fail
echo Setup failed. See the messages above.
pause
