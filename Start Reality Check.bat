@echo off
rem One click: camera server + 3D robot twin + dashboard. Close this window to stop everything.
cd /d "%~dp0"
set RC_TABLE_W=1550
set RC_TABLE_H=800
set RC_BASE_Y=400
start "" /b cmd /c "timeout /t 4 >nul & start http://localhost:8001/live"
python backend\serve.py
pause
