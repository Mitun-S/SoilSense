@echo off
rem Double-click to open the SoilSense app. The first start sets things up and takes a few minutes.
setlocal
cd /d "%~dp0ps5_soilsense"
where uv >nul 2>nul
if errorlevel 1 (
  if exist "%USERPROFILE%\.local\bin\uv.exe" ( set "PATH=%USERPROFILE%\.local\bin;%PATH%" ) else (
    echo First start: getting the installer tool uv from astral.sh ...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
  )
)
if not exist ".venv-app\ready" (
  echo Setting up Python 3.12 and the app's packages. This happens once.
  call uv venv --python 3.12 .venv-app || goto :fail
  call uv pip install --python .venv-app\Scripts\python.exe -r requirements-app.txt || goto :fail
  call uv pip install --python .venv-app\Scripts\python.exe --no-deps -e . || goto :fail
  echo ok> .venv-app\ready
)
echo Opening SoilSense. Keep this window open while you use the app; close it to stop.
set "EDGE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if exist "%EDGE%" (
  start "" /b cmd /c "timeout /t 8 /nobreak >nul & start msedge --app=http://localhost:8501"
) else (
  start "" /b cmd /c "timeout /t 8 /nobreak >nul & start http://localhost:8501"
)
.venv-app\Scripts\python.exe -m streamlit run app\main.py --server.port 8501 --server.headless true --server.address localhost
goto :eof
:fail
echo.
echo Setup did not finish. Check the internet connection and double-click this file again.
pause
