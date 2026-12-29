@echo off
setlocal
chcp 65001 >nul
title Dartpult Training
cd /d "%~dp0"
if not exist "teile\training.py" (
  echo Bitte zuerst die ZIP-Datei entpacken: Rechtsklick, "Alle extrahieren". Danach diese Datei im entpackten Ordner starten.
  goto ende
)
set "W=%~dp0werkzeug"
set "N=uv-x86_64-pc-windows-msvc.zip"
set "H=4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"
set "UV_CACHE_DIR=%W%\z"
set "UV_PYTHON_INSTALL_DIR=%W%\python"
set "UV_NO_CONFIG=1"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%W%" mkdir "%W%"
if not exist "arbeit" mkdir "arbeit"
if exist "%W%\uv.exe" goto python
echo Das Installationswerkzeug uv wird geladen ...
curl.exe -fL --retry 3 -o "%W%\uv.zip" "https://github.com/astral-sh/uv/releases/download/0.14.0/%N%"
if not %errorlevel%==0 (
  echo Laden fehlgeschlagen. Bitte die Internetverbindung kontrollieren und neu starten.
  goto ende
)
certutil -hashfile "%W%\uv.zip" SHA256 | findstr /i "%H%" >nul
if not %errorlevel%==0 (
  del "%W%\uv.zip"
  echo Die geladene Datei ist fehlerhaft. Bitte neu starten.
  goto ende
)
tar.exe -xf "%W%\uv.zip" -C "%W%"
del "%W%\uv.zip"
if not exist "%W%\uv.exe" (
  echo Entpacken fehlgeschlagen. Bitte neu starten.
  goto ende
)
:python
if exist "%W%\umgebung\Scripts\python.exe" goto pakete
echo Python wird eingerichtet ...
"%W%\uv.exe" venv --quiet --managed-python --python 3.12 "%W%\umgebung"
if not %errorlevel%==0 (
  rmdir /s /q "%W%\umgebung" 2>nul
  echo Python konnte nicht eingerichtet werden. Bitte neu starten.
  goto ende
)
:pakete
"%W%\umgebung\Scripts\python.exe" teile\einrichten.py "%W%\uv.exe"
if not %errorlevel%==0 goto ende
"%W%\umgebung\Scripts\python.exe" teile\training.py %*
:ende
echo.
if not defined DARTPULT_OHNE_PAUSE pause
