@echo off
cd /d "%~dp0"

if not exist ".venv-fixed\Scripts\python.exe" (
  echo Virtualenv .venv-fixed tidak ditemukan.
  echo Jalankan: python -m venv .venv-fixed
  echo Lalu install dependency yang dibutuhkan.
  pause
  exit /b 1
)

".venv-fixed\Scripts\python.exe" app.py
pause
