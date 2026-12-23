@echo off
cd /d "%~dp0"
start "Local AI Chat - port 5001" cmd /k py chat.py
start "Local AI Support - port 5002" cmd /k py depression.py
py discord_local_ai.py
pause
