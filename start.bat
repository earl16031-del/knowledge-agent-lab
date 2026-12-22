@echo off
chcp 65001 >nul
title Knowledge-Agent-Lab (RAG + Agent 实验室)
cd /d "%~dp0"

echo =========================================================
echo   正在启动 Knowledge-Agent-Lab (第 2 轮 Agent 实验室)...
echo =========================================================

for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
  if /i "%%A"=="HTTPS_PROXY" set "HTTPS_PROXY=%%B"
  if /i "%%A"=="HTTP_PROXY" set "HTTP_PROXY=%%B"
)
set NODE_USE_ENV_PROXY=1
set NO_PROXY=127.0.0.1,localhost,api.deepseek.com

node server.js
pause
