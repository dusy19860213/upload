@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "VENV=.venv"

echo [%date% %time%] 项目目录: %cd%
echo.

where py >nul 2>&1
if %errorlevel% equ 0 (
  set "PY=py -3"
) else (
  where python >nul 2>&1
  if errorlevel 1 goto no_py
  set "PY=python"
)

echo 使用解释器调用: %PY%
%PY% -c "import sys; v=sys.version_info; assert v.major==3 and v.minor>=10, ('需要 Python 3.10+，当前:', sys.version)" 2>nul
if errorlevel 1 (
  echo [错误] 需要 Python 3.10 或更高版本。
  goto end
)

if exist "%VENV%\Scripts\python.exe" (
  echo [提示] 已存在 %VENV% ，将直接使用其 pip 重装/更新依赖。
) else (
  echo [1/3] 创建虚拟环境 "%VENV%" ...
  %PY% -m venv "%VENV%"
  if errorlevel 1 goto venv_fail
)

echo [2/3] 升级 pip ...
call "%VENV%\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel

echo [3/3] 安装 requirements.txt （若网络慢可多试几次）...
call "%VENV%\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 goto pip_fail

echo.
echo [完成] 环境已就绪。请双击运行「启动程序.bat」，或手动执行：
echo   %VENV%\Scripts\python.exe run_gui.py
goto end

:no_py
echo [错误] 未检测到 Python。请安装 Python 3.10+ 并勾选「Add to PATH」，
echo 或确保「py」启动器可用: https://www.python.org/downloads/
goto end_bad

:venv_fail
echo [错误] 无法创建虚拟环境，请确认已勾选 pip 且无权限/杀软阻拦。
goto end_bad

:pip_fail
echo [错误] pip 安装失败。可尝试管理员代理、镜像或单独安装出错包后再运行本脚本。
goto end_bad

:end
echo.
pause
exit /b 0

:end_bad
pause
exit /b 1
