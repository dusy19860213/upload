@echo off

chcp 65001 >nul

cd /d "%~dp0"



REM 优先使用项目内虚拟环境（换电脑复制文件夹后请先运行 setup_env.bat）

if exist "%~dp0.venv\Scripts\python.exe" (

    "%~dp0.venv\Scripts\python.exe" run_gui.py

    if errorlevel 1 goto fail

    exit /b 0

)

if exist "%~dp0venv\Scripts\python.exe" (

    "%~dp0venv\Scripts\python.exe" run_gui.py

    if errorlevel 1 goto fail

    exit /b 0

)



where py >nul 2>&1

if %errorlevel% equ 0 (

    py -3 run_gui.py

    if errorlevel 1 goto fail

    exit /b 0

)



where python >nul 2>&1

if %errorlevel% equ 0 (

    python run_gui.py

    if errorlevel 1 goto fail

    exit /b 0

)



echo [错误] 未找到 Python。请安装 Python 3.10+ 或将「py/python」加入 PATH。

echo 建议在本目录先运行 setup_env.bat 创建 .venv 后再启动。

pause

exit /b 1



:fail

echo.

echo 程序异常退出。若提示缺少模块，请在本目录运行 setup_env.bat 安装依赖。

pause

exit /b 1

