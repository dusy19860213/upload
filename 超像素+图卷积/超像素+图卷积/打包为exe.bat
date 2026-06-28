@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo 将尝试用 PyInstaller 打包为单文件 exe（首次会安装 pyinstaller，体积可能较大，含 PyTorch 时更明显）。
echo.

where py >nul 2>&1
if %errorlevel% equ 0 (
    py -3 -m pip install --upgrade pip pyinstaller
    py -3 -m PyInstaller --noconfirm --clean --name "超像素图卷积GUI" --windowed run_gui.py
    goto done
)
where python >nul 2>&1
if %errorlevel% equ 0 (
    python -m pip install --upgrade pip pyinstaller
    python -m PyInstaller --noconfirm --clean --name "超像素图卷积GUI" --windowed run_gui.py
    goto done
)

echo [错误] 未找到 Python。
pause
exit /b 1

:done
echo.
echo 若成功，可执行文件在 dist\ 目录下。打包失败时可改用根目录的「启动程序.bat」双击运行。
pause
