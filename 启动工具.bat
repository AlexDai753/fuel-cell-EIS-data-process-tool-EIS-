@echo off
chcp 65001 > nul
echo.
echo ========================================
echo    EIS Nyquist图分析工具
echo ========================================
echo.
echo 正在启动工具...
echo.

REM 检查Python是否安装
python --version > nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到Python，请先安装Python 3.8或更高版本
    echo 下载地址: https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

echo [提示] Python版本检查通过
echo.

REM 检查是否首次运行
if not exist "venv\" (
    echo [提示] 首次运行，正在配置环境...
    echo.

    REM 创建虚拟环境
    echo [1/3] 创建虚拟环境...
    python -m venv venv
    if errorlevel 1 (
        echo [错误] 虚拟环境创建失败
        pause
        exit /b 1
    )

    REM 激活虚拟环境并安装依赖
    echo [2/3] 安装依赖包...
    call venv\Scripts\activate.bat
    pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [错误] 依赖安装失败
        pause
        exit /b 1
    )

    echo [3/3] 环境配置完成！
    echo.
) else (
    echo [提示] 使用已配置的虚拟环境
    echo.
)

REM 激活虚拟环境
call venv\Scripts\activate.bat

REM 启动Streamlit应用
echo [提示] 正在启动Web界面...
echo [提示] 浏览器会自动打开，请勿关闭命令行窗口
echo.
echo ========================================
echo   工具使用说明：
echo   1. 上传CSV数据文件
echo   2. 配置列名映射（如需要）
echo   3. 检测平台
echo   4. 查看Nyquist图和拟合结果
echo ========================================
echo.

REM 启动应用
streamlit run core/dashboard_app.py --server.port 8503

pause
