# -*- coding: utf-8 -*-
"""
EIS Nyquist图分析工具 - 主启动脚本
"""

import sys
import subprocess
import os
from pathlib import Path

def main():
    """主函数"""
    print("=" * 50)
    print("EIS Nyquist图分析工具")
    print("=" * 50)
    print()

    # 检查Python版本
    if sys.version_info < (3, 8):
        print("[错误] 需要Python 3.8或更高版本")
        print(f"当前版本: Python {sys.version}")
        input("按回车键退出...")
        sys.exit(1)

    print(f"[提示] Python版本: {sys.version.split()[0]}")

    # 检查虚拟环境
    venv_path = Path("venv")
    if not venv_path.exists():
        print("[提示] 首次运行，正在配置环境...")
        print()

        # 创建虚拟环境
        print("[1/2] 创建虚拟环境...")
        try:
            subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
        except subprocess.CalledProcessError:
            print("[错误] 虚拟环境创建失败")
            input("按回车键退出...")
            sys.exit(1)

        # 安装依赖
        print("[2/2] 安装依赖包...")
        try:
            pip_path = venv_path / "Scripts" / "pip.exe"
            subprocess.run([
                str(pip_path),
                "install",
                "-r", "requirements.txt",
                "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"
            ], check=True)
        except subprocess.CalledProcessError:
            print("[错误] 依赖安装失败")
            input("按回车键退出...")
            sys.exit(1)

        print("[提示] 环境配置完成！")
        print()

    # 添加core目录到Python路径
    core_dir = Path(__file__).parent / "core"
    sys.path.insert(0, str(core_dir))

    # 启动Streamlit应用
    print("[提示] 正在启动Web界面...")
    print("[提示] 浏览器会自动打开工具界面")
    print()

    os.chdir(core_dir)
    os.system("streamlit run dashboard_app.py --server.port 8503")

if __name__ == "__main__":
    main()
