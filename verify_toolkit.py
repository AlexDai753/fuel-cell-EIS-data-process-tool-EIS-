# -*- coding: utf-8 -*-
"""
EIS Nyquist工具包验证脚本
用于检查工具包的完整性和可用性
"""

import os
import sys
from pathlib import Path

def check_file_exists(filepath, description):
    """检查文件是否存在"""
    if os.path.exists(filepath):
        print(f"[OK] {description}: {filepath}")
        return True
    else:
        print(f"[FAIL] {description}: {filepath} - 文件缺失")
        return False

def main():
    """主验证函数"""
    print("=" * 60)
    print("EIS Nyquist工具包完整性验证")
    print("=" * 60)
    print()

    # 获取工具包根目录
    root_dir = Path(__file__).parent
    print(f"工具包路径: {root_dir}")
    print()

    all_ok = True

    # 1. 检查根目录文件
    print("[1] 检查根目录文件...")
    root_files = [
        ("README.md", "使用说明文档"),
        ("快速开始.md", "快速启动指南"),
        ("VERSION.md", "版本信息"),
        ("requirements.txt", "依赖清单"),
        ("run.py", "启动脚本"),
        ("启动工具.bat", "Windows批处理启动脚本"),
    ]

    for filename, desc in root_files:
        filepath = root_dir / filename
        if not check_file_exists(filepath, desc):
            all_ok = False
    print()

    # 2. 检查核心代码目录
    print("[2] 检查核心代码 (core/)...")
    core_dir = root_dir / "core"
    if not core_dir.exists():
        print(f"[FAIL] core/ 目录不存在")
        all_ok = False
    else:
        core_files = [
            ("__init__.py", "包初始化文件"),
            ("dashboard_app.py", "主应用程序"),
            ("data_processor.py", "数据处理器"),
            ("circuit_fitter.py", "电路拟合器"),
            ("fitting_visualizer.py", "可视化模块"),
            ("eis_optimizer.py", "优化器"),
            ("neural_fitter.py", "神经网络拟合器"),
        ]

        for filename, desc in core_files:
            filepath = core_dir / filename
            if not check_file_exists(filepath, desc):
                all_ok = False
    print()

    # 3. 检查配置文件目录
    print("[3] 检查配置文件 (config/)...")
    config_dir = root_dir / "config"
    if not config_dir.exists():
        print(f"[FAIL] config/ 目录不存在")
        all_ok = False
    else:
        config_file = config_dir / "config.yaml"
        if not check_file_exists(config_file, "主配置文件"):
            all_ok = False
    print()

    # 4. 检查示例数据目录
    print("[4] 检查示例数据 (example_data/)...")
    example_dir = root_dir / "example_data"
    if not example_dir.exists():
        print(f"[FAIL] example_data/ 目录不存在")
        all_ok = False
    else:
        sample_file = example_dir / "sample_eis_data.csv"
        if not check_file_exists(sample_file, "示例数据文件"):
            all_ok = False
    print()

    # 5. 检查文档目录
    print("[5] 检查文档 (docs/)...")
    docs_dir = root_dir / "docs"
    if not docs_dir.exists():
        print(f"[WARN] docs/ 目录不存在（可选）")
    else:
        doc_files = [
            ("安装与部署指南.md", "安装部署文档"),
            ("发布清单.md", "发布清单"),
        ]
        for filename, desc in doc_files:
            filepath = docs_dir / filename
            check_file_exists(filepath, desc)
    print()

    # 6. 检查Python版本
    print("[6] 检查Python环境...")
    print(f"Python版本: {sys.version}")
    if sys.version_info < (3, 8):
        print("[FAIL] Python版本过低，需要3.8或更高版本")
        all_ok = False
    else:
        print("[OK] Python版本符合要求")
    print()

    # 7. 检查依赖
    print("[7] 检查依赖包...")
    required_packages = [
        "streamlit",
        "pandas",
        "numpy",
        "plotly",
        "openpyxl",
        "scipy",
        "lmfit",
        "yaml",
    ]

    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"[OK] {package}")
        except ImportError:
            print(f"[FAIL] {package} - 未安装")
            missing_packages.append(package)
            all_ok = False

    if missing_packages:
        print()
        print("[WARN] 缺少依赖包，请运行以下命令安装：")
        print("   pip install -r requirements.txt")
    print()

    # 8. 总结
    print("=" * 60)
    if all_ok and not missing_packages:
        print("[SUCCESS] 验证通过！工具包完整且可用")
        print()
        print("下一步：")
        print("  Windows用户：双击 '启动工具.bat' 启动工具")
        print("  其他系统：运行 'python run.py' 启动工具")
    elif all_ok:
        print("[WARN] 文件完整，但缺少依赖包")
        print()
        print("请先安装依赖：")
        print("  pip install -r requirements.txt")
    else:
        print("[FAIL] 验证失败！工具包文件不完整")
        print()
        print("请检查缺失的文件并重新获取完整工具包")

    print("=" * 60)

    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
