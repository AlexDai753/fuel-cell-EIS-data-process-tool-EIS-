# EIS Nyquist Toolkit

<div align="center">

![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

**专业的EIS（电化学阻抗谱）Nyquist图分析工具**

[在线试用](#) • [功能特性](#功能特性) • [使用方法](#使用方法) • [部署指南](#部署指南)

</div>

---

## 📖 项目简介

EIS Nyquist Toolkit是一个基于Streamlit的在线工具，用于分析燃料电池电化学阻抗谱数据。提供自动平台检测、Nyquist图绘制和等效电路拟合等功能。

### ✨ 功能特性

- 📊 **自动平台检测** - 智能识别频率数据中的稳定平台
- 📈 **Nyquist图绘制** - 支持原始数据和平台平均数据两种模式
- 🔧 **等效电路拟合** - 基于Randles电路模型的参数提取
- 🎯 **多工况支持** - 支持温度、湿度、压力等工况条件的数据分析
- 🔗 **智能列名映射** - 自动适配不同格式的CSV数据文件
- 📥 **数据导出** - 支持Excel格式导出，完美支持中文

---

## 🚀 在线试用

点击下方按钮立即在浏览器中使用（无需安装）：

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app/)

---

## 📦 本地安装

### 方法一：使用Python（推荐）

```bash
# 克隆仓库
git clone https://github.com/yourusername/eis-nyquist-toolkit.git
cd eis-nyquist-toolkit

# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 运行应用
streamlit run streamlit_app.py
```

### 方法二：使用Docker

```bash
# 构建镜像
docker build -t eis-nyquist-toolkit .

# 运行容器
docker run -p 8501:8501 eis-nyquist-toolkit
```

---

## 📋 数据文件格式

### CSV文件基本要求

您的CSV文件必须包含以下列（列名可以不同，工具会自动映射）：

| 标准列名 | 说明 | 示例列名 |
|---------|------|---------|
| 电流 | 燃料电池工作电流 | DCF输入电流, Current, I |
| 阻抗实部 | EIS阻抗的实部 | EIS阻抗实部, Z', Z_real |
| 阻抗虚部 | EIS阻抗的虚部 | EIS阻抗虚部, Z", Z_imag |
| 频率 | EIS测试频率 | EIS频率反馈, Frequency, f |

### 数据示例

```csv
DCF输入电流,EIS阻抗实部,EIS阻抗虚部,EIS频率反馈
1.0,0.1234,0.0567,1000.0
1.0,0.1235,0.0568,1000.5
1.0,0.1236,0.0569,1001.0
...
```

---

## 🎯 使用方法

### 1️⃣ 上传数据

点击"上传CSV文件"按钮，选择您的EIS数据文件（.csv格式）

### 2️⃣ 映系列名

如果您的CSV列名与标准名称不同，手动选择每列对应的含义

### 3️⃣ 配置参数

在侧边栏调整检测参数：
- **平台内最大波动**: 默认 5.0 Hz
- **最小平台长度**: 默认 100 个数据点
- **平台间下降阈值**: 默认 5.0 Hz

### 4️⃣ 检测平台

点击"加载数据"按钮，自动检测平台并显示结果

### 5️⃣ 查看结果

- **Nyquist图**: 交互式图表，支持缩放和导出
- **平台详情**: 查看每个平台的统计信息
- **拟合结果**: 等效电路参数和拟合质量指标

---

## 🔧 部署到Streamlit Cloud

### 部署步骤

1. **Fork本项目**
   - 访问 [GitHub仓库](https://github.com/yourusername/eis-nyquist-toolkit)
   - 点击右上角"Fork"按钮

2. **登录Streamlit Cloud**
   - 访问 [share.streamlit.io](https://share.streamlit.io)
   - 使用GitHub账号登录

3. **创建新应用**
   - 点击"New app"
   - 选择您fork的仓库
   - 主文件：`streamlit_app.py`
   - 点击"Deploy"

4. **等待部署**
   - Streamlit会自动安装依赖并启动应用
   - 通常需要2-3分钟

### 环境变量（可选）

在Streamlit Cloud设置中添加以下环境变量：

```
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_HEADLESS=true
```

---

## 🛠️ 开发指南

### 项目结构

```
eis-nyquist-toolkit/
├── streamlit_app.py       # 主应用入口
├── requirements.txt        # Python依赖
├── README.md              # 项目说明
├── core/                  # 核心模块
│   ├── __init__.py
│   ├── data_processor.py  # 数据处理
│   ├── circuit_fitter.py  # 电路拟合
│   ├── fitting_visualizer.py  # 可视化
│   └── dashboard_app.py   # 仪表盘
├── config/                # 配置文件
│   └── config.yaml
└── example_data/          # 示例数据
    └── sample_eis_data.csv
```

### 本地开发

```bash
# 安装开发依赖
pip install -r requirements.txt

# 运行开发服务器
streamlit run streamlit_app.py --server.port 8501 --server.developmentMode true

# 运行测试
python -m pytest tests/
```

---

## 📚 技术栈

- **前端框架**: Streamlit 1.28+
- **数据处理**: Pandas, NumPy
- **可视化**: Plotly
- **科学计算**: SciPy, lmfit
- **配置管理**: PyYAML

---

## 🤝 贡献指南

欢迎贡献！请遵循以下步骤：

1. Fork本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

---

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

---

## 👥 作者

**Alex Dai**

- GitHub: [@yourusername](https://github.com/yourusername)
- 项目链接: [https://github.com/yourusername/eis-nyquist-toolkit](https://github.com/yourusername/eis-nyquist-toolkit)

---

## 🙏 致谢

- Streamlit团队提供优秀的框架
- lmfit项目提供强大的拟合功能
- Plotly团队提供交互式可视化工具

---

## 📞 支持

如果您遇到问题或有建议：

1. 查看[文档](docs/)
2. 提交[Issue](https://github.com/yourusername/eis-nyquist-toolkit/issues)
3. 加入讨论区

---

<div align="center">

**如果这个项目对您有帮助，请给一个⭐️**

Made with ❤️ by Alex Dai

</div>
