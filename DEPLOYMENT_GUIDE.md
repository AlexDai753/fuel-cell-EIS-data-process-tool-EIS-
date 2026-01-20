# Streamlit Cloud 部署指南

## 🚀 快速部署到Streamlit Cloud

### 步骤1：准备GitHub仓库

#### 1.1 创建GitHub仓库（如果还没有）

```bash
# 初始化git（如果还没有）
git init

# 添加所有文件
git add .

# 提交
git commit -m "Initial commit: EIS Nyquist Toolkit"

# 添加远程仓库
git remote add origin https://github.com/yourusername/eis-nyquist-toolkit.git

# 推送到GitHub
git push -u origin main
```

#### 1.2 确保项目结构正确

```
eis-nyquist-toolkit/
├── streamlit_app.py       # ✅ 必需：主应用文件
├── requirements.txt        # ✅ 必需：依赖列表
├── README.md              # ✅ 推荐：项目说明
├── core/                  # ✅ 必需：核心模块
│   ├── __init__.py
│   ├── data_processor.py
│   ├── circuit_fitter.py
│   ├── fitting_visualizer.py
│   └── ...
└── config/                # 可选：配置文件
    └── config.yaml
```

**关键文件检查**：

1. **streamlit_app.py** - 必须在项目根目录
2. **requirements.txt** - 必须包含所有依赖
3. **core/** - 核心模块目录

---

### 步骤2：验证requirements.txt

确保`requirements.txt`包含以下内容：

```txt
streamlit>=1.28.0
pandas>=1.5.0
numpy>=1.21.0
plotly>=5.11.0
scipy>=1.9.0
lmfit>=1.0.3
pyyaml>=6.0
openpyxl>=3.0.10
tqdm>=4.64.0
```

---

### 步骤3：测试本地运行

在部署前，确保应用在本地可以运行：

```bash
# 安装依赖
pip install -r requirements.txt

# 运行应用
streamlit run streamlit_app.py
```

如果应用成功启动并在浏览器中打开，说明可以部署了。

---

### 步骤4：部署到Streamlit Cloud

#### 4.1 登录Streamlit Cloud

1. 访问 [share.streamlit.io](https://share.streamlit.io)
2. 点击"Sign in"（右上角）
3. 使用GitHub账号授权登录

#### 4.2 创建新应用

1. 点击"Your apps"或"New app"
2. 填写以下信息：

   | 字段 | 值 |
   |------|-----|
   | Repository | 选择您的GitHub仓库 |
   | Branch | `main` |
   | Main file path | `streamlit_app.py` |
   | App URL | 自动生成或自定义 |

3. 点击"Deploy"按钮

#### 4.3 等待部署

- Streamlit Cloud会自动：
  1. 克隆您的仓库
  2. 创建虚拟环境
  3. 安装requirements.txt中的依赖
  4. 启动Streamlit应用
  5. 分配公网URL

- 部署时间：2-5分钟（首次部署）

#### 4.4 访问应用

部署成功后，您会看到：
- 应用的公网URL：`https://your-app-name.streamlit.app`
- 管理面板（查看日志、重启等）

---

## 🔧 高级配置

### 环境变量（可选）

在Streamlit Cloud应用设置中添加：

```
# .streamlit/config.toml的替代方案
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_HEADLESS=true
STREAMLIT_LOGGER_LEVEL=info
```

### 自定义域名（可选）

在Streamlit Cloud应用设置中：
1. 进入"Settings" → "Advanced"
2. 添加自定义域名
3. 配置DNS指向Streamlit

### 主题配置（可选）

创建`.streamlit/config.toml`：

```toml
[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
font = "sans serif"

[server]
port = 8501
headless = true
enableCORS = false
enableXsrfProtection = false

[browser]
gatherUsageStats = false
serverAddress = "localhost"
serverPort = 8501
```

---

## 📊 监控和维护

### 查看应用日志

1. 访问Streamlit Cloud应用管理页面
2. 点击"Logs"标签
3. 查看实时日志和错误信息

### 重启应用

如果应用出现问题：
1. 进入应用管理页面
2. 点击"Settings"
3. 点击"Restart app"

### 更新应用

当您推送新代码到GitHub后：

1. **自动部署**（如果启用）
   - Streamlit Cloud会自动检测到新提交
   - 自动重新部署

2. **手动部署**
   - 进入应用管理页面
   - 点击"Deploy new branch"

---

## 🐛 故障排除

### 问题1：部署失败

**症状**：部署时显示错误

**可能原因**：
- requirements.txt格式错误
- requirements.txt中包含不存在的包
- 代码中有语法错误

**解决方案**：
1. 检查Streamlit Cloud日志
2. 确保requirements.txt格式正确
3. 本地测试：`pip install -r requirements.txt`

### 问题2：应用启动但报错

**症状**：应用启动后显示错误页面

**可能原因**：
- 模块导入路径错误
- 文件权限问题
- 依赖版本冲突

**解决方案**：
1. 查看"Logs"中的详细错误信息
2. 确保所有导入路径正确（使用相对导入）
3. 检查Python版本兼容性

### 问题3：应用很慢或超时

**症状**：应用加载缓慢或请求超时

**可能原因**：
- 内存不足（Streamlit Cloud免费版限制）
- CPU限制
- 数据处理太慢

**解决方案**：
1. 优化数据处理逻辑
2. 使用`@st.cache_data`缓存数据
3. 减少数据量
4. 升级到付费计划

### 问题4：中文显示乱码

**症状**：应用中的中文显示为问号或方框

**可能原因**：
- 字体不支持中文
- 编码问题

**解决方案**：
在streamlit_app.py中添加：
```python
import sys
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'
```

---

## 📈 性能优化

### 1. 使用缓存

```python
# 缓存数据加载
@st.cache_data
def load_data(file_path):
    return pd.read_csv(file_path)

# 缓存计算结果
@st.cache_data
def process_data(data, param1, param2):
    # 处理逻辑
    return result
```

### 2. 限制数据量

```python
# 限制上传文件大小
uploaded_file = st.file_uploader(
    "Upload CSV",
    type=['csv'],
    # 限制5MB
    max_size_in_bytes=5 * 1024 * 1024
)
```

### 3. 异步处理

对于耗时操作，显示进度条：

```python
import time

with st.spinner('Processing...'):
    # 耗时操作
    time.sleep(2)

st.success('Done!')
```

---

## 🔒 安全建议

### 1. 隐藏敏感信息

```python
# 不要硬编码密钥
# api_key = "sk-xxxxx"  # ❌ 错误

# 使用环境变量
import os
api_key = os.environ.get("API_KEY")  # ✅ 正确
```

### 2. 限制访问（可选）

```python
# 简单密码保护
password = st.text_input("Enter password", type="password")
if password != "your_password":
    st.stop()
```

### 3. 数据验证

```python
# 验证上传的文件
if uploaded_file is not None:
    # 检查文件大小
    if uploaded_file.size > 10 * 1024 * 1024:
        st.error("File too large")
        st.stop()

    # 检查文件类型
    if not uploaded_file.name.endswith('.csv'):
        st.error("Only CSV files allowed")
        st.stop()
```

---

## 📦 部署清单

部署前检查：

- [ ] streamlit_app.py在项目根目录
- [ ] requirements.txt格式正确
- [ ] 所有依赖都在requirements.txt中
- [ ] 本地测试通过（`streamlit run streamlit_app.py`）
- [ ] core/目录和所有模块文件已提交
- [ ] README.md已更新
- [ ] .gitignore已配置（排除venv、.pyc等）
- [ ] 代码中无硬编码的绝对路径
- [ ] 中文编码正确（UTF-8）

---

## 🎉 成功部署后的URL

部署成功后，您会得到类似这样的URL：

```
https://eis-nyquist-toolkit.streamlit.app
```

您可以：
- 分享给用户
- 添加到README.md
- 集成到网站

---

## 📞 获取帮助

如果部署遇到问题：

1. **查看日志**：Streamlit Cloud的Logs标签页
2. **GitHub Issues**：提交问题到项目仓库
3. **Streamlit文档**：[docs.streamlit.io](https://docs.streamlit.io)
4. **Streamlit社区**：[discuss.streamlit.io](https://discuss.streamlit.io)

---

**部署愉快！** 🚀
