# 🍍 菠萝成熟度检测系统 - 本地迁移部署指南

## 📦 包内容

```
pineapple_detection_package/
├── weights/                     # 训练好的模型权重
│   └── pineapple_best.pt         # YOLOv8 菠萝检测模型 (~18MB)
├── static/                      # 静态资源（上传/输出目录）
├── templates/                   # Web 页面模板
├── pineapple_web_system.py      # 主程序（Web 系统）
├── requirements.txt             # Python 依赖
├── install.sh                   # 一键安装脚本（Linux/macOS）
├── run.sh                       # 启动脚本
└── MIGRATION_GUIDE.md           # 本文档
```

---

## 🖥️ 系统要求

| 项目 | 最低配置 | 推荐配置 |
|------|---------|---------|
| CPU | Intel i5 / AMD R5 | Intel i7 / AMD R5+ |
| 内存 | 8 GB | 16 GB+ |
| 显卡 | 无（CPU 可跑） | NVIDIA RTX 3050+ |
| 显存 | — | 4 GB+（GPU 推理用） |
| 系统 | Windows 10+ / Ubuntu 18+ / macOS 12+ |  |
| Python | 3.8+ | 3.10 / 3.11 |

> ⚠️ **RTX 3050 用户**：建议安装 GPU 版 PyTorch 以提升推理速度（比 CPU 快 5-10x）。

---

## 🚀 快速开始

### 方式一：一键安装（Linux / macOS / WSL）

```bash
# 1. 解压包
unzip pineapple_detection_package.zip
cd pineapple_detection_package

# 2. 运行安装脚本（自动安装所有依赖）
chmod +x install.sh
./install.sh

# 3. 启动 Web 系统
chmod +x run.sh
./run.sh
```

### 方式二：手动安装（Windows 推荐）

```bash
# 1. 解压包，进入目录
cd pineapple_detection_package

# 2. 创建虚拟环境（推荐）
python -m venv venv
.\venv\Scripts\activate      # Windows
source venv/bin/activate     # Linux/macOS

# 3. 安装依赖
pip install -r requirements.txt

# 4. 启动
python pineapple_web_system.py
```

### 方式三：GPU 加速（RTX 3050 等 NVIDIA 显卡）

```bash
# 安装 GPU 版 PyTorch（先卸载 CPU 版本）
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
# 或 cu121（根据你的 CUDA 版本选择）
```

---

## 🌐 使用 Web 系统

启动后访问：**http://localhost:5000**

### 主要功能

| 页面 | 功能 |
|------|------|
| `/` | 首页，图片上传检测 |
| `/upload?mode=video` | 视频上传检测 |
| `/history` | 检测记录历史 |
| `/stats` | 统计数据 |

### 视频检测流程

1. 进入 `http://localhost:5000/upload?mode=video`
2. 上传 MP4/AVI 视频文件
3. 设置检测参数（置信度阈值、采样间隔）
4. 点击检测，等待处理完成
5. 下载带标注框的输出视频

---

## 🔧 配置说明

打开 `pineapple_web_system.py`，找到 `CONFIG` 和 `DETECTOR_CONFIG` 部分：

```python
CONFIG = {
    'SECRET_KEY': 'pineapple_thesis_2024_secret_key',  # 可改为你自己的密钥
    'DATABASE': 'pineapple_system.db',
    'upload_folder': 'static/uploads',      # 上传文件目录
    'output_folder': 'static/results',     # 输出视频目录
    'max_video_size': 100 * 1024 * 1024,   # 最大视频 100MB，可调整
}

DETECTOR_CONFIG = {
    'model_path': 'weights/pineapple_best.pt',   # 模型路径
    'img_size': 640,                            # 推理图片大小
    'conf_threshold': 0.25,                     # 置信度阈值
    'nms_threshold': 0.45,                      # NMS 阈值
    'classes': ['Un_Ripe', 'Semi_Ripe', 'Ripe'],
}
```

---

## 📁 目录结构

```
pineapple_detection_package/
├── weights/
│   └── pineapple_best.pt       # 训练好的 YOLOv8 模型
├── static/
│   ├── uploads/               # 用户上传的视频（检测完可清理）
│   ├── results/               # 带标注的输出视频
│   └── thumbnails/            # 缩略图
├── templates/                 # Flask 模板
├── pineapple_web_system.py    # 主程序
├── requirements.txt
├── install.sh
├── run.sh
└── MIGRATION_GUIDE.md
```

---

## ❓ 常见问题

### Q1: 启动报错 `ModuleNotFoundError`
```bash
# 重新安装依赖
pip install -r requirements.txt
```

### Q2: 视频检测很慢
- 减小 `sample_interval`（如从 10 改为 5）
- 或安装 GPU 版 PyTorch（见上方 GPU 加速说明）

### Q3: 找不到模型文件
确认 `DETECTOR_CONFIG['model_path']` 路径正确，模型文件应在 `weights/pineapple_best.pt`

### Q4: 上传视频报错 `不支持的视频格式`
确保视频格式为 MP4 或 AVI，暂不支持其他格式

### Q5: Windows 上 `chmod` 命令报错
跳过 `chmod +x` 步骤，直接用 `python install.sh` 运行

---

## 📝 其他事项

- **数据库**：`pineapple_system.db` 会自动创建，记录检测历史
- **清理空间**：定期清理 `static/uploads` 和 `static/results` 目录
- **默认端口 5000**：如需更改，修改 `pineapple_web_system.py` 末尾的 `app.run(port=5000)`

---

如有其他问题，请联系开发者。
