#!/bin/bash
# ============================================================
# 🍍 菠萝成熟度检测系统 - 部署安装脚本
# 在目标机器上运行（Windows/Linux/macOS）
# ============================================================

set -e

echo "=========================================="
echo "🍍 菠萝成熟度检测系统 - 部署安装"
echo "=========================================="

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo "❌ 错误: 未找到 Python3"
    echo "   请先安装 Python 3.8+"
    echo "   下载: https://www.python.org/downloads/"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python 版本: $PYTHON_VERSION"

# 检查 pip
if ! command -v pip3 &> /dev/null; then
    if command -v pip &> /dev/null; then
        echo "✓ pip 已安装"
    else
        echo "❌ 错误: 未找到 pip"
        exit 1
    fi
else
    echo "✓ pip3 已安装"
fi

echo ""
echo "📦 安装 Python 依赖..."
echo "   这可能需要几分钟，请耐心等待..."
echo ""

# 安装 CPU 版 PyTorch（默认，无需 GPU）
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 安装其他依赖
pip3 install ultralytics opencv-python numpy Pillow matplotlib tqdm PyYAML
pip3 install flask werkzeug onnx onnxruntime pycocotools scikit-learn

echo ""
echo "✅ 依赖安装完成！"
echo ""
echo "接下来运行启动脚本:"
echo "   ./run.sh"
echo ""
echo "或直接启动 Web 系统:"
echo "   python3 pineapple_web_system.py"
echo ""
echo "然后访问: http://localhost:5000"
