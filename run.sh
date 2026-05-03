#!/bin/bash
# ============================================================
# 🍍 菠萝成熟度检测系统 - 启动脚本
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 颜色
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}🍍 菠萝成熟度检测系统${NC}"
echo "================================================"

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ 错误: 未找到 Python3${NC}"
    echo "   请先安装 Python 3.8+"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo -e "${GREEN}✓${NC} Python 版本: $PYTHON_VERSION"

# 检查模型
if [ ! -f "weights/pineapple_best.pt" ]; then
    echo -e "${YELLOW}⚠️  未找到模型 weights/pineapple_best.pt${NC}"
    echo "   请确认模型文件存在"
fi

echo ""
echo "启动模式:"
echo ""
echo "  1) 🌐 启动 Web 界面（默认）"
echo "  2) 🎥 检测本地上传的视频"
echo ""
read -p "请选择 (1-2, 默认 1): " choice
choice=${choice:-1}

case $choice in
    1)
        echo ""
        echo -e "${GREEN}启动 Web 界面...${NC}"
        echo -e "${GREEN}🌐${NC} 访问地址: http://localhost:5000"
        echo ""
        echo -e "按 ${RED}Ctrl+C${NC} 停止服务"
        echo ""
        python3 pineapple_web_system.py
        ;;
    2)
        echo ""
        read -p "输入视频路径: " video_path
        if [ -f "$video_path" ]; then
            echo -e "${GREEN}检测视频: $video_path${NC}"
            python3 -c "
from ultralytics import YOLO
import cv2

model = YOLO('weights/pineapple_best.pt')
cap = cv2.VideoCapture('$video_path')
fps = int(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter('output_detected.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1
    results = model(frame, conf=0.25, verbose=False)
    annotated = results[0].plot()
    cv2.putText(annotated, f'Frame {frame_idx}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    out.write(annotated)
    if frame_idx % 30 == 0:
        print(f'已处理 {frame_idx} 帧...')

cap.release()
out.release()
print(f'完成！结果已保存: output_detected.mp4')
"
        else
            echo -e "${RED}❌ 文件不存在: $video_path${NC}"
        fi
        ;;
    *)
        echo -e "${RED}❌ 无效选项${NC}"
        exit 1
        ;;
esac
