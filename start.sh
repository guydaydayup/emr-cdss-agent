# ============================================================
# 启动脚本
# ============================================================

#!/bin/bash
set -e

echo "============================================================"
echo "  电子病历结构化与临床辅助决策 Agent 系统"
echo "============================================================"

# 检查 .env 文件
if [ ! -f .env ]; then
    echo "[INFO] 未找到 .env 文件，从 .env.example 复制..."
    cp .env.example .env
    echo "[WARN] 请编辑 .env 文件，配置 LLM API 地址和密钥"
fi

# 创建必要目录
mkdir -p data/uploads data/chroma_db data/guides logs models

# 检查 Python 版本
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "[INFO] Python 版本: $python_version"

# 安装依赖
echo "[INFO] 正在安装 Python 依赖..."
pip install --break-system-packages -r requirements.txt

echo ""
echo "============================================================"
echo "  启动服务..."
echo "============================================================"
echo ""

# 启动服务
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
