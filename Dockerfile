# ============================================================
# Dockerfile - 电子病历结构化与临床辅助决策 Agent 系统
# ============================================================

# 阶段1: 基础镜像
FROM python:3.10-slim AS base

# 设置环境变量
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    # 图像处理
    libgl1-mesa-glx \
    libglib2.0-0 \
    # PDF 处理
    poppler-utils \
    # 网络工具
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 阶段2: 安装 Python 依赖
FROM base AS dependencies

COPY requirements.txt .
RUN pip install --break-system-packages -r requirements.txt

# 阶段3: 最终镜像
FROM dependencies AS final

# 复制项目代码
COPY . .

# 创建必要目录
RUN mkdir -p /app/data/uploads \
    /app/data/chroma_db \
    /app/data/guides \
    /app/logs \
    /app/models

# 暴露端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# 启动命令
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
