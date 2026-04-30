# 电子病历结构化与临床辅助决策 Agent 系统 - 部署说明

## 一、系统概述

本系统是一个面向基层医院的电子病历结构化与临床辅助决策 Agent 系统，采用多 Agent 协作 + 医学知识长链推理机制，包含以下 6 个核心 Agent：

| Agent | 功能 |
|-------|------|
| OCR 识别 Agent | 高精度识别手写病历、检查报告和影像报告 |
| 实体提取 Agent | 提取患者基本信息、主诉、现病史等医学实体 |
| 病历结构化 Agent | 按照国家电子病历规范自动生成结构化病历 |
| 指南匹配 Agent | 基于 RAG 检索最新的临床指南和专家共识 |
| 辅助诊断 Agent | 通过长链推理进行鉴别诊断 |
| 治疗建议 Agent | 推荐个性化治疗方案和用药建议 |

## 二、技术栈

- **后端框架**: Python 3.10+ / FastAPI
- **LLM 框架**: LangChain + LangGraph
- **OCR 引擎**: PaddleOCR
- **向量数据库**: ChromaDB
- **Embedding 模型**: BAAI/bge-large-zh-v1.5
- **容器化**: Docker + Docker Compose

## 三、环境要求

### 3.1 硬件要求

| 配置项 | 最低要求 | 推荐配置 |
|--------|----------|----------|
| CPU | 4 核 | 8 核+ |
| 内存 | 8 GB | 16 GB+ |
| 磁盘 | 50 GB | 100 GB+（含模型文件） |
| GPU | 可选 | NVIDIA GPU（推荐，用于 OCR 和 Embedding 加速） |

### 3.2 软件要求

- 操作系统: Linux (Ubuntu 20.04+) / Windows 10+ / macOS
- Python: 3.10+
- Docker: 20.10+（使用 Docker 部署时）
- Docker Compose: 2.0+（使用 Docker 部署时）

### 3.3 LLM 服务

系统需要连接一个 OpenAI 兼容的 LLM API 服务，支持以下选项：
- OpenAI GPT-4 / GPT-4o
- Azure OpenAI
- 本地部署的 LLM（如 vLLM、Ollama、Xinference 等）

## 四、安装部署

### 方式一：Docker 部署（推荐）

```bash
# 1. 克隆项目
cd emr-cdss-agent

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env 文件，配置 LLM API 地址和密钥
vim .env

# 3. 构建并启动
docker-compose up -d --build

# 4. 查看日志
docker-compose logs -f

# 5. 验证服务
curl http://localhost:8000/health
```

### 方式二：本地部署

```bash
# 1. 进入项目目录
cd emr-cdss-agent

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env 文件
vim .env

# 3. 创建虚拟环境（推荐）
python3 -m venv venv
source venv/bin/activate  # Linux/macOS
# 或 venv\Scripts\activate  # Windows

# 4. 安装依赖
pip install -r requirements.txt

# 5. 索引临床指南（可选）
python scripts/index_guides.py ./data/guides

# 6. 启动服务
bash start.sh
# 或直接运行
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## 五、配置说明

### 5.1 环境变量（.env）

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| LLM_API_BASE | LLM API 地址 | http://localhost:8001/v1 |
| LLM_API_KEY | LLM API 密钥 | sk-your-api-key-here |
| LLM_MODEL_NAME | 模型名称 | gpt-4o |
| LLM_TEMPERATURE | 生成温度 | 0.1 |
| EMBEDDING_MODEL_NAME | Embedding 模型 | BAAI/bge-large-zh-v1.5 |
| EMBEDDING_DEVICE | 运行设备 | cpu |
| OCR_USE_GPU | OCR 是否使用 GPU | false |
| CHROMA_PERSIST_DIR | 向量数据库存储路径 | ./data/chroma_db |
| SERVER_HOST | 服务监听地址 | 0.0.0.0 |
| SERVER_PORT | 服务端口 | 8000 |

### 5.2 LLM 服务配置示例

**使用 OpenAI:**
```
LLM_API_BASE=https://api.openai.com/v1
LLM_API_KEY=sk-xxx
LLM_MODEL_NAME=gpt-4o
```

**使用本地 vLLM 部署:**
```
LLM_API_BASE=http://localhost:8001/v1
LLM_API_KEY=token-abc123
LLM_MODEL_NAME=Qwen2.5-72B-Instruct
```

**使用 Ollama:**
```
LLM_API_BASE=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL_NAME=qwen2.5:72b
```

## 六、API 接口

服务启动后，访问 `http://localhost:8000/docs` 查看完整的 Swagger API 文档。

### 6.1 健康检查
```
GET /health
```

### 6.2 文本病历处理
```
POST /api/v1/process/text
Content-Type: application/json

{
  "text": "病历文本内容...",
  "enable_diagnosis": true,
  "enable_treatment": true,
  "enable_guideline": true
}
```

### 6.3 图片病历处理
```
POST /api/v1/process/image
Content-Type: multipart/form-data

files: [图片文件]
enable_diagnosis: true
enable_treatment: true
enable_guideline: true
```

### 6.4 完整处理（文本+图片）
```
POST /api/v1/process/full
Content-Type: multipart/form-data

files: [图片文件]（可选）
text: "补充文本"（可选）
```

### 6.5 WebSocket 实时处理
```
WS /api/v1/ws/process

发送: {"type": "process", "text": "病历文本"}
接收: {"type": "progress", "step": "ocr", "status": "running"}
接收: {"type": "result", "data": {...}}
```

## 七、临床指南管理

### 7.1 指南文档格式

将指南文档放入 `data/guides/` 目录，支持以下格式：

**JSON 格式:**
```json
[
  {
    "title": "指南标题",
    "source": "发布机构",
    "publish_year": "2024",
    "summary": "摘要",
    "key_recommendations": ["推荐1", "推荐2"],
    "content": "完整内容"
  }
]
```

**TXT 格式:**
直接放入纯文本文件即可。

### 7.2 索引指南

```bash
# 索引默认目录
python scripts/index_guides.py

# 索引指定目录
python scripts/index_guides.py /path/to/guides

# 清空重建索引
python scripts/index_guides.py ./data/guides --clear
```

## 八、项目结构

```
emr-cdss-agent/
├── main.py                    # FastAPI 应用入口
├── requirements.txt           # Python 依赖
├── Dockerfile                 # Docker 镜像配置
├── docker-compose.yml         # Docker Compose 配置
├── .env.example               # 环境变量模板
├── start.sh                   # 启动脚本
├── core/
│   ├── __init__.py
│   └── config.py              # 全局配置
├── models/
│   ├── __init__.py
│   └── schemas.py             # 数据模型定义
├── agents/
│   ├── __init__.py
│   ├── base.py                # Agent 基类
│   ├── ocr_agent.py           # OCR 识别 Agent
│   ├── entity_extraction_agent.py  # 实体提取 Agent
│   ├── emr_structuring_agent.py    # 病历结构化 Agent
│   ├── guideline_matching_agent.py # 指南匹配 Agent
│   ├── diagnosis_agent.py     # 辅助诊断 Agent
│   └── treatment_agent.py     # 治疗建议 Agent
├── services/
│   ├── __init__.py
│   └── orchestrator.py        # Agent 编排器
├── api/
│   └── __init__.py
├── utils/
│   └── __init__.py
├── data/
│   ├── guides/                # 临床指南文档
│   │   └── sample_guidelines.json
│   ├── uploads/               # 上传文件
│   └── chroma_db/             # 向量数据库
├── scripts/
│   ├── __init__.py
│   └── index_guides.py        # 指南索引脚本
├── tests/
│   ├── __init__.py
│   ├── test_api.py            # API 测试
│   └── test_demo.py           # 演示脚本
└── logs/                      # 日志目录
```

## 九、常见问题

### Q1: PaddleOCR 安装失败？
```bash
# 方案1: 使用 pip 安装
pip install paddlepaddle paddleocr

# 方案2: 如需 GPU 支持
pip install paddlepaddle-gpu paddleocr

# 方案3: 使用 conda
conda install paddlepaddle paddleocr -c paddle
```

### Q2: Embedding 模型下载慢？
```bash
# 设置 HuggingFace 镜像
export HF_ENDPOINT=https://hf-mirror.com

# 或提前下载模型到本地
# 修改 .env: EMBEDDING_MODEL_NAME=/path/to/local/model
```

### Q3: LLM 连接超时？
- 检查 LLM_API_BASE 和 LLM_API_KEY 配置是否正确
- 确认 LLM 服务正在运行
- 检查网络连接和防火墙设置

### Q4: 内存不足？
- 减少 SERVER_WORKERS 数量
- 使用更小的 Embedding 模型（如 BAAI/bge-base-zh-v1.5）
- 禁用 GPU（设置 OCR_USE_GPU=false）

## 十、安全注意事项

1. **API 密钥安全**: 不要将 .env 文件提交到版本控制
2. **数据隐私**: 病历数据包含敏感信息，请确保传输加密和存储安全
3. **访问控制**: 生产环境建议添加 API 认证中间件
4. **日志脱敏**: 确保日志中不包含患者敏感信息
5. **辅助诊断免责**: 系统输出仅供参考，最终诊断和治疗决策由执业医师负责
