# ============================================================
# FastAPI 应用 - 主入口
# ============================================================
"""
电子病历结构化与临床辅助决策 Agent 系统 API。
"""

from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field

from core.config import get_settings
from models.schemas import AgentState, StructuredEMR
from services.orchestrator import AgentOrchestrator, PipelineStep


# ============================================================
# 请求/响应模型
# ============================================================

class TextProcessRequest(BaseModel):
    """文本处理请求"""
    text: str = Field(..., description="病历文本内容", min_length=1)
    enable_diagnosis: bool = Field(default=True, description="是否启用辅助诊断")
    enable_treatment: bool = Field(default=True, description="是否启用治疗建议")
    enable_guideline: bool = Field(default=True, description="是否启用指南匹配")


class PipelineResponse(BaseModel):
    """流水线处理响应"""
    task_id: str = Field(..., description="任务ID")
    status: str = Field(..., description="状态（success/partial/failed）")
    emr: Optional[StructuredEMR] = Field(None, description="结构化病历")
    error: Optional[str] = Field(None, description="错误信息")
    elapsed_time: float = Field(..., description="总耗时（秒）")


class PipelineInfoResponse(BaseModel):
    """流水线信息响应"""
    steps: list[dict] = Field(..., description="流水线步骤列表")
    total_steps: int = Field(..., description="总步骤数")


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = "healthy"
    version: str = "1.0.0"
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


# ============================================================
# 应用生命周期
# ============================================================

# 全局编排器实例
orchestrator: Optional[AgentOrchestrator] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global orchestrator

    # 启动
    logger.info("=" * 60)
    logger.info("电子病历结构化与临床辅助决策 Agent 系统启动中...")
    logger.info("=" * 60)

    settings = get_settings()

    # 初始化编排器
    orchestrator = AgentOrchestrator()

    # 确保上传目录存在
    os.makedirs(settings.upload.upload_dir, exist_ok=True)
    os.makedirs("./data/chroma_db", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)

    # 尝试索引指南
    guidelines_dir = Path("./data/guides")
    if guidelines_dir.exists() and any(guidelines_dir.iterdir()):
        logger.info("正在索引临床指南...")
        orchestrator.index_guidelines(str(guidelines_dir))
    else:
        logger.info("未找到临床指南文档，跳过索引。请将指南文档放入 ./data/guides/ 目录")

    logger.info(f"服务启动完成，监听 {settings.server.host}:{settings.server.port}")
    logger.info(f"API 前缀: {settings.server.api_prefix}")
    logger.info("=" * 60)

    yield

    # 关闭
    logger.info("服务正在关闭...")
    orchestrator = None


# ============================================================
# FastAPI 应用
# ============================================================

settings = get_settings()

app = FastAPI(
    title="电子病历结构化与临床辅助决策 Agent 系统",
    description="""
    面向基层医院的电子病历结构化与临床辅助决策系统。

    ## 功能特性

    - **OCR 识别**: 高精度识别手写病历、检查报告和影像报告
    - **实体提取**: 智能提取患者信息、主诉、现病史等医学实体
    - **病历结构化**: 按照国家电子病历规范自动生成结构化病历
    - **指南匹配**: 基于RAG检索最新的临床指南和专家共识
    - **辅助诊断**: 通过长链推理进行鉴别诊断
    - **治疗建议**: 推荐个性化治疗方案和用药建议

    ## 技术架构

    多 Agent 协作 + 医学知识长链推理机制
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# API 路由
# ============================================================

@app.get("/health", response_model=HealthResponse, tags=["系统"])
async def health_check():
    """健康检查"""
    return HealthResponse()


@app.get(f"{settings.server.api_prefix}/pipeline/info", response_model=PipelineInfoResponse, tags=["流水线"])
async def get_pipeline_info():
    """获取流水线信息"""
    info = orchestrator.get_pipeline_info()
    return PipelineInfoResponse(**info)


@app.post(f"{settings.server.api_prefix}/process/text", response_model=PipelineResponse, tags=["处理"])
async def process_text(request: TextProcessRequest):
    """
    处理文本病历。

    接收纯文本病历，执行完整的 Agent 流水线。
    """
    import time

    task_id = f"TASK-{uuid.uuid4().hex[:12]}"
    start_time = time.time()

    logger.info(f"[{task_id}] 收到文本处理请求，文本长度: {len(request.text)}")

    # 构建初始状态
    state = AgentState(raw_text=request.text)

    # 确定执行步骤
    steps = [
        PipelineStep.ENTITY_EXTRACTION,
        PipelineStep.EMR_STRUCTURING,
    ]
    if request.enable_guideline:
        steps.append(PipelineStep.GUIDELINE_MATCHING)
    if request.enable_diagnosis:
        steps.append(PipelineStep.DIAGNOSIS)
    if request.enable_treatment:
        steps.append(PipelineStep.TREATMENT)

    try:
        state = await orchestrator.run_partial_pipeline(state, steps)
        elapsed = time.time() - start_time

        status = "success" if not state.error else "partial"
        return PipelineResponse(
            task_id=task_id,
            status=status,
            emr=state.structured_emr,
            error=state.error,
            elapsed_time=round(elapsed, 2),
        )

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"[{task_id}] 处理失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(f"{settings.server.api_prefix}/process/image", response_model=PipelineResponse, tags=["处理"])
async def process_image(
    files: list[UploadFile] = File(..., description="病历图片文件（支持 jpg/png/bmp/tiff/pdf）"),
    enable_diagnosis: bool = True,
    enable_treatment: bool = True,
    enable_guideline: bool = True,
):
    """
    处理图片病历。

    上传病历图片或PDF文件，执行 OCR + 完整 Agent 流水线。
    """
    import time

    task_id = f"TASK-{uuid.uuid4().hex[:12]}"
    start_time = time.time()

    logger.info(f"[{task_id}] 收到图片处理请求，文件数: {len(files)}")

    # 保存上传文件
    upload_dir = settings.upload.upload_dir
    saved_paths = []

    try:
        for file in files:
            # 验证文件类型
            file_ext = Path(file.filename).suffix.lower()
            if file_ext not in settings.upload.allowed_extensions:
                raise HTTPException(
                    status_code=400,
                    detail=f"不支持的文件类型: {file_ext}",
                )

            # 保存文件
            file_path = os.path.join(upload_dir, f"{task_id}_{file.filename}")
            content = await file.read()
            with open(file_path, "wb") as f:
                f.write(content)
            saved_paths.append(file_path)

        # 构建初始状态
        state = AgentState(image_paths=saved_paths)

        # 确定执行步骤
        steps = [
            PipelineStep.OCR,
            PipelineStep.ENTITY_EXTRACTION,
            PipelineStep.EMR_STRUCTURING,
        ]
        if enable_guideline:
            steps.append(PipelineStep.GUIDELINE_MATCHING)
        if enable_diagnosis:
            steps.append(PipelineStep.DIAGNOSIS)
        if enable_treatment:
            steps.append(PipelineStep.TREATMENT)

        state = await orchestrator.run_partial_pipeline(state, steps)
        elapsed = time.time() - start_time

        status = "success" if not state.error else "partial"
        return PipelineResponse(
            task_id=task_id,
            status=status,
            emr=state.structured_emr,
            error=state.error,
            elapsed_time=round(elapsed, 2),
        )

    except HTTPException:
        raise
    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"[{task_id}] 处理失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(f"{settings.server.api_prefix}/process/full", response_model=PipelineResponse, tags=["处理"])
async def process_full(
    files: Optional[list[UploadFile]] = File(None, description="病历图片文件（可选）"),
    text: Optional[str] = None,
    enable_diagnosis: bool = True,
    enable_treatment: bool = True,
    enable_guideline: bool = True,
):
    """
    完整处理（支持文本+图片混合输入）。

    可以同时上传图片和提供文本，系统会合并处理。
    """
    import time

    task_id = f"TASK-{uuid.uuid4().hex[:12]}"
    start_time = time.time()

    if not files and not text:
        raise HTTPException(status_code=400, detail="请提供至少一个图片文件或文本内容")

    logger.info(f"[{task_id}] 收到完整处理请求")

    # 构建初始状态
    state = AgentState(raw_text=text or "")

    # 处理上传文件
    if files:
        upload_dir = settings.upload.upload_dir
        saved_paths = []
        for file in files:
            file_ext = Path(file.filename).suffix.lower()
            if file_ext not in settings.upload.allowed_extensions:
                raise HTTPException(
                    status_code=400,
                    detail=f"不支持的文件类型: {file_ext}",
                )
            file_path = os.path.join(upload_dir, f"{task_id}_{file.filename}")
            content = await file.read()
            with open(file_path, "wb") as f:
                f.write(content)
            saved_paths.append(file_path)
        state.image_paths = saved_paths

    # 执行流水线
    steps = list(PipelineStep)
    if not enable_guideline:
        steps.remove(PipelineStep.GUIDELINE_MATCHING)
    if not enable_diagnosis:
        steps.remove(PipelineStep.DIAGNOSIS)
    if not enable_treatment:
        steps.remove(PipelineStep.TREATMENT)

    try:
        state = await orchestrator.run_partial_pipeline(state, steps)
        elapsed = time.time() - start_time

        status = "success" if not state.error else "partial"
        return PipelineResponse(
            task_id=task_id,
            status=status,
            emr=state.structured_emr,
            error=state.error,
            elapsed_time=round(elapsed, 2),
        )

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"[{task_id}] 处理失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# WebSocket 接口（实时进度推送）
# ============================================================

@app.websocket(f"{settings.server.api_prefix}/ws/process")
async def websocket_process(websocket: WebSocket):
    """
    WebSocket 接口，支持实时处理进度推送。

    协议:
    - 客户端发送: {"type": "process", "text": "病历文本", "options": {...}}
    - 服务端推送: {"type": "progress", "step": "ocr", "status": "running", "message": "..."}
    - 服务端推送: {"type": "result", "data": {...}}
    - 服务端推送: {"type": "error", "message": "..."}
    """
    await websocket.accept()
    logger.info("WebSocket 客户端已连接")

    try:
        while True:
            data = await websocket.receive_json()

            if data.get("type") == "process":
                text = data.get("text", "")
                options = data.get("options", {})

                if not text:
                    await websocket.send_json({
                        "type": "error",
                        "message": "请提供病历文本",
                    })
                    continue

                # 设置进度回调
                def progress_callback(step, status, message):
                    asyncio.create_task(
                        websocket.send_json({
                            "type": "progress",
                            "step": step,
                            "status": status,
                            "message": message,
                        })
                    )

                orchestrator.set_progress_callback(progress_callback)

                # 执行流水线
                state = AgentState(raw_text=text)
                try:
                    state = await orchestrator.run_full_pipeline(state)

                    await websocket.send_json({
                        "type": "result",
                        "data": state.structured_emr.model_dump() if state.structured_emr else None,
                        "error": state.error,
                    })
                except Exception as e:
                    await websocket.send_json({
                        "type": "error",
                        "message": str(e),
                    })

            elif data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        logger.info("WebSocket 客户端已断开")
    except Exception as e:
        logger.error(f"WebSocket 错误: {e}")


# ============================================================
# 启动入口
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.server.host,
        port=settings.server.port,
        workers=settings.server.workers,
        reload=True,
    )
