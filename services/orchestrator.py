# ============================================================
# Agent 编排器
# ============================================================
"""
多 Agent 协作编排器，负责协调 6 个 Agent 的执行流程。
支持全流程执行和单步执行两种模式。
"""

from __future__ import annotations

import asyncio
from enum import Enum
from typing import Optional

from loguru import logger

from agents.ocr_agent import OCRAgent
from agents.entity_extraction_agent import EntityExtractionAgent
from agents.emr_structuring_agent import EMRStructuringAgent
from agents.guideline_matching_agent import GuidelineMatchingAgent
from agents.diagnosis_agent import DiagnosisAgent
from agents.treatment_agent import TreatmentAgent
from models.schemas import AgentState


class PipelineStep(str, Enum):
    """流水线步骤"""
    OCR = "ocr"
    ENTITY_EXTRACTION = "entity_extraction"
    EMR_STRUCTURING = "emr_structuring"
    GUIDELINE_MATCHING = "guideline_matching"
    DIAGNOSIS = "diagnosis"
    TREATMENT = "treatment"


# 完整流水线顺序
FULL_PIPELINE = [
    PipelineStep.OCR,
    PipelineStep.ENTITY_EXTRACTION,
    PipelineStep.EMR_STRUCTURING,
    PipelineStep.GUIDELINE_MATCHING,
    PipelineStep.DIAGNOSIS,
    PipelineStep.TREATMENT,
]


class AgentOrchestrator:
    """
    多 Agent 协作编排器。

    负责:
    1. 管理 Agent 实例的生命周期
    2. 按顺序执行 Agent 流水线
    3. 处理错误和回退
    4. 提供执行进度追踪
    """

    def __init__(self):
        # 初始化所有 Agent
        self.ocr_agent = OCRAgent()
        self.entity_agent = EntityExtractionAgent()
        self.structuring_agent = EMRStructuringAgent()
        self.guideline_agent = GuidelineMatchingAgent()
        self.diagnosis_agent = DiagnosisAgent()
        self.treatment_agent = TreatmentAgent()

        # Agent 映射
        self._agent_map = {
            PipelineStep.OCR: self.ocr_agent,
            PipelineStep.ENTITY_EXTRACTION: self.entity_agent,
            PipelineStep.EMR_STRUCTURING: self.structuring_agent,
            PipelineStep.GUIDELINE_MATCHING: self.guideline_agent,
            PipelineStep.DIAGNOSIS: self.diagnosis_agent,
            PipelineStep.TREATMENT: self.treatment_agent,
        }

        # 执行进度回调
        self._progress_callback = None

    def set_progress_callback(self, callback):
        """设置进度回调函数"""
        self._progress_callback = callback

    def _report_progress(self, step: str, status: str, message: str = ""):
        """报告执行进度"""
        if self._progress_callback:
            self._progress_callback(step, status, message)
        logger.info(f"[Pipeline] {step}: {status} {message}")

    async def _execute_step(self, step: PipelineStep, state: AgentState) -> AgentState:
        """执行单个 Agent 步骤"""
        agent = self._agent_map[step]
        self._report_progress(step.value, "running", f"正在执行 {agent.description}...")

        try:
            # OCR 和 EMR 结构化是同步的
            if step in (PipelineStep.OCR, PipelineStep.EMR_STRUCTURING):
                state = agent.execute(state)
            else:
                # 其他 Agent 使用异步方法
                state = await agent.run_async(state)

            self._report_progress(step.value, "completed", "执行完成")
            return state

        except NotImplementedError:
            # Agent 未实现同步方法，尝试异步
            if hasattr(agent, "run_async"):
                state = await agent.run_async(state)
                self._report_progress(step.value, "completed", "执行完成")
                return state
            raise

        except Exception as e:
            self._report_progress(step.value, "failed", str(e))
            logger.error(f"[Pipeline] 步骤 {step.value} 执行失败: {e}")
            raise

    async def run_full_pipeline(
        self,
        state: AgentState,
        stop_on_error: bool = False,
    ) -> AgentState:
        """
        执行完整的 Agent 流水线。

        Args:
            state: 初始 Agent 状态
            stop_on_error: 遇到错误是否停止（默认继续执行后续步骤）

        Returns:
            最终 Agent 状态
        """
        self._report_progress("pipeline", "started", "开始执行完整流水线")

        for step in FULL_PIPELINE:
            try:
                state = await self._execute_step(step, state)
            except Exception as e:
                if stop_on_error:
                    logger.error(f"[Pipeline] 流水线在步骤 {step.value} 中止: {e}")
                    break
                else:
                    logger.warning(
                        f"[Pipeline] 步骤 {step.value} 失败，继续执行后续步骤: {e}"
                    )

        self._report_progress("pipeline", "completed", "流水线执行完成")
        return state

    async def run_partial_pipeline(
        self,
        state: AgentState,
        steps: list[PipelineStep],
    ) -> AgentState:
        """
        执行部分流水线（指定步骤）。

        Args:
            state: 初始 Agent 状态
            steps: 要执行的步骤列表

        Returns:
            更新后的 Agent 状态
        """
        for step in steps:
            try:
                state = await self._execute_step(step, state)
            except Exception as e:
                logger.error(f"[Pipeline] 步骤 {step.value} 执行失败: {e}")
                break

        return state

    def index_guidelines(self, guidelines_dir: str):
        """
        索引临床指南文档。

        Args:
            guidelines_dir: 指南文档目录路径
        """
        self.guideline_agent.index_guidelines(guidelines_dir)

    def get_pipeline_info(self) -> dict:
        """获取流水线信息"""
        return {
            "steps": [
                {
                    "name": step.value,
                    "agent": self._agent_map[step].name,
                    "description": self._agent_map[step].description,
                }
                for step in FULL_PIPELINE
            ],
            "total_steps": len(FULL_PIPELINE),
        }
