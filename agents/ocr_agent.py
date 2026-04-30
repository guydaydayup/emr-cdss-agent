# ============================================================
# OCR 识别 Agent
# ============================================================
"""
高精度识别手写病历、检查报告和影像报告。
支持 PaddleOCR（本地部署）和 LLM 辅助 OCR 纠错。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from loguru import logger

from agents.base import BaseAgent
from core.config import get_settings
from models.schemas import AgentState


class OCRAgent(BaseAgent):
    """
    OCR 识别 Agent。

    功能:
    1. 使用 PaddleOCR 识别手写病历、检查报告、影像报告
    2. 对识别结果进行 LLM 辅助纠错和格式化
    3. 支持多种图片格式和 PDF 文件
    """

    def __init__(self):
        super().__init__()
        self.settings = get_settings()
        self._ocr_engine = None
        self._llm_client = None

    @property
    def name(self) -> str:
        return "ocr_agent"

    @property
    def description(self) -> str:
        return "高精度识别手写病历、检查报告和影像报告"

    def _init_ocr_engine(self):
        """延迟初始化 PaddleOCR 引擎"""
        if self._ocr_engine is not None:
            return

        try:
            from paddleocr import PaddleOCR

            logger.info("正在初始化 PaddleOCR 引擎...")

            ocr_config = self.settings.ocr
            self._ocr_engine = PaddleOCR(
                use_angle_cls=True,
                lang=ocr_config.lang,
                use_gpu=ocr_config.use_gpu,
                det_model_dir=ocr_config.det_model_dir
                if os.path.exists(ocr_config.det_model_dir)
                else None,
                rec_model_dir=ocr_config.rec_model_dir
                if os.path.exists(ocr_config.rec_model_dir)
                else None,
                cls_model_dir=ocr_config.cls_model_dir
                if os.path.exists(ocr_config.cls_model_dir)
                else None,
                show_log=False,
            )
            logger.info("PaddleOCR 引擎初始化完成")
        except ImportError:
            logger.warning(
                "PaddleOCR 未安装，将使用 LLM 辅助 OCR 模式。"
                "安装命令: pip install paddleocr paddlepaddle"
            )
            self._ocr_engine = None

    def _init_llm_client(self):
        """延迟初始化 LLM 客户端"""
        if self._llm_client is not None:
            return

        try:
            from langchain_openai import ChatOpenAI

            llm_cfg = self.settings.llm
            self._llm_client = ChatOpenAI(
                base_url=llm_cfg.api_base,
                api_key=llm_cfg.api_key,
                model=llm_cfg.model_name,
                temperature=llm_cfg.temperature,
                max_tokens=llm_cfg.max_tokens,
            )
            logger.info("LLM 客户端初始化完成")
        except ImportError:
            logger.warning("langchain-openai 未安装，OCR 纠错功能不可用")
            self._llm_client = None

    def _recognize_image(self, image_path: str) -> str:
        """
        使用 PaddleOCR 识别单张图片。

        Args:
            image_path: 图片路径

        Returns:
            识别出的文本
        """
        self._init_ocr_engine()

        if self._ocr_engine is None:
            raise RuntimeError("OCR 引擎不可用，请安装 PaddleOCR")

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")

        result = self._ocr_engine.ocr(image_path, cls=True)

        # 提取并拼接文本
        text_lines = []
        if result and result[0]:
            for line in result[0]:
                if line and len(line) >= 2:
                    text_lines.append(line[1][0])  # line[1][0] 是识别的文本

        return "\n".join(text_lines)

    def _recognize_pdf(self, pdf_path: str) -> str:
        """
        识别 PDF 文件（逐页转图片后 OCR）。

        Args:
            pdf_path: PDF 文件路径

        Returns:
            识别出的文本
        """
        try:
            from pdf2image import convert_from_path
            import tempfile

            logger.info(f"正在处理 PDF 文件: {pdf_path}")

            # PDF 转图片
            images = convert_from_path(pdf_path, dpi=300)
            all_text = []

            with tempfile.TemporaryDirectory() as tmp_dir:
                for i, img in enumerate(images):
                    img_path = os.path.join(tmp_dir, f"page_{i + 1}.png")
                    img.save(img_path, "PNG")
                    page_text = self._recognize_image(img_path)
                    all_text.append(f"--- 第 {i + 1} 页 ---\n{page_text}")

            return "\n\n".join(all_text)

        except ImportError:
            raise RuntimeError(
                "PDF 处理需要 pdf2image 库。安装命令: pip install pdf2image"
            )

    async def _llm_correct_ocr(self, ocr_text: str) -> str:
        """
        使用 LLM 对 OCR 结果进行纠错和格式化。

        Args:
            ocr_text: OCR 原始识别文本

        Returns:
            纠错后的文本
        """
        self._init_llm_client()

        if self._llm_client is None:
            logger.warning("LLM 不可用，跳过 OCR 纠错")
            return ocr_text

        from langchain_core.messages import HumanMessage, SystemMessage

        system_prompt = """你是一位专业的医学 OCR 纠错助手。请对以下 OCR 识别结果进行纠错和整理：

1. 修正明显的 OCR 识别错误（尤其是医学术语）
2. 保留原始格式和段落结构
3. 不要添加或删除任何信息
4. 对于无法确定的字符，保持原样并用 [?] 标注
5. 输出纠错后的完整文本"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"请纠错以下 OCR 识别结果：\n\n{ocr_text}"),
        ]

        response = await self._llm_client.ainvoke(messages)
        return response.content

    def run(self, state: AgentState) -> AgentState:
        """
        执行 OCR 识别。

        如果 state.raw_text 已有内容，直接返回。
        否则对 state.image_paths 中的文件进行 OCR 识别。
        """
        # 如果已有文本，直接返回
        if state.raw_text and state.raw_text.strip():
            logger.info("已有原始文本，跳过 OCR 识别")
            state.ocr_result = state.raw_text
            return state

        if not state.image_paths:
            logger.warning("没有待识别的图片路径，且无原始文本")
            return state

        all_text = []
        for img_path in state.image_paths:
            logger.info(f"正在识别文件: {img_path}")

            file_ext = Path(img_path).suffix.lower()
            if file_ext == ".pdf":
                text = self._recognize_pdf(img_path)
            else:
                text = self._recognize_image(img_path)

            all_text.append(text)
            logger.info(f"文件 {img_path} 识别完成，共 {len(text)} 字符")

        combined_text = "\n\n".join(all_text)
        state.ocr_result = combined_text
        state.raw_text = combined_text

        logger.info(f"OCR 识别完成，共识别 {len(combined_text)} 字符")
        return state

    async def run_async(self, state: AgentState, enable_llm_correction: bool = True) -> AgentState:
        """
        异步执行 OCR 识别（含 LLM 纠错）。

        Args:
            state: 当前 Agent 状态
            enable_llm_correction: 是否启用 LLM 纠错

        Returns:
            更新后的 Agent 状态
        """
        # 先执行同步 OCR
        state = self.run(state)

        # LLM 纠错
        if enable_llm_correction and state.ocr_result:
            logger.info("正在进行 LLM 辅助 OCR 纠错...")
            corrected_text = await self._llm_correct_ocr(state.ocr_result)
            state.ocr_result = corrected_text
            state.raw_text = corrected_text

        return state
