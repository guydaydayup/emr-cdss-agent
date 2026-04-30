# ============================================================
# 实体提取 Agent
# ============================================================
"""
从 OCR 文本中提取患者基本信息、主诉、现病史、既往史、
检查结果、诊断等医学实体。
"""

from __future__ import annotations

import json
from typing import Any

from loguru import logger

from agents.base import BaseAgent
from core.config import get_settings
from models.schemas import AgentState


# 实体提取的 Prompt 模板
ENTITY_EXTRACTION_PROMPT = """你是一位专业的医学信息提取专家。请从以下病历文本中提取结构化的医学实体信息。

请严格按照以下 JSON 格式输出，不要输出任何其他内容：

```json
{
  "patient_info": {
    "name": "患者姓名",
    "gender": "性别（男/女）",
    "age": "年龄",
    "birth_date": "出生日期（YYYY-MM-DD，如无则null）",
    "id_number": "身份证号（如无则null）",
    "phone": "联系电话（如无则null）",
    "marital_status": "婚姻状况（未婚/已婚/离婚/丧偶，如无则null）",
    "occupation": "职业（如无则null）",
    "address": "住址（如无则null）",
    "blood_type": "血型（如无则null）"
  },
  "chief_complaint": {
    "symptom": "主要症状描述",
    "duration": "持续时间（如无则null）",
    "severity": "严重程度（如无则null）"
  },
  "present_illness": {
    "onset": "起病情况",
    "progression": "病情进展",
    "associated_symptoms": ["伴随症状1", "伴随症状2"],
    "aggravating_factors": ["加重因素"],
    "relieving_factors": ["缓解因素"],
    "treatment_history": "既往治疗经过（如无则null）",
    "current_status": "目前情况（如无则null）"
  },
  "past_medical_history": [
    {
      "disease": "疾病名称",
      "diagnosis_date": "确诊时间（如无则null）",
      "current_status": "当前状态",
      "treatment": "治疗方案（如无则null）",
      "notes": "备注（如无则null）"
    }
  ],
  "allergies": [
    {
      "allergen": "过敏原",
      "allergic_reaction": "过敏反应",
      "severity": "严重程度（轻度/中度/重度）",
      "discovery_date": "发现时间（如无则null）"
    }
  ],
  "family_history": [
    {
      "relationship": "与患者关系",
      "disease": "疾病名称",
      "notes": "备注（如无则null）"
    }
  ],
  "personal_history": {
    "smoking": "吸烟史（如无则null）",
    "drinking": "饮酒史（如无则null）",
    "occupation_exposure": "职业暴露（如无则null）"
  },
  "physical_exam": {
    "vital_signs": {
      "体温": "体温值",
      "脉搏": "脉搏值",
      "呼吸": "呼吸值",
      "血压": "血压值"
    },
    "general_appearance": "一般情况（如无则null）",
    "specific_exams": {
      "检查部位": "检查结果"
    }
  },
  "exam_results": [
    {
      "exam_name": "检查名称",
      "category": "检查类别（实验室检查/影像学检查/病理检查/功能检查/其他）",
      "exam_date": "检查日期（如无则null）",
      "results": [
        {
          "项目": "检查项目",
          "结果": "结果值",
          "参考值": "参考值（如无则null）",
          "异常标志": "异常标志（↑/↓/正常，如无则null）"
        }
      ],
      "conclusion": "检查结论（如无则null）"
    }
  ],
  "preliminary_diagnoses": [
    {
      "disease_name": "疾病名称",
      "icd_code": "ICD-10编码（如无则null）",
      "confidence": "置信度（确诊/临床诊断/疑似/鉴别诊断）"
    }
  ]
}
```

注意：
1. 如果某个字段在文本中找不到，请设为 null 或空列表
2. 生命体征请提取所有能找到的指标
3. 检查结果请尽可能完整提取
4. 既往史、过敏史、家族史请逐条提取

以下是待提取的病历文本：

---
{text}
---"""


class EntityExtractionAgent(BaseAgent):
    """
    实体提取 Agent。

    功能:
    1. 使用 LLM 从病历文本中提取结构化医学实体
    2. 支持患者信息、主诉、现病史、既往史、检查结果等
    3. 输出标准 JSON 格式的实体数据
    """

    def __init__(self):
        super().__init__()
        self.settings = get_settings()
        self._llm_client = None

    @property
    def name(self) -> str:
        return "entity_extraction_agent"

    @property
    def description(self) -> str:
        return "从病历文本中提取结构化医学实体"

    def _init_llm_client(self):
        """延迟初始化 LLM 客户端"""
        if self._llm_client is not None:
            return

        from langchain_openai import ChatOpenAI

        llm_cfg = self.settings.llm
        self._llm_client = ChatOpenAI(
            base_url=llm_cfg.api_base,
            api_key=llm_cfg.api_key,
            model=llm_cfg.model_name,
            temperature=llm_cfg.temperature,
            max_tokens=llm_cfg.max_tokens,
        )
        logger.info("实体提取 Agent LLM 客户端初始化完成")

    def _parse_json_response(self, response_text: str) -> dict[str, Any]:
        """
        解析 LLM 返回的 JSON 文本。

        Args:
            response_text: LLM 返回的文本

        Returns:
            解析后的字典
        """
        import re

        # 尝试提取 JSON 块
        json_match = re.search(r"```json\s*\n(.*?)\n\s*```", response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # 尝试直接解析
            json_str = response_text.strip()

        # 清理可能的控制字符
        json_str = re.sub(r"[\x00-\x1f\x7f]", "", json_str)

        return json.loads(json_str)

    async def _extract_entities(self, text: str) -> dict[str, Any]:
        """
        使用 LLM 提取医学实体。

        Args:
            text: 病历文本

        Returns:
            提取的实体字典
        """
        self._init_llm_client()

        from langchain_core.messages import HumanMessage, SystemMessage

        prompt = ENTITY_EXTRACTION_PROMPT.format(text=text)

        messages = [
            SystemMessage(content="你是一位专业的医学信息提取专家，请严格按照要求的 JSON 格式输出。"),
            HumanMessage(content=prompt),
        ]

        response = await self._llm_client.ainvoke(messages)

        try:
            entities = self._parse_json_response(response.content)
            logger.info(f"实体提取完成，共提取 {len(entities)} 个大类")
            return entities
        except json.JSONDecodeError as e:
            logger.error(f"实体提取结果 JSON 解析失败: {e}")
            logger.debug(f"原始响应: {response.content[:500]}")
            raise ValueError(f"实体提取结果解析失败: {e}")

    def run(self, state: AgentState) -> AgentState:
        """
        同步执行实体提取（占位，建议使用 run_async）。
        """
        raise NotImplementedError("实体提取 Agent 需要异步执行，请使用 run_async 方法")

    async def run_async(self, state: AgentState) -> AgentState:
        """
        异步执行实体提取。

        Args:
            state: 当前 Agent 状态（需包含 ocr_result）

        Returns:
            更新后的 Agent 状态
        """
        text = state.ocr_result or state.raw_text
        if not text or not text.strip():
            logger.warning("没有可提取实体的文本")
            return state

        logger.info(f"正在从 {len(text)} 字符的文本中提取医学实体...")

        try:
            entities = await self._extract_entities(text)
            state.extracted_entities = entities
            logger.info("医学实体提取完成")
        except Exception as e:
            logger.error(f"实体提取失败: {e}")
            state.error = f"[{self.name}] 实体提取失败: {e}"

        return state
