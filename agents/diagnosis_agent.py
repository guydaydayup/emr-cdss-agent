# ============================================================
# 辅助诊断 Agent（长链推理）
# ============================================================
"""
通过长链推理（Chain-of-Thought Reasoning）结合患者病史、
症状和检查结果，进行鉴别诊断，给出可能的疾病列表和置信度。
"""

from __future__ import annotations

import json
import re
from typing import Optional

from loguru import logger

from agents.base import BaseAgent
from core.config import get_settings
from models.schemas import (
    AgentState,
    ClinicalGuideline,
    DiagnosisConfidence,
    DiagnosisItem,
    StructuredEMR,
)


# 长链推理 Prompt
DIAGNOSIS_REASONING_PROMPT = """你是一位经验丰富的临床诊断专家。请根据以下患者信息，通过逐步推理进行鉴别诊断。

## 患者信息

### 基本信息
- 姓名: {patient_name}
- 性别: {gender}
- 年龄: {age}

### 主诉
{chief_complaint}

### 现病史
{present_illness}

### 既往史
{past_history}

### 过敏史
{allergies}

### 体格检查
{physical_exam}

### 辅助检查
{exam_results}

### 临床指南参考
{guidelines}

---

请按照以下步骤进行诊断推理，并以 JSON 格式输出最终结果：

## 推理步骤

### 第一步：症状分析
分析患者的主要症状和伴随症状，识别关键临床特征。

### 第二步：鉴别诊断列表
列出所有可能的鉴别诊断（至少3个，最多8个），并逐一分析支持和不支持的证据。

### 第三步：证据权重评估
根据检查结果和指南推荐，评估每个诊断的证据权重。

### 第四步：置信度评分
为每个诊断给出置信度分数（0-1），并确定诊断等级。

---

## 最终诊断结果（JSON 格式）

```json
{{
  "reasoning_process": "简要的推理过程描述（200字以内）",
  "diagnoses": [
    {{
      "disease_name": "疾病名称",
      "icd_code": "ICD-10编码（如已知）",
      "confidence": "确诊/临床诊断/疑似/鉴别诊断",
      "confidence_score": 0.85,
      "reasoning": "该诊断的推理依据",
      "evidence": ["支持证据1", "支持证据2"],
      "against_evidence": ["不支持证据1"]
    }}
  ],
  "red_flags": ["需要警惕的危险信号"],
  "recommended_exams": ["建议进一步完善的检查"],
  "referral_suggestion": "转诊建议（如需要）"
}}
```

注意：
1. confidence_score 必须在 0-1 之间，且所有诊断的分数之和不超过 2.0
2. 必须按置信度从高到低排序
3. 对于基层医院常见病多发病，应优先考虑
4. 对于危险信号（红旗征）必须明确指出
"""


class DiagnosisAgent(BaseAgent):
    """
    辅助诊断 Agent。

    功能:
    1. 基于长链推理进行鉴别诊断
    2. 结合患者病史、症状、检查结果和临床指南
    3. 输出诊断列表、置信度和推理过程
    4. 识别危险信号并给出转诊建议
    """

    def __init__(self):
        super().__init__()
        self.settings = get_settings()
        self._llm_client = None

    @property
    def name(self) -> str:
        return "diagnosis_agent"

    @property
    def description(self) -> str:
        return "通过长链推理进行鉴别诊断"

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
            max_tokens=llm_cfg.max_tokens * 2,  # 诊断推理需要更长输出
        )
        logger.info("辅助诊断 Agent LLM 客户端初始化完成")

    def _format_emr_for_prompt(self, emr: StructuredEMR) -> dict[str, str]:
        """将结构化病历格式化为 Prompt 所需的字典"""

        # 患者信息
        patient_info = f"{emr.patient.name}，{emr.patient.gender.value}，{emr.patient.age or '年龄不详'}"

        # 主诉
        chief_complaint = emr.chief_complaint.symptom
        if emr.chief_complaint.duration:
            chief_complaint += f"，持续{emr.chief_complaint.duration}"

        # 现病史
        pi_parts = []
        if emr.present_illness.onset:
            pi_parts.append(emr.present_illness.onset)
        if emr.present_illness.progression:
            pi_parts.append(emr.present_illness.progression)
        if emr.present_illness.associated_symptoms:
            pi_parts.append(f"伴随症状：{'、'.join(emr.present_illness.associated_symptoms)}")
        if emr.present_illness.treatment_history:
            pi_parts.append(f"治疗经过：{emr.present_illness.treatment_history}")
        present_illness = "\n".join(pi_parts) if pi_parts else "未提供"

        # 既往史
        if emr.past_medical_history:
            past_history = "\n".join(
                f"- {h.disease}（{h.current_status}）" for h in emr.past_medical_history
            )
        else:
            past_history = "未提供"

        # 过敏史
        if emr.allergies:
            allergies = "\n".join(
                f"- {a.allergen}：{a.allergic_reaction}（{a.severity.value}）"
                for a in emr.allergies
            )
        else:
            allergies = "未发现过敏史"

        # 体格检查
        if emr.physical_exam:
            pe_parts = []
            if emr.physical_exam.vital_signs:
                pe_parts.append(
                    "生命体征：\n" + "\n".join(
                        f"  - {k}: {v}" for k, v in emr.physical_exam.vital_signs.items()
                    )
                )
            if emr.physical_exam.general_appearance:
                pe_parts.append(f"一般情况：{emr.physical_exam.general_appearance}")
            if emr.physical_exam.specific_exams:
                pe_parts.append(
                    "专科检查：\n" + "\n".join(
                        f"  - {k}: {v}" for k, v in emr.physical_exam.specific_exams.items()
                    )
                )
            physical_exam = "\n".join(pe_parts)
        else:
            physical_exam = "未提供"

        # 辅助检查
        if emr.exam_results:
            exam_parts = []
            for exam in emr.exam_results:
                exam_parts.append(f"【{exam.exam_name}】({exam.category.value})")
                if exam.results:
                    for r in exam.results:
                        abnormal = r.get("异常标志", "")
                        exam_parts.append(
                            f"  - {r.get('项目', '')}: {r.get('结果', '')} "
                            f"(参考: {r.get('参考值', '—')}) {abnormal}"
                        )
                if exam.conclusion:
                    exam_parts.append(f"  结论: {exam.conclusion}")
            exam_results = "\n".join(exam_parts)
        else:
            exam_results = "未提供"

        # 临床指南
        if emr.matched_guidelines:
            guidelines = "\n\n".join(
                f"【{g.title}】({g.source}, {g.publish_year or ''})\n"
                f"摘要: {g.summary}\n"
                f"核心推荐: {'；'.join(g.key_recommendations[:3])}"
                for g in emr.matched_guidelines
            )
        else:
            guidelines = "暂无匹配的临床指南"

        return {
            "patient_name": emr.patient.name,
            "gender": emr.patient.gender.value,
            "age": emr.patient.age or "不详",
            "chief_complaint": chief_complaint,
            "present_illness": present_illness,
            "past_history": past_history,
            "allergies": allergies,
            "physical_exam": physical_exam,
            "exam_results": exam_results,
            "guidelines": guidelines,
        }

    def _parse_diagnosis_response(self, response_text: str) -> dict:
        """解析诊断推理的 JSON 响应"""
        # 提取 JSON 块
        json_match = re.search(r"```json\s*\n(.*?)\n\s*```", response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_str = response_text.strip()

        # 清理控制字符
        json_str = re.sub(r"[\x00-\x1f\x7f]", "", json_str)
        return json.loads(json_str)

    def run(self, state: AgentState) -> AgentState:
        """同步执行（占位）"""
        raise NotImplementedError("辅助诊断 Agent 需要异步执行，请使用 run_async 方法")

    async def run_async(self, state: AgentState) -> AgentState:
        """
        异步执行辅助诊断推理。

        Args:
            state: 当前 Agent 状态

        Returns:
            更新后的 Agent 状态
        """
        if not state.structured_emr:
            logger.warning("没有结构化病历，无法进行诊断推理")
            return state

        self._init_llm_client()

        logger.info("正在进行长链推理诊断...")

        try:
            emr = state.structured_emr
            prompt_data = self._format_emr_for_prompt(emr)
            prompt = DIAGNOSIS_REASONING_PROMPT.format(**prompt_data)

            from langchain_core.messages import HumanMessage, SystemMessage

            messages = [
                SystemMessage(
                    content="你是一位经验丰富的临床诊断专家，擅长通过系统性的临床推理进行鉴别诊断。"
                    "请严格按照要求的格式输出诊断结果。"
                ),
                HumanMessage(content=prompt),
            ]

            # 使用流式输出获取推理过程
            response = await self._llm_client.ainvoke(messages)

            # 解析结果
            result = self._parse_diagnosis_response(response.content)

            # 构建 DiagnosisItem 列表
            diagnoses = []
            for diag_data in result.get("diagnoses", []):
                conf_str = diag_data.get("confidence", "临床诊断")
                conf_score = diag_data.get("confidence_score", 0.0)

                # 根据分数调整置信度等级
                if conf_score >= 0.8:
                    conf_level = DiagnosisConfidence.DEFINITIVE
                elif conf_score >= 0.6:
                    conf_level = DiagnosisConfidence.PROBABLE
                elif conf_score >= 0.4:
                    conf_level = DiagnosisConfidence.SUSPECTED
                else:
                    conf_level = DiagnosisConfidence.DIFFERENTIAL

                diagnosis = DiagnosisItem(
                    disease_name=diag_data.get("disease_name", ""),
                    icd_code=diag_data.get("icd_code"),
                    confidence=conf_level,
                    confidence_score=conf_score,
                    reasoning=diag_data.get("reasoning", ""),
                    evidence=diag_data.get("evidence", []),
                )
                diagnoses.append(diagnosis)

            state.differential_diagnoses = diagnoses

            # 更新结构化病历中的诊断
            state.structured_emr.diagnoses = diagnoses

            logger.info(
                f"诊断推理完成，共 {len(diagnoses)} 个鉴别诊断，"
                f"首位诊断: {diagnoses[0].disease_name if diagnoses else '无'}"
                f"（置信度: {diagnoses[0].confidence_score if diagnoses else 0}）"
            )

            # 记录推理过程
            if result.get("reasoning_process"):
                logger.debug(f"推理过程: {result['reasoning_process']}")

            # 记录红旗征
            red_flags = result.get("red_flags", [])
            if red_flags:
                logger.warning(f"⚠️ 危险信号: {red_flags}")

        except Exception as e:
            logger.error(f"诊断推理失败: {e}")
            state.error = f"[{self.name}] 诊断推理失败: {e}"

        return state
