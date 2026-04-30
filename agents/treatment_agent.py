# ============================================================
# 治疗建议 Agent
# ============================================================
"""
根据诊断结果推荐个性化的治疗方案和用药建议。
结合临床指南、患者个体特征（年龄、过敏史、合并症等）生成方案。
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
    DiagnosisItem,
    DrugRoute,
    EvidenceLevel,
    Medication,
    StructuredEMR,
    TreatmentPlan,
)


# 治疗建议 Prompt
TREATMENT_PROMPT = """你是一位经验丰富的临床药师和治疗专家。请根据以下患者信息和诊断结果，制定个性化的治疗方案。

## 患者信息

### 基本信息
- 姓名: {patient_name}
- 性别: {gender}
- 年龄: {age}

### 过敏史
{allergies}

### 既往史/合并症
{past_history}

### 体格检查关键指标
{vital_signs}

### 辅助检查异常结果
{abnormal_results}

## 诊断结果
{diagnoses}

## 临床指南参考
{guidelines}

---

请为每个需要治疗的诊断制定治疗方案，以 JSON 格式输出：

```json
{{
  "treatment_plans": [
    {{
      "plan_name": "方案名称",
      "target_disease": "目标疾病",
      "medications": [
        {{
          "drug_name": "药品通用名",
          "specification": "规格",
          "route": "给药途径（口服/静脉注射/肌肉注射/皮下注射/外用/吸入/直肠给药/其他）",
          "dosage": "单次剂量",
          "frequency": "用药频次",
          "duration": "疗程",
          "notes": "注意事项（如药物相互作用、禁忌症等）",
          "evidence_level": "推荐证据等级（I级证据/II级证据/III级证据/IV级证据）"
        }}
      ],
      "non_pharmacological": ["非药物治疗建议1", "非药物治疗建议2"],
      "follow_up": "随访建议",
      "referral": "转诊建议（如需要）",
      "evidence_level": "方案证据等级",
      "guideline_source": "依据指南来源"
    }}
  ],
  "safety_warnings": ["用药安全提示"],
  "drug_interaction_warnings": ["药物相互作用警告"]
}}
```

重要注意事项：
1. 必须检查过敏史，避免推荐过敏药物
2. 考虑患者年龄和合并症，调整剂量
3. 优先推荐指南推荐的一线治疗方案
4. 药品名称请使用通用名
5. 对于基层医院，优先选择常用药物
6. 必须标注注意事项和禁忌症
"""


class TreatmentAgent(BaseAgent):
    """
    治疗建议 Agent。

    功能:
    1. 根据诊断结果推荐个性化治疗方案
    2. 结合患者过敏史、合并症调整用药
    3. 参考临床指南给出循证治疗建议
    4. 标注用药安全和药物相互作用
    """

    def __init__(self):
        super().__init__()
        self.settings = get_settings()
        self._llm_client = None

    @property
    def name(self) -> str:
        return "treatment_agent"

    @property
    def description(self) -> str:
        return "根据诊断结果推荐个性化治疗方案"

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
            max_tokens=llm_cfg.max_tokens * 2,
        )
        logger.info("治疗建议 Agent LLM 客户端初始化完成")

    def _format_treatment_prompt(self, state: AgentState) -> dict[str, str]:
        """格式化治疗建议 Prompt 数据"""
        emr = state.structured_emr

        # 过敏史
        if emr.allergies:
            allergies = "\n".join(
                f"⚠️ {a.allergen}：{a.allergic_reaction}（{a.severity.value}）"
                for a in emr.allergies
            )
        else:
            allergies = "未发现过敏史"

        # 既往史
        if emr.past_medical_history:
            past_history = "\n".join(
                f"- {h.disease}（{h.current_status}）" for h in emr.past_medical_history
            )
        else:
            past_history = "无"

        # 生命体征
        if emr.physical_exam and emr.physical_exam.vital_signs:
            vital_signs = "\n".join(
                f"- {k}: {v}" for k, v in emr.physical_exam.vital_signs.items()
            )
        else:
            vital_signs = "未提供"

        # 异常检查结果
        abnormal_parts = []
        for exam in emr.exam_results:
            if exam.results:
                for r in exam.results:
                    flag = r.get("异常标志", "")
                    if flag and flag != "正常":
                        abnormal_parts.append(
                            f"- {exam.exam_name} - {r.get('项目', '')}: "
                            f"{r.get('结果', '')} (参考: {r.get('参考值', '')}) {flag}"
                        )
            if exam.conclusion:
                abnormal_parts.append(f"- {exam.exam_name} 结论: {exam.conclusion}")
        abnormal_results = "\n".join(abnormal_parts) if abnormal_parts else "未发现明显异常"

        # 诊断结果
        diag_parts = []
        for d in emr.diagnoses:
            diag_parts.append(
                f"- {d.disease_name}（{d.confidence.value}，置信度: {d.confidence_score}）"
            )
            if d.reasoning:
                diag_parts.append(f"  依据: {d.reasoning}")
        diagnoses = "\n".join(diag_parts)

        # 临床指南
        if emr.matched_guidelines:
            guidelines = "\n\n".join(
                f"【{g.title}】({g.source})\n"
                f"核心推荐: {'；'.join(g.key_recommendations[:5])}"
                for g in emr.matched_guidelines
            )
        else:
            guidelines = "暂无匹配的临床指南"

        return {
            "patient_name": emr.patient.name,
            "gender": emr.patient.gender.value,
            "age": emr.patient.age or "不详",
            "allergies": allergies,
            "past_history": past_history,
            "vital_signs": vital_signs,
            "abnormal_results": abnormal_results,
            "diagnoses": diagnoses,
            "guidelines": guidelines,
        }

    @staticmethod
    def _parse_drug_route(route_str: str) -> DrugRoute:
        """解析给药途径"""
        route_map = {
            "口服": DrugRoute.ORAL,
            "静脉注射": DrugRoute.INJECTION_IV,
            "肌肉注射": DrugRoute.INJECTION_IM,
            "皮下注射": DrugRoute.INJECTION_SC,
            "外用": DrugRoute.TOPICAL,
            "吸入": DrugRoute.INHALATION,
            "直肠给药": DrugRoute.RECTAL,
        }
        return route_map.get(route_str, DrugRoute.OTHER)

    @staticmethod
    def _parse_evidence_level(level_str: Optional[str]) -> Optional[EvidenceLevel]:
        """解析证据等级"""
        if not level_str:
            return None
        level_map = {
            "I级证据（高质量RCT）": EvidenceLevel.A,
            "I级证据": EvidenceLevel.A,
            "II级证据（中等质量研究）": EvidenceLevel.B,
            "II级证据": EvidenceLevel.B,
            "III级证据（病例对照/队列研究）": EvidenceLevel.C,
            "III级证据": EvidenceLevel.C,
            "IV级证据（专家共识/经验）": EvidenceLevel.D,
            "IV级证据": EvidenceLevel.D,
        }
        return level_map.get(level_str)

    def _parse_treatment_response(self, response_text: str) -> dict:
        """解析治疗建议的 JSON 响应"""
        json_match = re.search(r"```json\s*\n(.*?)\n\s*```", response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_str = response_text.strip()

        json_str = re.sub(r"[\x00-\x1f\x7f]", "", json_str)
        return json.loads(json_str)

    def _build_treatment_plans(self, result: dict) -> list[TreatmentPlan]:
        """构建治疗方案对象列表"""
        plans = []
        for plan_data in result.get("treatment_plans", []):
            medications = []
            for med_data in plan_data.get("medications", []):
                medication = Medication(
                    drug_name=med_data.get("drug_name", ""),
                    specification=med_data.get("specification"),
                    route=self._parse_drug_route(med_data.get("route", "口服")),
                    dosage=med_data.get("dosage", ""),
                    frequency=med_data.get("frequency", ""),
                    duration=med_data.get("duration"),
                    notes=med_data.get("notes"),
                    evidence_level=self._parse_evidence_level(med_data.get("evidence_level")),
                )
                medications.append(medication)

            plan = TreatmentPlan(
                plan_name=plan_data.get("plan_name", ""),
                target_disease=plan_data.get("target_disease", ""),
                medications=medications,
                non_pharmacological=plan_data.get("non_pharmacological", []),
                follow_up=plan_data.get("follow_up"),
                referral=plan_data.get("referral"),
                evidence_level=self._parse_evidence_level(plan_data.get("evidence_level")),
                guideline_source=plan_data.get("guideline_source"),
            )
            plans.append(plan)

        return plans

    def run(self, state: AgentState) -> AgentState:
        """同步执行（占位）"""
        raise NotImplementedError("治疗建议 Agent 需要异步执行，请使用 run_async 方法")

    async def run_async(self, state: AgentState) -> AgentState:
        """
        异步执行治疗建议生成。

        Args:
            state: 当前 Agent 状态

        Returns:
            更新后的 Agent 状态
        """
        if not state.structured_emr:
            logger.warning("没有结构化病历，无法生成治疗建议")
            return state

        if not state.structured_emr.diagnoses:
            logger.warning("没有诊断结果，无法生成治疗建议")
            return state

        self._init_llm_client()

        logger.info("正在生成个性化治疗建议...")

        try:
            prompt_data = self._format_treatment_prompt(state)
            prompt = TREATMENT_PROMPT.format(**prompt_data)

            from langchain_core.messages import HumanMessage, SystemMessage

            messages = [
                SystemMessage(
                    content="你是一位经验丰富的临床药师和治疗专家，"
                    "擅长制定安全、有效的个性化治疗方案。"
                    "请严格按照要求的格式输出。"
                ),
                HumanMessage(content=prompt),
            ]

            response = await self._llm_client.ainvoke(messages)
            result = self._parse_treatment_response(response.content)

            # 构建治疗方案
            treatment_plans = self._build_treatment_plans(result)
            state.treatment_plans = treatment_plans

            # 更新结构化病历
            state.structured_emr.treatment_plans = treatment_plans

            # 安全警告
            safety_warnings = result.get("safety_warnings", [])
            drug_interactions = result.get("drug_interaction_warnings", [])

            if safety_warnings:
                logger.warning(f"⚠️ 用药安全提示: {safety_warnings}")
            if drug_interactions:
                logger.warning(f"⚠️ 药物相互作用: {drug_interactions}")

            total_meds = sum(len(p.medications) for p in treatment_plans)
            logger.info(
                f"治疗建议生成完成，共 {len(treatment_plans)} 个治疗方案，"
                f"{total_meds} 种药物"
            )

        except Exception as e:
            logger.error(f"治疗建议生成失败: {e}")
            state.error = f"[{self.name}] 治疗建议生成失败: {e}"

        return state
