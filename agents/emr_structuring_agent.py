# ============================================================
# 病历结构化 Agent
# ============================================================
"""
按照国家电子病历规范（WS/T 500-2016）自动生成结构化病历。
将实体提取结果转换为标准化的 StructuredEMR 对象。
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from loguru import logger

from agents.base import BaseAgent
from models.schemas import (
    AgentState,
    AllergyRecord,
    AllergySeverity,
    BloodType,
    ChiefComplaint,
    DiagnosisConfidence,
    DiagnosisItem,
    ExamCategory,
    ExamResult,
    FamilyHistory,
    Gender,
    MaritalStatus,
    PastMedicalHistory,
    PatientInfo,
    PersonalHistory,
    PhysicalExam,
    PresentIllness,
    StructuredEMR,
)


class EMRStructuringAgent(BaseAgent):
    """
    病历结构化 Agent。

    功能:
    1. 将实体提取结果映射到标准数据模型
    2. 按照国家电子病历规范格式化
    3. 数据校验和补全
    4. 生成唯一病历编号
    """

    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        return "emr_structuring_agent"

    @property
    def description(self) -> str:
        return "按照国家电子病历规范生成结构化病历"

    @staticmethod
    def _safe_get(data: dict, key: str, default=None):
        """安全获取嵌套字典的值"""
        keys = key.split(".")
        value = data
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k, default)
            else:
                return default
        return value

    @staticmethod
    def _parse_gender(gender_str: Optional[str]) -> Gender:
        """解析性别"""
        if not gender_str:
            return Gender.OTHER
        gender_str = gender_str.strip()
        if gender_str in ("男", "男性", "M", "male"):
            return Gender.MALE
        elif gender_str in ("女", "女性", "F", "female"):
            return Gender.FEMALE
        return Gender.OTHER

    @staticmethod
    def _parse_marital_status(status_str: Optional[str]) -> Optional[MaritalStatus]:
        """解析婚姻状况"""
        if not status_str:
            return None
        status_map = {
            "未婚": MaritalStatus.UNMARRIED,
            "已婚": MaritalStatus.MARRIED,
            "离婚": MaritalStatus.DIVORCED,
            "丧偶": MaritalStatus.WIDOWED,
        }
        return status_map.get(status_str.strip())

    @staticmethod
    def _parse_blood_type(bt_str: Optional[str]) -> Optional[BloodType]:
        """解析血型"""
        if not bt_str:
            return None
        bt_map = {
            "A型": BloodType.A,
            "A": BloodType.A,
            "B型": BloodType.B,
            "B": BloodType.B,
            "AB型": BloodType.AB,
            "AB": BloodType.AB,
            "O型": BloodType.O,
            "O": BloodType.O,
            "不详": BloodType.UNKNOWN,
        }
        return bt_map.get(bt_str.strip())

    @staticmethod
    def _parse_allergy_severity(severity_str: Optional[str]) -> AllergySeverity:
        """解析过敏严重程度"""
        if not severity_str:
            return AllergySeverity.MODERATE
        severity_map = {
            "轻度": AllergySeverity.MILD,
            "中度": AllergySeverity.MODERATE,
            "重度": AllergySeverity.SEVERE,
        }
        return severity_map.get(severity_str.strip(), AllergySeverity.MODERATE)

    @staticmethod
    def _parse_exam_category(category_str: Optional[str]) -> ExamCategory:
        """解析检查类别"""
        if not category_str:
            return ExamCategory.OTHER
        category_map = {
            "实验室检查": ExamCategory.LAB,
            "影像学检查": ExamCategory.IMAGING,
            "病理检查": ExamCategory.PATHOLOGY,
            "功能检查": ExamCategory.FUNCTIONAL,
            "其他": ExamCategory.OTHER,
        }
        return category_map.get(category_str.strip(), ExamCategory.OTHER)

    @staticmethod
    def _parse_diagnosis_confidence(conf_str: Optional[str]) -> DiagnosisConfidence:
        """解析诊断置信度"""
        if not conf_str:
            return DiagnosisConfidence.PROBABLE
        conf_map = {
            "确诊": DiagnosisConfidence.DEFINITIVE,
            "临床诊断": DiagnosisConfidence.PROBABLE,
            "疑似": DiagnosisConfidence.SUSPECTED,
            "鉴别诊断": DiagnosisConfidence.DIFFERENTIAL,
        }
        return conf_map.get(conf_str.strip(), DiagnosisConfidence.PROBABLE)

    def _build_patient_info(self, entities: dict) -> PatientInfo:
        """构建患者基本信息"""
        patient_data = entities.get("patient_info", {})
        return PatientInfo(
            name=patient_data.get("name", "未知"),
            gender=self._parse_gender(patient_data.get("gender")),
            birth_date=patient_data.get("birth_date"),
            age=patient_data.get("age"),
            id_number=patient_data.get("id_number"),
            phone=patient_data.get("phone"),
            marital_status=self._parse_marital_status(patient_data.get("marital_status")),
            occupation=patient_data.get("occupation"),
            address=patient_data.get("address"),
            blood_type=self._parse_blood_type(patient_data.get("blood_type")),
            emergency_contact=patient_data.get("emergency_contact"),
            emergency_phone=patient_data.get("emergency_phone"),
        )

    def _build_chief_complaint(self, entities: dict) -> ChiefComplaint:
        """构建主诉"""
        cc_data = entities.get("chief_complaint", {})
        return ChiefComplaint(
            symptom=cc_data.get("symptom", ""),
            duration=cc_data.get("duration"),
            severity=cc_data.get("severity"),
        )

    def _build_present_illness(self, entities: dict) -> PresentIllness:
        """构建现病史"""
        pi_data = entities.get("present_illness", {})
        return PresentIllness(
            onset=pi_data.get("onset"),
            progression=pi_data.get("progression"),
            associated_symptoms=pi_data.get("associated_symptoms", []),
            aggravating_factors=pi_data.get("aggravating_factors", []),
            relieving_factors=pi_data.get("relieving_factors", []),
            treatment_history=pi_data.get("treatment_history"),
            current_status=pi_data.get("current_status"),
        )

    def _build_past_history(self, entities: dict) -> list[PastMedicalHistory]:
        """构建既往史"""
        history_list = entities.get("past_medical_history", [])
        return [
            PastMedicalHistory(
                disease=item.get("disease", ""),
                diagnosis_date=item.get("diagnosis_date"),
                current_status=item.get("current_status", "未知"),
                treatment=item.get("treatment"),
                notes=item.get("notes"),
            )
            for item in history_list
        ]

    def _build_allergies(self, entities: dict) -> list[AllergyRecord]:
        """构建过敏史"""
        allergy_list = entities.get("allergies", [])
        return [
            AllergyRecord(
                allergen=item.get("allergen", ""),
                allergic_reaction=item.get("allergic_reaction", ""),
                severity=self._parse_allergy_severity(item.get("severity")),
                discovery_date=item.get("discovery_date"),
            )
            for item in allergy_list
        ]

    def _build_family_history(self, entities: dict) -> list[FamilyHistory]:
        """构建家族史"""
        family_list = entities.get("family_history", [])
        return [
            FamilyHistory(
                relationship=item.get("relationship", ""),
                disease=item.get("disease", ""),
                notes=item.get("notes"),
            )
            for item in family_list
        ]

    def _build_personal_history(self, entities: dict) -> Optional[PersonalHistory]:
        """构建个人史"""
        ph_data = entities.get("personal_history", {})
        if not ph_data or not any(ph_data.values()):
            return None
        return PersonalHistory(
            smoking=ph_data.get("smoking"),
            drinking=ph_data.get("drinking"),
            occupation_exposure=ph_data.get("occupation_exposure"),
        )

    def _build_physical_exam(self, entities: dict) -> Optional[PhysicalExam]:
        """构建体格检查"""
        pe_data = entities.get("physical_exam", {})
        if not pe_data:
            return None
        return PhysicalExam(
            vital_signs=pe_data.get("vital_signs", {}),
            general_appearance=pe_data.get("general_appearance"),
            specific_exams=pe_data.get("specific_exams", {}),
        )

    def _build_exam_results(self, entities: dict) -> list[ExamResult]:
        """构建辅助检查"""
        exam_list = entities.get("exam_results", [])
        return [
            ExamResult(
                exam_name=item.get("exam_name", ""),
                category=self._parse_exam_category(item.get("category")),
                exam_date=item.get("exam_date"),
                results=item.get("results", []),
                conclusion=item.get("conclusion"),
            )
            for item in exam_list
        ]

    def _build_diagnoses(self, entities: dict) -> list[DiagnosisItem]:
        """构建诊断列表"""
        diag_list = entities.get("preliminary_diagnoses", [])
        return [
            DiagnosisItem(
                disease_name=item.get("disease_name", ""),
                icd_code=item.get("icd_code"),
                confidence=self._parse_diagnosis_confidence(item.get("confidence")),
                confidence_score=0.0,
                reasoning=None,
                evidence=[],
            )
            for item in diag_list
        ]

    def _generate_emr_id(self) -> str:
        """生成唯一病历编号"""
        now = datetime.now()
        return f"EMR-{now.strftime('%Y%m%d%H%M%S')}-{now.microsecond // 1000:03d}"

    def run(self, state: AgentState) -> AgentState:
        """
        执行病历结构化。

        将 state.extracted_entities 转换为 StructuredEMR 对象。
        """
        if not state.extracted_entities:
            logger.warning("没有实体提取结果，无法进行结构化")
            return state

        logger.info("正在构建结构化电子病历...")

        try:
            entities = state.extracted_entities

            emr = StructuredEMR(
                emr_id=self._generate_emr_id(),
                patient=self._build_patient_info(entities),
                chief_complaint=self._build_chief_complaint(entities),
                present_illness=self._build_present_illness(entities),
                past_medical_history=self._build_past_history(entities),
                allergies=self._build_allergies(entities),
                family_history=self._build_family_history(entities),
                personal_history=self._build_personal_history(entities),
                physical_exam=self._build_physical_exam(entities),
                exam_results=self._build_exam_results(entities),
                diagnoses=self._build_diagnoses(entities),
                raw_text=state.raw_text,
            )

            state.structured_emr = emr
            logger.info(
                f"结构化病历生成完成，病历编号: {emr.emr_id}，"
                f"诊断数: {len(emr.diagnoses)}，检查数: {len(emr.exam_results)}"
            )

        except Exception as e:
            logger.error(f"病历结构化失败: {e}")
            state.error = f"[{self.name}] 病历结构化失败: {e}"

        return state
