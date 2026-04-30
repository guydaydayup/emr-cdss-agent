# ============================================================
# 示例测试 - 文本病历处理
# ============================================================
"""
演示如何使用 Agent 系统处理文本病历。
"""

import asyncio
import json

from models.schemas import AgentState
from services.orchestrator import AgentOrchestrator, PipelineStep


# 示例病历文本
SAMPLE_EMR_TEXT = """
门诊病历

姓名：张三    性别：男    年龄：52岁    就诊日期：2024-03-15

主诉：反复头痛、头晕3年，加重1周。

现病史：
患者3年前无明显诱因出现头痛、头晕，呈间歇性发作，多在情绪激动或劳累后出现。
头痛以双侧颞部为主，呈胀痛，每次持续数小时至1天不等。
近1周头痛加重，伴有视物模糊、心悸。
未规律服药治疗。

既往史：
高血压病史3年，间断服用硝苯地平缓释片，未规律监测血压。
2型糖尿病病史1年，口服二甲双胍500mg tid。
否认心脏病、脑血管病史。

过敏史：
青霉素过敏（皮疹）。

个人史：
吸烟20年，每日约20支。偶尔饮酒。

家族史：
父亲有高血压病史，母亲有糖尿病病史。

体格检查：
体温：36.5℃  脉搏：88次/分  呼吸：18次/分  血压：165/100mmHg
神志清楚，心肺听诊未见明显异常。双下肢无水肿。

辅助检查：
血常规：白细胞 6.5×10⁹/L，血红蛋白 142g/L，血小板 210×10⁹/L
空腹血糖：8.2mmol/L（参考值：3.9-6.1mmol/L）↑
糖化血红蛋白（HbA1c）：7.8%（参考值：<6.0%）↑
血脂：总胆固醇 5.8mmol/L（参考值：<5.2mmol/L）↑
      低密度脂蛋白 3.6mmol/L（参考值：<3.4mmol/L）↑
      甘油三酯 2.1mmol/L（参考值：<1.7mmol/L）↑
肝功能：ALT 28U/L，AST 25U/L
肾功能：肌酐 85μmol/L，尿素氮 5.2mmol/L
尿常规：蛋白（-），糖（+）
心电图：窦性心律，左心室高电压
"""


async def main():
    """主函数"""
    print("=" * 60)
    print("  电子病历结构化与临床辅助决策 Agent 系统 - 演示")
    print("=" * 60)
    print()

    # 创建编排器
    orchestrator = AgentOrchestrator()

    # 打印流水线信息
    info = orchestrator.get_pipeline_info()
    print(f"流水线步骤（共 {info['total_steps']} 步）：")
    for step in info["steps"]:
        print(f"  {step['name']}: {step['description']}")
    print()

    # 设置进度回调
    def progress_callback(step, status, message):
        icon = "✅" if status == "completed" else "🔄" if status == "running" else "❌"
        print(f"  {icon} [{step}] {message}")

    orchestrator.set_progress_callback(progress_callback)

    # 构建初始状态
    state = AgentState(raw_text=SAMPLE_EMR_TEXT)

    # 执行完整流水线
    print("开始处理病历...")
    print()

    state = await orchestrator.run_full_pipeline(state)

    # 输出结果
    print()
    print("=" * 60)
    print("  处理结果")
    print("=" * 60)

    if state.structured_emr:
        emr = state.structured_emr

        print(f"\n📋 病历编号: {emr.emr_id}")
        print(f"👤 患者: {emr.patient.name}，{emr.patient.gender.value}，{emr.patient.age}")
        print(f"🩺 主诉: {emr.chief_complaint.symptom}")

        print(f"\n🔍 诊断结果（共 {len(emr.diagnoses)} 个）：")
        for i, diag in enumerate(emr.diagnoses, 1):
            print(f"  {i}. {diag.disease_name}")
            print(f"     置信度: {diag.confidence_score:.2f} ({diag.confidence.value})")
            if diag.reasoning:
                print(f"     依据: {diag.reasoning[:100]}...")

        if emr.treatment_plans:
            print(f"\n💊 治疗方案（共 {len(emr.treatment_plans)} 个）：")
            for plan in emr.treatment_plans:
                print(f"  【{plan.plan_name}】- {plan.target_disease}")
                for med in plan.medications:
                    print(f"    💊 {med.drug_name} {med.dosage} {med.frequency} {med.route.value}")
                    if med.notes:
                        print(f"       ⚠️ {med.notes}")
                if plan.non_pharmacological:
                    print(f"    🏃 非药物治疗: {'; '.join(plan.non_pharmacological)}")
                if plan.follow_up:
                    print(f"    📅 随访: {plan.follow_up}")

        if emr.matched_guidelines:
            print(f"\n📚 匹配指南（共 {len(emr.matched_guidelines)} 个）：")
            for guide in emr.matched_guidelines:
                print(f"  📖 {guide.title} (相关度: {guide.relevance_score:.2f})")

    if state.error:
        print(f"\n⚠️ 错误信息: {state.error}")

    print()
    print("=" * 60)
    print("  演示完成")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
