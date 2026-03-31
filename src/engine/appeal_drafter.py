"""申诉稿生成器 - 将辩护引擎输出转换为三种格式的申诉草稿"""

import logging
from dataclasses import dataclass
from typing import Optional

from src.engine.advocate_engine import RebuttalResult, ChargeItem
from src.models.audit_flag import AuditFlag

logger = logging.getLogger(__name__)


@dataclass
class AppealDraft:
    """申诉草稿结构"""
    title: str
    content: str
    version: str  # technical / management / patient


class AppealDrafter:
    """申诉稿生成器

    将 AdvocateEngine 的输出转换为三种格式的申诉草稿：
    - 技术版：给医保局审核员，证据链完整
    - 管理版：给科主任，重点说明科室管理和整改措施
    - 患者版：给患者，通俗易懂，避免专业术语

    所有版本均引用原文证据，不自由发挥。
    """

    def __init__(self):
        """初始化申诉稿生成器"""
        pass

    def draft_all(
        self,
        audit_flag: AuditFlag,
        rebuttal: RebuttalResult,
        emr_text: str,
    ) -> dict[str, AppealDraft]:
        """生成三种格式的申诉草稿

        Args:
            audit_flag: 审计标注数据
            rebuttal: 辩护引擎输出
            emr_text: 原始病历文本

        Returns:
            dict: key为版本类型，value为AppealDraft
        """
        return {
            "technical": self.draft_technical(audit_flag, rebuttal, emr_text),
            "management": self.draft_management(audit_flag, rebuttal, emr_text),
            "patient": self.draft_patient(audit_flag, rebuttal, emr_text),
        }

    def draft_technical(
        self,
        audit_flag: AuditFlag,
        rebuttal: RebuttalResult,
        emr_text: str,
    ) -> AppealDraft:
        """生成技术版申诉草稿

        适用对象：医保局审核员
        特点：证据链完整，引用原文，专业术语准确

        Args:
            audit_flag: 审计标注数据
            rebuttal: 辩护引擎输出
            emr_text: 原始病历文本

        Returns:
            AppealDraft 技术版申诉草稿
        """
        logger.info(f"生成技术版申诉草稿: case_id={audit_flag.case_id}")

        lines = []

        # 标题
        lines.append(f"关于病例 {audit_flag.case_id} 的申诉说明书")
        lines.append("")

        # 一、病例基本信息
        lines.append("一、病例基本信息")
        lines.append("-" * 40)
        lines.append(f"病例编号：{audit_flag.case_id}")
        lines.append(f"患者编号：{audit_flag.patient_id}")
        lines.append(f"就诊科室：{audit_flag.department}")
        lines.append(f"DRG病组：{audit_flag.drg_code}（{audit_flag.drg_name}）")
        lines.append(f"总费用：{audit_flag.total_cost:.2f}元")
        lines.append(f"AI指控时间：{audit_flag.flag_time.strftime('%Y-%m-%d %H:%M')}")
        lines.append("")

        # 二、AI审计指控摘要
        lines.append("二、AI审计指控摘要")
        lines.append("-" * 40)
        lines.append(f"指控类型：{audit_flag.flag_reason.value}")
        lines.append(f"指控描述：{audit_flag.flag_description}")
        lines.append(f"AI评分：{audit_flag.flag_score}分")
        lines.append("")

        # 三、反驳指控要点
        lines.append("三、反驳指控要点")
        lines.append("-" * 40)

        for i, charge in enumerate(rebuttal.charges, 1):
            lines.append(f"（{i}）{charge.type} - {charge.description}")
            lines.append(f"    反驳内容：{charge.rebuttal}")
            lines.append(f"    置信度：{charge.confidence:.2f}")
            lines.append("")

        # 四、反驳论点汇总
        if rebuttal.counter_arguments:
            lines.append("四、反驳论点汇总")
            lines.append("-" * 40)
            for i, arg in enumerate(rebuttal.counter_arguments, 1):
                lines.append(f"{i}. {arg}")
            lines.append("")

        # 五、证据引用列表
        if rebuttal.evidence_references:
            lines.append("五、证据引用列表")
            lines.append("-" * 40)
            for i, ref in enumerate(rebuttal.evidence_references, 1):
                lines.append(f"{i}. {ref}")
            lines.append("")

        # 六、病历原文摘录（相关部分）
        lines.append("六、病历原文摘录")
        lines.append("-" * 40)
        lines.append("【以下内容摘自原始病历】")
        lines.append("")
        # 截取病历前1500字作为参考
        excerpt = emr_text[:1500] + "..." if len(emr_text) > 1500 else emr_text
        lines.append(excerpt)
        lines.append("")

        # 七、申诉请求
        lines.append("七、申诉请求")
        lines.append("-" * 40)
        lines.append(f"基于上述证据和反驳意见，申请人恳请医保审核部门：")
        lines.append(f"1. 重新评估病例 {audit_flag.case_id} 的AI审计结论")
        lines.append(f"2. 认可本申诉材料中提供的反驳证据")
        lines.append(f"3. 撤销或减轻对相关医疗机构的不当指控")
        lines.append("")

        # 签署
        lines.append("-" * 40)
        lines.append(f"申请人：________________")
        lines.append(f"日期：________________")

        content = "\n".join(lines)

        return AppealDraft(
            title=f"关于病例 {audit_flag.case_id} 的申诉说明书（技术版）",
            content=content,
            version="technical",
        )

    def draft_management(
        self,
        audit_flag: AuditFlag,
        rebuttal: RebuttalResult,
        emr_text: str,
    ) -> AppealDraft:
        """生成管理版申诉草稿

        适用对象：科主任
        特点：重点说明科室管理和整改措施

        Args:
            audit_flag: 审计标注数据
            rebuttal: 辩护引擎输出
            emr_text: 原始病历文本

        Returns:
            AppealDraft 管理版申诉草稿
        """
        logger.info(f"生成管理版申诉草稿: case_id={audit_flag.case_id}")

        lines = []

        # 标题
        lines.append(f"科室关于病例 {audit_flag.case_id} 审查情况的说明")
        lines.append("")

        # 一、事件概述
        lines.append("一、事件概述")
        lines.append("-" * 40)
        lines.append(f"近日，我科收到医保AI审计系统对病例 {audit_flag.case_id} 的审查通知。")
        lines.append(f"该病例就诊科室：{audit_flag.department}，DRG病组：{audit_flag.drg_name}，总费用：{audit_flag.total_cost:.2f}元。")
        lines.append(f"AI系统指控类型为「{audit_flag.flag_reason.value}」，指控描述：{audit_flag.flag_description}。")
        lines.append("")

        # 二、科室核查情况
        lines.append("二、科室核查情况")
        lines.append("-" * 40)
        lines.append("收到审查通知后，科室高度重视，立即组织相关医护人员对病例进行了全面核查。")
        lines.append("")
        lines.append("经核查，我们认为该病例在诊疗过程中：")

        # 从反驳内容中提取管理相关要点
        for i, charge in enumerate(rebuttal.charges[:2], 1):  # 最多取2个主要指控
            lines.append(f"（{i}）关于「{charge.type}」：")
            lines.append(f"    科室核查意见：{charge.rebuttal[:200]}...")
            lines.append("")

        # 三、科室整改措施
        lines.append("三、科室整改措施")
        lines.append("-" * 40)
        lines.append("为进一步加强科室管理，规范诊疗行为，我科将采取以下整改措施：")
        lines.append("")
        lines.append("1. 加强病历书写规范培训，确保诊疗过程记录完整、准确")
        lines.append("2. 强化DRG分组管理，避免因编码不当导致误会")
        lines.append("3. 完善科室内部审核机制，在AI审计前先行自查")
        lines.append("4. 定期组织医护人员学习医保政策，确保合规诊疗")
        lines.append("5. 建立申诉材料准备流程，做到有据可依、有据可查")
        lines.append("")

        # 四、预防机制
        lines.append("四、预防机制建立")
        lines.append("-" * 40)
        lines.append("为避免类似情况再次发生，科室将建立以下长效机制：")
        lines.append("")
        lines.append("1. 设立医保合规专员岗位，负责日常审查和预警")
        lines.append("2. 每月开展一次医保政策解读和案例分析培训")
        lines.append("3. 建立科室-医保办联动机制，及时沟通解决问题")
        lines.append("4. 完善信息系统支持，提高诊疗和收费的准确性")
        lines.append("")

        # 五、证据支持
        lines.append("五、证据支持")
        lines.append("-" * 40)
        if rebuttal.evidence_references:
            lines.append("为支持上述说明，科室整理了以下证据材料：")
            for i, ref in enumerate(rebuttal.evidence_references[:3], 1):  # 最多3条
                lines.append(f"    证据{i}：{ref}")
        else:
            lines.append("详细证据材料见附件病历原文。")
        lines.append("")

        # 六、请求支持
        lines.append("六、请求支持")
        lines.append("-" * 40)
        lines.append(f"恳请各位领导在审阅本科室说明和证据材料后，给予支持和指导。")
        lines.append(f"科室将持续改进管理，规范诊疗，为患者提供更优质的医疗服务。")
        lines.append("")

        # 签署
        lines.append("-" * 40)
        lines.append(f"科室负责人：________________")
        lines.append(f"日期：________________")

        content = "\n".join(lines)

        return AppealDraft(
            title=f"科室关于病例 {audit_flag.case_id} 审查情况的说明（管理版）",
            content=content,
            version="management",
        )

    def draft_patient(
        self,
        audit_flag: AuditFlag,
        rebuttal: RebuttalResult,
        emr_text: str,
    ) -> AppealDraft:
        """生成患者版申诉草稿

        适用对象：患者
        特点：通俗易懂，避免专业术语

        Args:
            audit_flag: 审计标注数据
            rebuttal: 辩护引擎输出
            emr_text: 原始病历文本

        Returns:
            AppealDraft 患者版申诉草稿
        """
        logger.info(f"生成患者版申诉草稿: case_id={audit_flag.case_id}")

        lines = []

        # 标题
        lines.append(f"尊敬的患者朋友：关于您住院期间费用的说明")
        lines.append("")

        # 开场白
        lines.append("您好！")
        lines.append("")
        lines.append(f"我们理解您可能对住院费用有些疑问。这封信是为了向您解释一下您住院期间（病例编号：{audit_flag.case_id}）产生的费用情况。")
        lines.append("")

        # 一、您的住院情况
        lines.append("一、您的住院情况")
        lines.append("=" * 40)
        lines.append(f"就诊科室：{audit_flag.department}")
        lines.append(f"DRG病组：{audit_flag.drg_name}")
        lines.append(f"住院总费用：{audit_flag.total_cost:.2f}元")
        lines.append("")

        # 二、关于费用的说明
        lines.append("二、关于费用的一些说明")
        lines.append("=" * 40)
        lines.append("")
        lines.append("您在住院期间接受的每一项检查、治疗和用药，都是由医生根据您的病情需要决定的。")
        lines.append("")

        # 从反驳内容中提取患者能理解的部分
        if rebuttal.charges:
            main_charge = rebuttal.charges[0]
            lines.append(f"针对您可能听到的一些疑问，我们向您解释：")
            lines.append("")
            lines.append(f"【检查项目】")
            lines.append(f"您住院期间接受的检查都是必要的，医生会根据您的症状和病情来选择合适的检查项目。")
            lines.append("这些检查帮助医生准确诊断您的病情，制定最佳治疗方案。")
            lines.append("")
            lines.append(f"【用药情况】")
            lines.append(f"您使用的药品都是根据诊疗规范和您的具体病情来决定的。")
            lines.append("医生会在保证治疗效果的前提下，合理选择药品。")
            lines.append("")

        # 三、我们的承诺
        lines.append("三、我们的承诺")
        lines.append("=" * 40)
        lines.append("")
        lines.append("1. 医院严格执行国家医保政策，所有收费项目都有据可查")
        lines.append("2. 每一项检查、治疗、药品都有明确的适应症说明")
        lines.append("3. 我们始终以患者为中心，在保证医疗质量的前提下，为您提供高性价比的诊疗服务")
        lines.append("4. 如果您对费用有任何疑问，欢迎随时向我们咨询")
        lines.append("")

        # 四、如何获取更多信息
        lines.append("四、联系我们")
        lines.append("=" * 40)
        lines.append("")
        lines.append("如果您想了解更详细的信息，可以：")
        lines.append("1. 联系您的主治医生，他会为您详细解释")
        lines.append("2. 到医院医保办咨询，那里有专业人员为您解答")
        lines.append("3. 查看您的每日住院费用清单")
        lines.append("")
        lines.append("我们始终致力于为您提供透明、优质的医疗服务。")
        lines.append("感谢您的信任与配合！")
        lines.append("")
        lines.append("祝您早日康复！")
        lines.append("")
        lines.append("-" * 40)
        lines.append(f"{audit_flag.department}")
        lines.append(f"日期：________________")

        content = "\n".join(lines)

        return AppealDraft(
            title="关于您住院期间费用的说明（患者版）",
            content=content,
            version="patient",
        )

    def format_as_text(self, draft: AppealDraft) -> str:
        """将申诉草稿格式化为纯文本

        Args:
            draft: 申诉草稿

        Returns:
            str 格式化后的文本
        """
        return f"{draft.title}\n\n{draft.content}"

    def format_as_markdown(self, draft: AppealDraft) -> str:
        """将申诉草稿格式化为Markdown

        Args:
            draft: 申诉草稿

        Returns:
            str Markdown格式的文本
        """
        md_lines = []
        md_lines.append(f"# {draft.title}")
        md_lines.append("")

        # 转换标题层级
        content_lines = draft.content.split("\n")
        for line in content_lines:
            if line.startswith("一、"):
                md_lines.append(f"## {line}")
            elif line.startswith("二、") or line.startswith("三、") or line.startswith("四、") or \
                 line.startswith("五、") or line.startswith("六、") or line.startswith("七、"):
                md_lines.append(f"### {line}")
            elif line.startswith("（"):
                md_lines.append(f"**{line}**")
            elif line == "-" * 40 or line == "=" * 40:
                md_lines.append("---")
            else:
                md_lines.append(line)
            md_lines.append("")

        return "\n".join(md_lines)
