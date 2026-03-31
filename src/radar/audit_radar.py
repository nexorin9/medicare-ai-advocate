"""指控解析器 - 解析AI审计标注，生成指控摘要"""
import logging
from dataclasses import dataclass
from typing import Optional

from src.models.audit_flag import AuditFlag, FlagReason

logger = logging.getLogger(__name__)


# 指控关键词映射：指控类型 -> 关键词列表
FLAG_KEYWORDS = {
    FlagReason.EXCESSIVE_EXAM: [
        "检查项目过多", "过度检查", "套餐式检查", "重复检查",
        "无指征检查", "检查费用过高", "大包围检查", "广覆盖检查"
    ],
    FlagReason.FRAGMENTED_HOSPITALIZATION: [
        "分解住院", "分解次数", "短期再入院", "重复入院",
        "挂床", "分解处方", "门诊转住院"
    ],
    FlagReason.CODE_UPGRADING: [
        "编码高套", "升级编码", "高套", "主诊断不符",
        "手术操作编码错误", "诊断升级", "病历与编码不符"
    ],
    FlagReason.MEDICATION_ANOMALY: [
        "用药异常", "用药不合理", "药品滥用", "无指征用药",
        "用药剂量过大", "联合用药不当", "用药与诊断不符"
    ],
    FlagReason.MATERIAL_FRAUD: [
        "耗材虚报", "耗材违规", "耗材计费错误", "虚记耗材",
        "耗材数量不符", "高值耗材滥用", "耗材与手术不符"
    ],
}

# 指控严重度评分：指控类型 -> (基础分, 最高分)
FLAG_SEVERITY_SCALE = {
    FlagReason.EXCESSIVE_EXAM: (0.3, 0.7),
    FlagReason.FRAGMENTED_HOSPITALIZATION: (0.5, 0.9),
    FlagReason.CODE_UPGRADING: (0.4, 0.85),
    FlagReason.MEDICATION_ANOMALY: (0.35, 0.75),
    FlagReason.MATERIAL_FRAUD: (0.45, 0.8),
}

# 指控摘要模板：指控类型 -> 模板字符串
FLAG_SUMMARY_TEMPLATES = {
    FlagReason.EXCESSIVE_EXAM: (
        "【过度检查指控】\n"
        "病例编号：{case_id}\n"
        "科室：{department}\n"
        "DRG病组：{drg_code}（{drg_name}）\n"
        "总费用：{total_cost:.2f}元\n"
        "AI标注分数：{flag_score:.2f}\n"
        "指控描述：{flag_description}\n"
        "系统检测到该病例存在检查项目过多或重复检查的疑似违规行为，"
        "涉及总费用{total_cost:.2f}元，需要提供检查项目的临床指征说明。"
    ),
    FlagReason.FRAGMENTED_HOSPITALIZATION: (
        "【分解住院指控】\n"
        "病例编号：{case_id}\n"
        "科室：{department}\n"
        "DRG病组：{drg_code}（{drg_name}）\n"
        "总费用：{total_cost:.2f}元\n"
        "AI标注分数：{flag_score:.2f}\n"
        "指控描述：{flag_description}\n"
        "系统检测到该病例存在分解住院的疑似违规行为，"
        "短期内多次入院或出院后短期内再次入院，疑似通过分解住院增加医保结算。"
    ),
    FlagReason.CODE_UPGRADING: (
        "【编码高套指控】\n"
        "病例编号：{case_id}\n"
        "科室：{department}\n"
        "DRG病组：{drg_code}（{drg_name}）\n"
        "总费用：{total_cost:.2f}元\n"
        "AI标注分数：{flag_score:.2f}\n"
        "指控描述：{flag_description}\n"
        "系统检测到该病例存在编码高套的疑似违规行为，"
        "实际诊断或手术操作与病案首页填写的DRG病组不符，疑似通过升级编码获取更高医保结算。"
    ),
    FlagReason.MEDICATION_ANOMALY: (
        "【用药异常指控】\n"
        "病例编号：{case_id}\n"
        "科室：{department}\n"
        "DRG病组：{drg_code}（{drg_name}）\n"
        "总费用：{total_cost:.2f}元\n"
        "AI标注分数：{flag_score:.2f}\n"
        "指控描述：{flag_description}\n"
        "系统检测到该病例存在用药异常的疑似违规行为，"
        "药品使用与诊断不符、剂量过大或存在配伍禁忌，需要提供用药合理性说明。"
    ),
    FlagReason.MATERIAL_FRAUD: (
        "【耗材虚报指控】\n"
        "病例编号：{case_id}\n"
        "科室：{department}\n"
        "DRG病组：{drg_code}（{drg_name}）\n"
        "总费用：{total_cost:.2f}元\n"
        "AI标注分数：{flag_score:.2f}\n"
        "指控描述：{flag_description}\n"
        "系统检测到该病例存在耗材虚报的疑似违规行为，"
        "耗材使用数量或规格与手术操作不符，需要提供耗材使用的合理性说明。"
    ),
}


@dataclass
class ChargeSummary:
    """指控摘要数据结构"""
    case_id: str
    charge_type: str
    charge_type_code: FlagReason
    keywords: list[str]
    summary_text: str
    severity_score: float
    severity_level: str  # "低", "中", "高", "极高"


class AuditRadar:
    """指控解析器"""

    def __init__(self):
        """初始化指控解析器"""
        self.flag_keywords = FLAG_KEYWORDS
        self.severity_scale = FLAG_SEVERITY_SCALE
        self.summary_templates = FLAG_SUMMARY_TEMPLATES

    def parse_flag(self, audit_flag: AuditFlag) -> list[str]:
        """
        解析指控，提取指控关键词

        Args:
            audit_flag: 审计标注数据

        Returns:
            匹配到的指控关键词列表
        """
        flag_reason = audit_flag.flag_reason
        keywords = self.flag_keywords.get(flag_reason, [])
        return keywords

    def summarize_charge(self, audit_flag: AuditFlag) -> str:
        """
        生成指控摘要文本（用于LLM输入）

        Args:
            audit_flag: 审计标注数据

        Returns:
            格式化的指控摘要文本
        """
        template = self.summary_templates.get(
            audit_flag.flag_reason,
            "【未知指控】\n病例编号：{case_id}\n科室：{department}\n"
        )
        return template.format(
            case_id=audit_flag.case_id,
            department=audit_flag.department,
            drg_code=audit_flag.drg_code,
            drg_name=audit_flag.drg_name,
            total_cost=audit_flag.total_cost,
            flag_score=audit_flag.flag_score,
            flag_description=audit_flag.flag_description,
        )

    def get_severity_score(self, audit_flag: AuditFlag) -> tuple[float, str]:
        """
        计算指控严重度评分

        Args:
            audit_flag: 审计标注数据

        Returns:
            (严重度分数, 严重度等级)
            分数范围 0-1，等级为 "低"/"中"/"高"/"极高"
        """
        flag_reason = audit_flag.flag_reason
        base_score, max_score = self.severity_scale.get(
            flag_reason, (0.3, 0.7)
        )

        # AI标注分数范围通常是0-1，将0-1映射到(基础分, 最高分)
        ai_score = audit_flag.flag_score
        if ai_score <= 0:
            severity = base_score
        elif ai_score >= 1:
            severity = max_score
        else:
            # 线性插值
            severity = base_score + (max_score - base_score) * ai_score

        # 确定严重度等级
        if severity < 0.35:
            level = "低"
        elif severity < 0.55:
            level = "中"
        elif severity < 0.75:
            level = "高"
        else:
            level = "极高"

        return round(severity, 2), level

    def analyze(self, audit_flag: AuditFlag) -> ChargeSummary:
        """
        完整分析审计标注，返回指控摘要

        Args:
            audit_flag: 审计标注数据

        Returns:
            ChargeSummary 指控摘要数据结构
        """
        keywords = self.parse_flag(audit_flag)
        summary_text = self.summarize_charge(audit_flag)
        severity_score, severity_level = self.get_severity_score(audit_flag)

        return ChargeSummary(
            case_id=audit_flag.case_id,
            charge_type=audit_flag.flag_reason.value,
            charge_type_code=audit_flag.flag_reason,
            keywords=keywords,
            summary_text=summary_text,
            severity_score=severity_score,
            severity_level=severity_level,
        )
