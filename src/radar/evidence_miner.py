"""证据挖掘器 - 从病历文本中挖掘反驳证据"""
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from src.models.audit_flag import FlagReason

logger = logging.getLogger(__name__)


class EvidenceType(Enum):
    """证据类型"""
    POSITIVE = "positive"  # 正向证据：反驳指控
    NEGATIVE = "negative"  # 反向证据：支持指控


@dataclass
class Evidence:
    """证据结构"""
    evidence_text: str  # 证据文本片段
    source_location: str  # 来源位置，如 "【辅助检查】"
    evidence_type: EvidenceType  # 证据类型
    confidence: float  # 置信度 0-1
    keywords: list[str]  # 触发关键词
    charge_type: FlagReason  # 对应的指控类型


# 各指控类型的证据挖掘规则
class EvidenceRules:
    """证据挖掘规则配置"""

    # 过度检查 - 正向证据关键词（反驳指控）
    EXCESSIVE_EXAM_POSITIVE = {
        "keywords": [
            # 检查有阳性结果的关键词
            "异常", "阳性", "增高", "减低", "升高", "降低",
            "未见", "未见明显", "可疑", "疑似", "待查", "待排除",
            "建议", "进一步", "复查", "随访",
            # 具体阳性发现
            "结石", "炎症", "肿瘤", "占位", "梗阻", "狭窄",
            "心律失常", "早搏", "传导阻滞", "ST-T改变",
            "感染", "积液", "水肿", "钙化",
        ],
        "location_priority": ["【辅助检查】", "【体格检查】", "【诊疗经过】", "【现病史】"]
    }

    # 过度检查 - 反向证据关键词（支持指控）
    EXCESSIVE_EXAM_NEGATIVE = {
        "keywords": [
            "正常", "阴性", "未见异常", "大致正常",
            "无明显诱因", "无特异", "无法解释",
        ],
        "location_priority": ["【辅助检查】", "【体格检查】"]
    }

    # 分解住院 - 正向证据
    FRAGMENTED_HOSP_POSITIVE = {
        "keywords": [
            # 再次入院有合理原因
            "并发症", "术后并发症", "感染", "发热", "切口愈合不良",
            "病情加重", "再次出现", "突发", "急骤",
            "转入", "转科", "进一步治疗",
            "不同诊断", "新发", "另一",
            # 医学必要性
            "指征", "适应症", "必要", "需要继续",
        ],
        "location_priority": ["【主诉】", "【现病史】", "【入院诊断】", "【诊疗经过】"]
    }

    # 分解住院 - 反向证据
    FRAGMENTED_HOSP_NEGATIVE = {
        "keywords": [
            # 计划性/无理由再次入院
            "常规", "复诊", "预约", "复查",
            "无不适", "症状缓解", "病情稳定",
            "要求", "主动", "自愿",
        ],
        "location_priority": ["【主诉】", "【现病史】"]
    }

    # 编码高套 - 正向证据
    CODE_UPGRADE_POSITIVE = {
        "keywords": [
            # 诊断与编码匹配
            "符合", "诊断为", "确诊", "明确诊断",
            "手术顺利", "手术成功", "根治", "治愈",
            "符合手术指征", "有手术适应症",
            "复杂", "高难度", "危重",
            "多学科", "会诊", "疑难",
            "抢救", "监护", "危重护理",
        ],
        "location_priority": ["【入院诊断】", "【出院诊断】", "【诊疗经过】", "【手术记录】"]
    }

    # 编码高套 - 反向证据
    CODE_UPGRADE_NEGATIVE = {
        "keywords": [
            # 诊断与编码不匹配
            "不符", "不典型", "待排除", "可疑",
            "简单", "常规", "普通",
            "未做", "未行", "拒绝",
        ],
        "location_priority": ["【入院诊断】", "【出院诊断】", "【主诉】"]
    }

    # 用药异常 - 正向证据
    MEDICATION_POSITIVE = {
        "keywords": [
            # 用药有合理依据
            "有指征", "适应症", "对症", "病因治疗",
            "用法", "用量", "医嘱", "处方",
            "联合", "协同", "必要", "需要",
            "肝肾功能正常", "无禁忌", "耐受",
            "血糖控制", "血压控制", "指标改善",
            "过敏", "皮试", "阴性",
        ],
        "location_priority": ["【诊疗经过】", "【辅助检查】", "【入院诊断】"]
    }

    # 用药异常 - 反向证据
    MEDICATION_NEGATIVE = {
        "keywords": [
            # 用药存在异常
            "无指征", "无适应症", "禁忌", "禁用",
            "不当", "过量", "超量", "加倍",
            "配伍禁忌", "相互作用", "不良反应",
            "肾损害", "肝损害", "副作用",
        ],
        "location_priority": ["【诊疗经过】", "【辅助检查】", "【主诉】"]
    }

    # 耗材虚报 - 正向证据
    MATERIAL_POSITIVE = {
        "keywords": [
            # 耗材使用合理
            "手术顺利", "手术成功", "使用", "应用",
            "一次性", "灭菌", "消毒", "无菌",
            "规格", "型号", "符合", "匹配",
            "必要", "需要", "指征",
            "清点", "核对", "记录",
        ],
        "location_priority": ["【诊疗经过】", "【手术记录】"]
    }

    # 耗材虚报 - 反向证据
    MATERIAL_NEGATIVE = {
        "keywords": [
            # 耗材可能虚报
            "未用", "未使用", "未记录", "不详",
            "过量", "多余", "浪费",
            "不符", "不匹配", "错误",
        ],
        "location_priority": ["【诊疗经过】", "【手术记录】", "【辅助检查】"]
    }


class EvidenceMiner:
    """证据挖掘器

    从病历文本中挖掘与指控方向相反的证据片段。
    使用关键词匹配 + 正则表达式抽取关键医疗事实。
    """

    def __init__(self):
        self.rules = EvidenceRules()

    def mine_evidence(
        self, emr_text: str, charge_type: FlagReason
    ) -> list[Evidence]:
        """
        挖掘证据

        Args:
            emr_text: 病历文本
            charge_type: 指控类型

        Returns:
            Evidence 列表，按置信度降序排列
        """
        evidence_list: list[Evidence] = []

        # 获取对应指控类型的规则
        positive_rule, negative_rule = self._get_rules(charge_type)

        if positive_rule:
            positive_evidence = self._extract_evidence(
                emr_text, positive_rule, EvidenceType.POSITIVE, charge_type
            )
            evidence_list.extend(positive_evidence)

        if negative_rule:
            negative_evidence = self._extract_evidence(
                emr_text, negative_rule, EvidenceType.NEGATIVE, charge_type
            )
            evidence_list.extend(negative_evidence)

        # 按置信度降序排列
        evidence_list.sort(key=lambda x: x.confidence, reverse=True)

        return evidence_list

    def _get_rules(
        self, charge_type: FlagReason
    ) -> tuple[Optional[dict], Optional[dict]]:
        """获取指定指控类型的证据规则"""
        rules_map = {
            FlagReason.EXCESSIVE_EXAM: (
                self.rules.EXCESSIVE_EXAM_POSITIVE,
                self.rules.EXCESSIVE_EXAM_NEGATIVE,
            ),
            FlagReason.FRAGMENTED_HOSPITALIZATION: (
                self.rules.FRAGMENTED_HOSP_POSITIVE,
                self.rules.FRAGMENTED_HOSP_NEGATIVE,
            ),
            FlagReason.CODE_UPGRADING: (
                self.rules.CODE_UPGRADE_POSITIVE,
                self.rules.CODE_UPGRADE_NEGATIVE,
            ),
            FlagReason.MEDICATION_ANOMALY: (
                self.rules.MEDICATION_POSITIVE,
                self.rules.MEDICATION_NEGATIVE,
            ),
            FlagReason.MATERIAL_FRAUD: (
                self.rules.MATERIAL_POSITIVE,
                self.rules.MATERIAL_NEGATIVE,
            ),
        }
        return rules_map.get(charge_type, (None, None))

    def _extract_evidence(
        self,
        emr_text: str,
        rule: dict,
        evidence_type: EvidenceType,
        charge_type: FlagReason,
    ) -> list[Evidence]:
        """从病历文本中提取证据"""
        evidence_list: list[Evidence] = []
        keywords = rule["keywords"]
        location_priority = rule["location_priority"]

        # 按优先级分割病历文本
        sections = self._split_sections(emr_text)

        for location, section_text in sections:
            if not section_text or len(section_text.strip()) < 5:
                continue

            # 在每个章节中搜索关键词
            for keyword in keywords:
                # 不区分大小写匹配
                pattern = re.escape(keyword)
                matches = list(re.finditer(pattern, section_text))

                for match in matches:
                    # 获取包含关键词的上下文句子
                    context = self._get_sentence_context(
                        section_text, match.start(), match.end()
                    )

                    if len(context) < 10:  # 跳过太短的上下文
                        continue

                    # 计算置信度
                    confidence = self._calculate_confidence(
                        context, keyword, location, location_priority, evidence_type
                    )

                    # 避免重复证据
                    if not self._is_duplicate(evidence_list, context):
                        evidence_list.append(Evidence(
                            evidence_text=context,
                            source_location=location,
                            evidence_type=evidence_type,
                            confidence=confidence,
                            keywords=[keyword],
                            charge_type=charge_type,
                        ))

        return evidence_list

    def _split_sections(self, emr_text: str) -> list[tuple[str, str]]:
        """分割病历文本为章节"""
        sections = []
        section_headers = [
            "【主诉】", "【现病史】", "【既往史】", "【体格检查】",
            "【辅助检查】", "【入院诊断】", "【诊疗经过】",
            "【出院诊断】", "【手术记录】", "【出院小结】"
        ]

        # 找到所有章节标题的位置
        header_positions = []
        for header in section_headers:
            pos = emr_text.find(header)
            if pos != -1:
                header_positions.append((pos, header))

        # 按位置排序
        header_positions.sort(key=lambda x: x[0])

        # 提取每个章节的内容
        for i, (pos, header) in enumerate(header_positions):
            # 章节内容：从标题开始到下一个标题之前
            if i < len(header_positions) - 1:
                next_pos = header_positions[i + 1][0]
                content = emr_text[pos + len(header):next_pos].strip()
            else:
                content = emr_text[pos + len(header):].strip()

            sections.append((header, content))

        return sections

    def _get_sentence_context(
        self, text: str, start: int, end: int, context_chars: int = 30
    ) -> str:
        """获取匹配的上下文句子"""
        # 向前查找句子开始
        sentence_start = start
        for _ in range(context_chars):
            if sentence_start <= 0:
                break
            if text[sentence_start - 1] in "。！？\n":
                break
            sentence_start -= 1

        # 向后查找句子结束
        sentence_end = end
        for _ in range(context_chars):
            if sentence_end >= len(text):
                break
            if text[sentence_end] in "。！？\n":
                sentence_end += 1
                break
            sentence_end += 1

        return text[sentence_start:sentence_end].strip()

    def _calculate_confidence(
        self,
        context: str,
        keyword: str,
        location: str,
        location_priority: list[str],
        evidence_type: EvidenceType,
    ) -> float:
        """计算证据置信度"""
        confidence = 0.5  # 基础置信度

        # 位置权重：优先位置的证据置信度更高
        if location in location_priority:
            priority_index = location_priority.index(location)
            # 越靠前的位置权重越高
            location_weight = 1.0 - (priority_index * 0.15)
            confidence += location_weight * 0.2

        # 关键词匹配密度
        context_lower = context.lower()
        keyword_count = sum(
            1 for kw in location_priority[0].split() if kw in context_lower
        )
        confidence += min(keyword_count * 0.05, 0.15)

        # 证据类型调整
        if evidence_type == EvidenceType.POSITIVE:
            # 正向证据：带具体数值的更可信
            if re.search(r"[\d\.]+", context):
                confidence += 0.1
            # 有"符合""诊断"等词的更可信
            if any(word in context for word in ["符合", "诊断", "明确", "证实"]):
                confidence += 0.1
        else:
            # 反向证据：描述模糊的更可信
            if any(word in context for word in ["未见", "正常", "阴性"]):
                confidence += 0.1

        # 限制在 0-1 范围内
        return min(max(confidence, 0.0), 1.0)

    def _is_duplicate(self, evidence_list: list[Evidence], text: str) -> bool:
        """检查是否重复证据"""
        text_normalized = re.sub(r"\s+", "", text)
        for evidence in evidence_list:
            evidence_normalized = re.sub(r"\s+", "", evidence.evidence_text)
            # 计算文本相似度
            if text_normalized in evidence_normalized or evidence_normalized in text_normalized:
                return True
            # 简单相似度检查
            if len(text_normalized) > 10 and text_normalized[:10] == evidence_normalized[:10]:
                return True
        return False

    def get_defense_evidence(self, evidence_list: list[Evidence]) -> list[Evidence]:
        """筛选出反驳指控的正向证据（用于申诉）"""
        return [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]

    def get_support_evidence(self, evidence_list: list[Evidence]) -> list[Evidence]:
        """筛选出支持指控的反向证据（用于理解风险）"""
        return [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]

    def summarize_evidence(self, evidence_list: list[Evidence]) -> str:
        """生成证据摘要文本"""
        if not evidence_list:
            return "未找到相关证据"

        defense = self.get_defense_evidence(evidence_list)
        support = self.get_support_evidence(evidence_list)

        lines = []
        lines.append(f"共挖掘到 {len(evidence_list)} 条证据：")
        lines.append(f"  - 反驳指控（正向证据）：{len(defense)} 条")
        lines.append(f"  - 支持指控（反向证据）：{len(support)} 条")

        if defense:
            lines.append("\n【反驳指控的主要证据】")
            for i, ev in enumerate(defense[:3], 1):  # 最多显示3条
                lines.append(f"  {i}. {ev.source_location}{ev.evidence_text[:50]}...")
                lines.append(f"     置信度: {ev.confidence:.2f}")

        return "\n".join(lines)
