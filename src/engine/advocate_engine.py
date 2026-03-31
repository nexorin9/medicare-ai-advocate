"""辩护引擎核心 - 构建指控-反驳对偶结构"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from src.models.audit_flag import AuditFlag, FlagReason
from src.radar.audit_radar import AuditRadar, ChargeSummary
from src.radar.evidence_miner import EvidenceMiner, Evidence
from src.llm.llm_client import LLMClient, LLMResponse

logger = logging.getLogger(__name__)


@dataclass
class ChargeItem:
    """指控项结构"""
    type: str
    description: str
    rebuttal: str
    confidence: float


@dataclass
class RebuttalResult:
    """反驳结果结构"""
    case_id: str
    charges: list[ChargeItem]
    counter_arguments: list[str]
    evidence_references: list[str]
    raw_response: Optional[str] = None
    parse_success: bool = False

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "case_id": self.case_id,
            "charges": [
                {
                    "type": c.type,
                    "description": c.description,
                    "rebuttal": c.rebuttal,
                    "confidence": c.confidence,
                }
                for c in self.charges
            ],
            "counter_arguments": self.counter_arguments,
            "evidence_references": self.evidence_references,
            "raw_response": self.raw_response,
            "parse_success": self.parse_success,
        }


class AdvocateEngine:
    """辩护引擎

    输入 AuditFlag + 病历文本 + Evidence，调用 LLM 生成「指控-反驳」对偶结构。
    核心提示词模板包含角色设定（辩护律师）、输入格式、输出格式要求。
    """

    # 角色设定
    SYSTEM_PROMPT = """你是一位专业的医疗申诉辩护律师，负责协助医疗机构处理医保审计中的违规指控。

你的任务是：
1. 仔细阅读病历文本和AI审计指控
2. 从病历中提取反驳指控的证据和论点
3. 生成结构化的「指控-反驳」对偶分析

输出要求（必须严格遵循JSON格式）：
{
    "charges": [
        {
            "type": "指控类型",
            "description": "AI指控的具体描述",
            "rebuttal": "针对该指控的反驳内容",
            "confidence": 0.0-1.0的置信度
        }
    ],
    "counter_arguments": ["反驳论点1", "反驳论点2"],
    "evidence_references": ["证据引用1", "证据引用2"]
}

注意事项：
- rebuttal内容必须基于病历原文，不能自由发挥
- confidence反映反驳的有效性，0.0-1.0
- evidence_references引用病历中的具体位置和内容
- 保持专业、客观的语气"""

    # 输入模板
    INPUT_TEMPLATE = """【医保审计指控信息】
{charge_summary}

【AI指控评分】
严重度等级：{severity_level}（{severity_score}分）

【病历文本】
{emr_text}

【证据列表】
{evidence_summary}

请基于以上信息，生成反驳材料。"""

    # Fallback 响应（当 LLM 解析失败时）
    FALLBACK_RESPONSE = {
        "charges": [
            {
                "type": "待分析",
                "description": "系统未能成功解析AI指控",
                "rebuttal": "请人工审核此病例",
                "confidence": 0.0
            }
        ],
        "counter_arguments": ["系统解析失败，建议人工审核"],
        "evidence_references": []
    }

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        audit_radar: Optional[AuditRadar] = None,
        evidence_miner: Optional[EvidenceMiner] = None,
    ):
        """初始化辩护引擎

        Args:
            llm_client: LLM 客户端实例
            audit_radar: 指控解析器实例
            evidence_miner: 证据挖掘器实例
        """
        self.llm_client = llm_client or LLMClient()
        self.audit_radar = audit_radar or AuditRadar()
        self.evidence_miner = evidence_miner or EvidenceMiner()

    def build_rebuttal(
        self,
        audit_flag: AuditFlag,
        emr_text: str,
        evidence_list: list[Evidence],
    ) -> RebuttalResult:
        """构建反驳

        Args:
            audit_flag: 审计标注数据
            emr_text: 病历文本
            evidence_list: 证据列表

        Returns:
            RebuttalResult 反驳结果
        """
        logger.info(f"开始构建反驳: case_id={audit_flag.case_id}")

        # 1. 生成指控摘要
        charge_summary = self.audit_radar.summarize_charge(audit_flag)
        severity_score, severity_level = self.audit_radar.get_severity_score(audit_flag)

        # 2. 生成证据摘要
        evidence_summary = self._format_evidence_summary(evidence_list)

        # 3. 构建输入
        input_text = self.INPUT_TEMPLATE.format(
            charge_summary=charge_summary,
            severity_level=severity_level,
            severity_score=severity_score,
            emr_text=emr_text,
            evidence_summary=evidence_summary,
        )

        # 4. 调用 LLM
        try:
            response = self.llm_client.generate(
                prompt=input_text,
                system=self.SYSTEM_PROMPT,
                max_tokens=4096,
                temperature=0.3,  # 较低的temperature以保持一致性
            )

            # 5. 解析响应
            result = self.parse_rebuttal(
                audit_flag.case_id,
                response.content,
                evidence_list,
            )
            result.raw_response = response.content
            result.parse_success = True
            logger.info(f"反驳构建成功: case_id={audit_flag.case_id}")
            return result

        except Exception as e:
            logger.error(f"LLM调用失败: {e}")
            # 返回降级结果
            return self._build_fallback_result(audit_flag.case_id, str(e))

    def parse_rebuttal(
        self,
        case_id: str,
        raw_response: str,
        evidence_list: list[Evidence],
    ) -> RebuttalResult:
        """解析 LLM 返回的反驳内容

        Args:
            case_id: 病例编号
            raw_response: LLM 原始返回
            evidence_list: 证据列表（用于 fallback）

        Returns:
            RebuttalResult 反驳结果
        """
        try:
            # 尝试提取 JSON
            json_str = self._extract_json(raw_response)
            if json_str:
                data = json.loads(json_str)
                return self._parse_json_to_result(case_id, data)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON解析失败，尝试备用解析: {e}")
        except Exception as e:
            logger.warning(f"解析异常: {e}")

        # 尝试正则表达式解析
        result = self._parse_by_regex(case_id, raw_response)
        if result:
            return result

        # 完全失败，返回降级结果
        logger.warning(f"所有解析方法失败，使用fallback: case_id={case_id}")
        return self._build_fallback_result(case_id, "解析失败")

    def _extract_json(self, text: str) -> Optional[str]:
        """从文本中提取 JSON 字符串"""
        # 方法1：寻找 ```json ... ``` 包裹的内容
        json_pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
        matches = re.findall(json_pattern, text)
        for match in matches:
            if self._is_valid_json(match.strip()):
                return match.strip()

        # 方法2：寻找 { ... } 包裹的内容
        brace_pattern = r"\{[\s\S]*\}"
        matches = re.findall(brace_pattern, text)
        for match in matches:
            if self._is_valid_json(match):
                return match

        return None

    def _is_valid_json(self, text: str) -> bool:
        """判断是否为有效 JSON"""
        try:
            json.loads(text)
            return True
        except (json.JSONDecodeError, ValueError):
            return False

    def _parse_json_to_result(
        self, case_id: str, data: dict
    ) -> RebuttalResult:
        """将 JSON 数据解析为 RebuttalResult"""
        charges = []
        for charge in data.get("charges", []):
            try:
                charges.append(ChargeItem(
                    type=charge.get("type", "未知"),
                    description=charge.get("description", ""),
                    rebuttal=charge.get("rebuttal", ""),
                    confidence=float(charge.get("confidence", 0.5)),
                ))
            except (ValueError, TypeError) as e:
                logger.warning(f"解析charge项失败: {e}")
                continue

        counter_arguments = data.get("counter_arguments", [])
        if isinstance(counter_arguments, str):
            counter_arguments = [counter_arguments]

        evidence_references = data.get("evidence_references", [])
        if isinstance(evidence_references, str):
            evidence_references = [evidence_references]

        return RebuttalResult(
            case_id=case_id,
            charges=charges,
            counter_arguments=counter_arguments,
            evidence_references=evidence_references,
            parse_success=True,
        )

    def _parse_by_regex(self, case_id: str, text: str) -> Optional[RebuttalResult]:
        """使用正则表达式解析非结构化响应"""
        try:
            charges = []

            # 提取 charges 部分
            charge_blocks = re.split(r'"?charges"?\s*:', text, maxsplit=1)
            if len(charge_blocks) > 1:
                charge_text = charge_blocks[1]
                # 分割各个 charge 项
                charge_items = re.findall(
                    r'\{\s*"type"\s*:\s*"([^"]+)"[^}]*"description"\s*:\s*"([^"]+)"[^}]*"rebuttal"\s*:\s*"([^"]+)"[^}]*"confidence"\s*:\s*([\d.]+)',
                    charge_text,
                    re.DOTALL,
                )
                for type_, desc, rebuttal, conf in charge_items:
                    charges.append(ChargeItem(
                        type=type_,
                        description=desc,
                        rebuttal=rebuttal,
                        confidence=float(conf),
                    ))

            # 提取 counter_arguments
            counter_args = []
            counter_blocks = re.findall(
                r'"?counter_arguments"?\s*:\s*\[([^\]]+)\]',
                text,
            )
            for block in counter_blocks:
                args = re.findall(r'"([^"]+)"', block)
                counter_args.extend(args)

            # 提取 evidence_references
            evidence_refs = []
            evidence_blocks = re.findall(
                r'"?evidence_references"?\s*:\s*\[([^\]]+)\]',
                text,
            )
            for block in evidence_blocks:
                refs = re.findall(r'"([^"]+)"', block)
                evidence_refs.extend(refs)

            if charges or counter_args:
                return RebuttalResult(
                    case_id=case_id,
                    charges=charges or [
                        ChargeItem(
                            type="解析项",
                            description="通过正则解析提取",
                            rebuttal="",
                            confidence=0.5,
                        )
                    ],
                    counter_arguments=counter_args,
                    evidence_references=evidence_refs,
                    parse_success=True,
                )

        except Exception as e:
            logger.warning(f"正则解析失败: {e}")

        return None

    def _format_evidence_summary(self, evidence_list: list[Evidence]) -> str:
        """格式化证据列表为摘要文本"""
        if not evidence_list:
            return "未找到相关证据"

        lines = []
        lines.append(f"共挖掘到 {len(evidence_list)} 条证据：\n")

        # 按类型分组
        positive = [e for e in evidence_list if e.evidence_type.value == "positive"]
        negative = [e for e in evidence_list if e.evidence_type.value == "negative"]

        if positive:
            lines.append("【反驳指控的正向证据】")
            for i, ev in enumerate(positive[:5], 1):
                lines.append(f"{i}. {ev.source_location}{ev.evidence_text[:100]}")
                lines.append(f"   置信度: {ev.confidence:.2f}")
            lines.append("")

        if negative:
            lines.append("【支持指控的反向证据（供参考）】")
            for i, ev in enumerate(negative[:3], 1):
                lines.append(f"{i}. {ev.source_location}{ev.evidence_text[:80]}")
            lines.append("")

        return "\n".join(lines)

    def _build_fallback_result(
        self, case_id: str, error_msg: str
    ) -> RebuttalResult:
        """构建降级（fallback）结果"""
        logger.warning(f"构建fallback结果: case_id={case_id}, error={error_msg}")
        return RebuttalResult(
            case_id=case_id,
            charges=[
                ChargeItem(
                    type="系统错误",
                    description=f"LLM解析失败: {error_msg}",
                    rebuttal="请人工审核此病例",
                    confidence=0.0,
                )
            ],
            counter_arguments=["系统解析失败，建议人工审核"],
            evidence_references=[],
            parse_success=False,
        )

    def build_rebuttal_with_cache(
        self,
        audit_flag: AuditFlag,
        emr_text: str,
        evidence_list: list[Evidence],
        cache: Optional[dict] = None,
    ) -> tuple[RebuttalResult, bool]:
        """构建反驳（带缓存）

        Args:
            audit_flag: 审计标注数据
            emr_text: 病历文本
            evidence_list: 证据列表
            cache: 缓存字典 {case_id: RebuttalResult}

        Returns:
            (RebuttalResult, is_cached) 元组
        """
        if cache and audit_flag.case_id in cache:
            logger.info(f"使用缓存: case_id={audit_flag.case_id}")
            return cache[audit_flag.case_id], True

        result = self.build_rebuttal(audit_flag, emr_text, evidence_list)

        if cache is not None:
            cache[audit_flag.case_id] = result

        return result, False
