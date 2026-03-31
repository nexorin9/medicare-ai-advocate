"""主处理流程 - 整合各模块实现端到端申诉处理"""

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.models.audit_flag import AuditFlag
from src.models.loader import CSVLoader
from src.models.emr_loader import EMRLoader, EMRRecord
from src.radar.audit_radar import AuditRadar, ChargeSummary
from src.radar.evidence_miner import EvidenceMiner, Evidence
from src.engine.advocate_engine import AdvocateEngine, RebuttalResult
from src.engine.appeal_drafter import AppealDrafter, AppealDraft

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Pipeline处理结果"""
    case_id: str
    audit_flag: AuditFlag
    emr_record: EMRRecord
    charge_summary: ChargeSummary
    evidence_list: list[Evidence]
    rebuttal: RebuttalResult
    appeals: dict[str, AppealDraft]
    from_cache: bool = False

    def to_dict(self) -> dict:
        """转换为字典（不含循环引用）"""
        return {
            "case_id": self.case_id,
            "audit_flag": {
                "case_id": self.audit_flag.case_id,
                "patient_id": self.audit_flag.patient_id,
                "department": self.audit_flag.department,
                "drg_code": self.audit_flag.drg_code,
                "drg_name": self.audit_flag.drg_name,
                "total_cost": self.audit_flag.total_cost,
                "flag_reason": self.audit_flag.flag_reason.value,
                "flag_description": self.audit_flag.flag_description,
                "flag_score": self.audit_flag.flag_score,
                "flag_time": self.audit_flag.flag_time,
            },
            "charge_summary": {
                "case_id": self.charge_summary.case_id,
                "charge_type": self.charge_summary.charge_type,
                "summary_text": self.charge_summary.summary_text,
                "severity_score": self.charge_summary.severity_score,
                "severity_level": self.charge_summary.severity_level,
            },
            "evidence_count": len(self.evidence_list),
            "rebuttal": self.rebuttal.to_dict(),
            "appeals": {
                version: {"title": draft.title, "version": draft.version}
                for version, draft in self.appeals.items()
            },
            "from_cache": self.from_cache,
        }


class MedicareAdvocatePipeline:
    """医保AI审计辩护人主处理流程

    整合 AuditLoader + EMRLoader + AuditRadar + EvidenceMiner + AdvocateEngine + AppealDrafter，
    实现端到端处理流程：输入case_id → 输出完整申诉报告。
    """

    def __init__(
        self,
        csv_path: Optional[str] = None,
        emr_path: Optional[str] = None,
        dry_run: bool = False,
    ):
        """初始化Pipeline

        Args:
            csv_path: 审计标注CSV文件路径
            emr_path: 病历文本JSON文件路径
            dry_run: 是否使用dry_run模式（不调用真实LLM）
        """
        # 设置默认路径
        if csv_path is None:
            base_dir = Path(__file__).parent.parent.parent
            csv_path = str(base_dir / "data" / "audit_flags.csv")
        if emr_path is None:
            base_dir = Path(__file__).parent.parent.parent
            emr_path = str(base_dir / "data" / "emr_texts.json")

        self.csv_path = csv_path
        self.emr_path = emr_path

        # 初始化各模块
        self.audit_loader = CSVLoader(csv_path)
        self.emr_loader = EMRLoader(emr_path)
        self.audit_radar = AuditRadar()
        self.evidence_miner = EvidenceMiner()
        self.advocate_engine = AdvocateEngine()
        self.appeal_drafter = AppealDrafter()

        # 结果缓存
        self._cache: dict[str, PipelineResult] = {}

        logger.info(f"MedicareAdvocatePipeline 初始化完成")
        logger.info(f"  - 审计标注: {csv_path}")
        logger.info(f"  - 病历文本: {emr_path}")
        logger.info(f"  - Dry run: {dry_run}")

    def run_single(self, case_id: str, use_cache: bool = True) -> Optional[PipelineResult]:
        """处理单个病例

        Args:
            case_id: 病例编号
            use_cache: 是否使用缓存（默认True，避免重复LLM调用）

        Returns:
            PipelineResult 或 None（若病例不存在）
        """
        logger.info(f"=" * 60)
        logger.info(f"开始处理病例: {case_id}")
        logger.info(f"=" * 60)

        # 检查缓存
        if use_cache and case_id in self._cache:
            logger.info(f"使用缓存结果: {case_id}")
            result = self._cache[case_id]
            result.from_cache = True
            return result

        # 1. 加载审计标注数据
        logger.info(f"[1/6] 加载审计标注数据...")
        audit_flag = self.audit_loader.load_by_id(case_id)
        if audit_flag is None:
            logger.error(f"未找到病例: {case_id}")
            return None

        # 2. 加载病历文本
        logger.info(f"[2/6] 加载病历文本...")
        emr_record = self.emr_loader.load_by_id(case_id)
        if emr_record is None:
            logger.error(f"未找到病历: {case_id}")
            return None

        # 3. 解析指控
        logger.info(f"[3/6] 解析指控...")
        charge_summary = self.audit_radar.analyze(audit_flag)
        logger.info(f"  - 指控类型: {charge_summary.charge_type}")
        logger.info(f"  - 严重度: {charge_summary.severity_level}({charge_summary.severity_score})")

        # 4. 挖掘证据
        logger.info(f"[4/6] 挖掘证据...")
        evidence_list = self.evidence_miner.mine_evidence(
            emr_record.emr_text,
            audit_flag.flag_reason,
        )
        logger.info(f"  - 挖掘到 {len(evidence_list)} 条证据")
        positive_count = sum(1 for e in evidence_list if e.evidence_type.value == "positive")
        negative_count = len(evidence_list) - positive_count
        logger.info(f"  - 正向证据: {positive_count}, 反向证据: {negative_count}")

        # 5. 生成反驳
        logger.info(f"[5/6] 生成反驳（调用LLM）...")
        rebuttal = self.advocate_engine.build_rebuttal(
            audit_flag,
            emr_record.emr_text,
            evidence_list,
        )
        logger.info(f"  - 反驳置信度: {rebuttal.charges[0].confidence if rebuttal.charges else 'N/A'}")
        logger.info(f"  - 解析成功: {rebuttal.parse_success}")

        # 6. 生成申诉草稿
        logger.info(f"[6/6] 生成三版本申诉草稿...")
        appeals = self.appeal_drafter.draft_all(
            audit_flag,
            rebuttal,
            emr_record.emr_text,
        )
        logger.info(f"  - 技术版: {appeals['technical'].title}")
        logger.info(f"  - 管理版: {appeals['management'].title}")
        logger.info(f"  - 患者版: {appeals['patient'].title}")

        # 构建结果
        result = PipelineResult(
            case_id=case_id,
            audit_flag=audit_flag,
            emr_record=emr_record,
            charge_summary=charge_summary,
            evidence_list=evidence_list,
            rebuttal=rebuttal,
            appeals=appeals,
            from_cache=False,
        )

        # 缓存结果
        self._cache[case_id] = result

        logger.info(f"=" * 60)
        logger.info(f"病例处理完成: {case_id}")
        logger.info(f"=" * 60)

        return result

    def run_batch(
        self,
        case_ids: list[str],
        use_cache: bool = True,
        skip_missing: bool = True,
    ) -> dict[str, PipelineResult]:
        """批量处理病例

        Args:
            case_ids: 病例编号列表
            use_cache: 是否使用缓存
            skip_missing: 跳过不存在的病例（True）或报错（False）

        Returns:
            dict[case_id, PipelineResult] 处理结果
        """
        logger.info(f"=" * 60)
        logger.info(f"开始批量处理: {len(case_ids)} 个病例")
        logger.info(f"=" * 60)

        results = {}
        success_count = 0
        fail_count = 0
        cache_hit_count = 0

        for i, case_id in enumerate(case_ids, 1):
            logger.info(f"[{i}/{len(case_ids)}] 正在处理: {case_id}")

            result = self.run_single(case_id, use_cache=use_cache)

            if result is not None:
                results[case_id] = result
                success_count += 1
                if result.from_cache:
                    cache_hit_count += 1
            else:
                fail_count += 1
                if not skip_missing:
                    logger.error(f"病例不存在: {case_id}")

        logger.info(f"=" * 60)
        logger.info(f"批量处理完成:")
        logger.info(f"  - 总数: {len(case_ids)}")
        logger.info(f"  - 成功: {success_count}")
        logger.info(f"  - 失败: {fail_count}")
        logger.info(f"  - 缓存命中: {cache_hit_count}")
        logger.info(f"=" * 60)

        return results

    def run_all(self, use_cache: bool = True) -> dict[str, PipelineResult]:
        """处理所有病例

        Args:
            use_cache: 是否使用缓存

        Returns:
            dict[case_id, PipelineResult] 处理结果
        """
        logger.info("加载所有病例ID...")
        all_flags = self.audit_loader.load_all()
        case_ids = [flag.case_id for flag in all_flags]
        logger.info(f"共有 {len(case_ids)} 个病例")

        return self.run_batch(case_ids, use_cache=use_cache)

    def get_appeals_text(self, case_id: str, version: str = "all") -> Optional[dict]:
        """获取申诉稿文本

        Args:
            case_id: 病例编号
            version: 版本类型 ('technical', 'management', 'patient', 'all')

        Returns:
            dict 或 str（单版本时）
        """
        result = self.run_single(case_id, use_cache=True)
        if result is None:
            return None

        if version == "all":
            return {
                v: self.appeal_drafter.format_as_text(draft)
                for v, draft in result.appeals.items()
            }
        elif version in result.appeals:
            return self.appeal_drafter.format_as_text(result.appeals[version])
        return None

    def get_summary(self) -> dict:
        """获取处理统计摘要

        Returns:
            dict 统计信息
        """
        total = len(self._cache)
        if total == 0:
            return {
                "total_cases": 0,
                "cached_cases": 0,
                "avg_evidence_count": 0,
                "avg_rebuttal_confidence": 0,
            }

        total_evidence = sum(len(r.evidence_list) for r in self._cache.values())
        total_confidence = sum(
            r.rebuttal.charges[0].confidence if r.rebuttal.charges else 0
            for r in self._cache.values()
        )

        return {
            "total_cases": total,
            "cached_cases": total,
            "avg_evidence_count": total_evidence / total,
            "avg_rebuttal_confidence": total_confidence / total,
            "case_ids": list(self._cache.keys()),
        }

    def clear_cache(self) -> None:
        """清除缓存"""
        self._cache.clear()
        logger.info("缓存已清除")

    def export_results(self, output_path: str) -> None:
        """导出所有结果为JSON

        Args:
            output_path: 输出文件路径
        """
        import json

        data = {
            "summary": self.get_summary(),
            "results": [r.to_dict() for r in self._cache.values()],
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)

        logger.info(f"结果已导出: {output_path}")

    def export_html(self, case_id: str, output_path: str) -> bool:
        """导出单个病例的HTML报告

        Args:
            case_id: 病例编号
            output_path: 输出HTML文件路径

        Returns:
            bool 是否成功
        """
        result = self.run_single(case_id, use_cache=True)
        if result is None:
            logger.error(f"未找到病例: {case_id}")
            return False

        try:
            # 获取模板目录
            template_dir = Path(__file__).parent.parent.parent / "templates"
            if not template_dir.exists():
                logger.error(f"模板目录不存在: {template_dir}")
                return False

            # 创建Jinja2环境
            env = Environment(
                loader=FileSystemLoader(str(template_dir)),
                autoescape=select_autoescape(['html', 'xml'])
            )

            # 加载模板
            template = env.get_template("report_template.html")

            # 将中文严重度等级映射为CSS类名
            severity_map = {
                "低": "low",
                "中": "medium",
                "高": "high",
                "极高": "high",
            }
            severity_level = severity_map.get(
                result.charge_summary.severity_level,
                "medium"
            )

            # 准备 audit_flag 数据（确保 datetime 格式正确）
            audit_flag_data = result.audit_flag
            # flag_time 格式化
            flag_time_str = audit_flag_data.flag_time.strftime("%Y-%m-%d %H:%M")

            # 将 rebuttal.charges 转换为可JSON序列化的格式（用于JS雷达图）
            rebuttal_charges_json = [
                {
                    "type": c.type,
                    "description": c.description,
                    "rebuttal": c.rebuttal,
                    "confidence": c.confidence,
                }
                for c in result.rebuttal.charges
            ]

            # 渲染HTML
            html_content = template.render(
                case_id=result.case_id,
                audit_flag=audit_flag_data,
                audit_flag_time=flag_time_str,
                charge_summary=result.charge_summary,
                severity_score=result.charge_summary.severity_score,
                severity_level=severity_level,
                evidence_list=result.evidence_list,
                evidence_count=len(result.evidence_list),
                rebuttal=result.rebuttal,
                rebuttal_charges_json=rebuttal_charges_json,
                appeals=result.appeals,
                generate_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )

            # 写入文件
            output_path_obj = Path(output_path)
            output_path_obj.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html_content)

            logger.info(f"HTML报告已生成: {output_path}")
            return True

        except Exception as e:
            logger.error(f"生成HTML报告失败: {e}")
            return False

    def export_docx(self, case_id: str, output_dir: str = ".",
                    version: str = "all") -> Optional[dict]:
        """导出Word文档

        Args:
            case_id: 病例编号
            output_dir: 输出目录
            version: 版本类型 ('technical', 'management', 'patient', 'all')

        Returns:
            dict 或 str（单版本时）：导出文件路径
        """
        from src.exports.docx_exporter import DocxExporter

        result = self.run_single(case_id)
        if result is None:
            logger.error(f"未找到病例: {case_id}")
            return None

        exporter = DocxExporter(pipeline=self)

        if version == "all":
            return exporter.export_all(case_id, output_dir)
        elif version == "technical":
            return exporter.export_technical(case_id, output_dir)
        elif version == "management":
            return exporter.export_management(case_id, output_dir)
        elif version == "patient":
            return exporter.export_patient(case_id, output_dir)
        else:
            logger.error(f"无效的版本类型: {version}")
            return None