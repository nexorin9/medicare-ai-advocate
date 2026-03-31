"""医保AI审计辩护人 - 命令行主入口

支持单病例模式、批量模式和HTML报告生成。
"""

import argparse
import logging
import sys
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

from src.engine.pipeline import MedicareAdvocatePipeline
from src.engine.appeal_drafter import AppealDrafter
from src.reports.summary_report import SummaryReporter, generate_summary_report
from src.logging_config import setup_logging


def print_case_summary(result, output_format: str = "text"):
    """打印病例处理摘要"""
    if output_format == "json":
        import json
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str))
        return

    # 文本格式输出
    print("\n" + "=" * 60)
    print(f"病例编号: {result.case_id}")
    print("=" * 60)

    # 审计标注信息
    flag = result.audit_flag
    print(f"\n【审计标注】")
    print(f"  患者ID: {flag.patient_id}")
    print(f"  科室: {flag.department}")
    print(f"  DRG: {flag.drg_code} ({flag.drg_name})")
    print(f"  总费用: ¥{flag.total_cost:.2f}")
    print(f"  指控原因: {flag.flag_reason.value}")
    print(f"  指控描述: {flag.flag_description}")
    print(f"  置信度: {flag.flag_score}")

    # 指控摘要
    charge = result.charge_summary
    print(f"\n【指控分析】")
    print(f"  类型: {charge.charge_type}")
    print(f"  严重度: {charge.severity_level} ({charge.severity_score})")
    print(f"  摘要: {charge.summary_text}")

    # 证据统计
    evidence_list = result.evidence_list
    positive = [e for e in evidence_list if e.evidence_type.value == "positive"]
    negative = [e for e in evidence_list if e.evidence_type.value == "negative"]

    print(f"\n【证据挖掘】")
    print(f"  总计: {len(evidence_list)} 条")
    print(f"  正向证据（反驳指控）: {len(positive)} 条")
    print(f"  反向证据（支持指控）: {len(negative)} 条")

    # 反驳结果
    rebuttal = result.rebuttal
    if rebuttal.charges:
        print(f"\n【AI反驳】")
        for i, c in enumerate(rebuttal.charges, 1):
            print(f"  指控{i}: {c.type}")
            print(f"  反驳: {c.rebuttal[:100]}..." if len(c.rebuttal) > 100 else f"  反驳: {c.rebuttal}")
            print(f"  置信度: {c.confidence}")

    # 申诉草稿
    print(f"\n【申诉草稿】")
    for version, draft in result.appeals.items():
        version_name = {
            "technical": "技术版",
            "management": "管理版",
            "patient": "患者版",
        }.get(version, version)
        print(f"  {version_name}: {draft.title}")

    if result.from_cache:
        print(f"\n[来自缓存]")

    print("=" * 60 + "\n")


def generate_html_report(result, output_path: str, template_path: Optional[str] = None):
    """生成HTML报告"""
    from jinja2 import Environment, FileSystemLoader, select_autoescape
    import json

    # 确定模板路径
    if template_path is None:
        base_dir = Path(__file__).parent.parent
        template_path = str(base_dir / "templates" / "report_template.html")

    template_dir = str(Path(template_path).parent)
    template_file = Path(template_path).name

    try:
        env = Environment(
            loader=FileSystemLoader(template_dir),
            autoescape=select_autoescape(["html", "xml"]),
        )
        template = env.get_template(template_file)
    except Exception:
        # 如果模板不存在，生成简单HTML报告
        html_content = generate_simple_html(result)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"HTML报告已生成（简化版）: {output_path}")
        return

    # 准备模板数据
    flag = result.audit_flag
    charge = result.charge_summary
    rebuttal = result.rebuttal
    evidence_list = result.evidence_list

    # 准备证据列表（分类）
    positive_evidence = [e for e in evidence_list if e.evidence_type.value == "positive"]
    negative_evidence = [e for e in evidence_list if e.evidence_type.value == "negative"]

    # 准备申诉草稿
    appeals = {}
    for version, draft in result.appeals.items():
        version_name = {
            "technical": "technical",
            "management": "management",
            "patient": "patient",
        }.get(version, version)
        appeals[version_name] = {
            "title": draft.title,
            "content": draft.content,
            "version": draft.version,
        }

    # 渲染模板
    html_content = template.render(
        case_id=result.case_id,
        patient_id=flag.patient_id,
        department=flag.department,
        drg_code=flag.drg_code,
        drg_name=flag.drg_name,
        total_cost=flag.total_cost,
        flag_reason=flag.flag_reason.value,
        flag_description=flag.flag_description,
        flag_score=flag.flag_score,
        charge_type=charge.charge_type,
        severity_level=charge.severity_level,
        severity_score=charge.severity_score,
        summary_text=charge.summary_text,
        evidence_count=len(evidence_list),
        positive_evidence_count=len(positive_evidence),
        negative_evidence_count=len(negative_evidence),
        positive_evidence=[
            {
                "text": e.evidence_text,
                "location": e.source_location,
                "confidence": e.confidence,
            }
            for e in positive_evidence
        ],
        negative_evidence=[
            {
                "text": e.evidence_text,
                "location": e.source_location,
                "confidence": e.confidence,
            }
            for e in negative_evidence
        ],
        rebuttal_json=json.dumps(
            [c.to_dict() for c in rebuttal.charges] if rebuttal.charges else [],
            ensure_ascii=False,
        ),
        appeals=appeals,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"HTML报告已生成: {output_path}")


def generate_simple_html(result):
    """生成简单的HTML报告（当模板不可用时）"""
    import json

    flag = result.audit_flag
    charge = result.charge_summary
    evidence_list = result.evidence_list
    rebuttal = result.rebuttal

    positive_evidence = [e for e in evidence_list if e.evidence_type.value == "positive"]
    negative_evidence = [e for e in evidence_list if e.evidence_type.value == "negative"]

    appeals_html = ""
    for version, draft in result.appeals.items():
        version_name = {"technical": "技术版", "management": "管理版", "patient": "患者版"}.get(version, version)
        appeals_html += f"""
        <div class="appeal-section">
            <h3>{version_name}: {draft.title}</h3>
            <pre>{draft.content}</pre>
        </div>
        """

    # Prepare rebuttal charges as dicts
    rebuttal_charges = []
    if rebuttal.charges:
        for c in rebuttal.charges:
            rebuttal_charges.append({
                "type": c.type,
                "description": c.description,
                "rebuttal": c.rebuttal,
                "confidence": c.confidence,
            })

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>医保AI审计辩护报告 - {result.case_id}</title>
    <style>
        body {{ font-family: "Microsoft YaHei", Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        h1 {{ color: #333; border-bottom: 3px solid #1890ff; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .info-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; }}
        .info-item {{ background: #f8f8f8; padding: 12px; border-radius: 4px; }}
        .info-label {{ color: #888; font-size: 12px; }}
        .info-value {{ font-size: 16px; font-weight: bold; color: #333; }}
        .positive {{ color: #52c41a; }}
        .negative {{ color: #ff4d4f; }}
        .evidence-list {{ margin: 10px 0; }}
        .evidence-item {{ background: #f8f8f8; padding: 10px; margin: 5px 0; border-radius: 4px; border-left: 3px solid #ccc; }}
        .evidence-item.positive {{ border-left-color: #52c41a; }}
        .evidence-item.negative {{ border-left-color: #ff4d4f; }}
        .appeal-section {{ margin-top: 30px; }}
        .appeal-section pre {{ background: #f8f8f8; padding: 15px; border-radius: 4px; white-space: pre-wrap; overflow-x: auto; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>医保AI审计辩护报告</h1>
        <p>病例编号: <strong>{result.case_id}</strong></p>

        <h2>审计标注信息</h2>
        <div class="info-grid">
            <div class="info-item"><div class="info-label">患者ID</div><div class="info-value">{flag.patient_id}</div></div>
            <div class="info-item"><div class="info-label">科室</div><div class="info-value">{flag.department}</div></div>
            <div class="info-item"><div class="info-label">DRG</div><div class="info-value">{flag.drg_code} ({flag.drg_name})</div></div>
            <div class="info-item"><div class="info-label">总费用</div><div class="info-value">¥{flag.total_cost:.2f}</div></div>
            <div class="info-item"><div class="info-label">指控原因</div><div class="info-value">{flag.flag_reason.value}</div></div>
            <div class="info-item"><div class="info-label">置信度</div><div class="info-value">{flag.flag_score}</div></div>
        </div>

        <h2>指控分析</h2>
        <p><strong>类型:</strong> {charge.charge_type}</p>
        <p><strong>严重度:</strong> {charge.severity_level} ({charge.severity_score})</p>
        <p><strong>摘要:</strong> {charge.summary_text}</p>

        <h2>证据挖掘</h2>
        <p>正向证据（反驳指控）: <span class="positive">{len(positive_evidence)} 条</span></p>
        <p>反向证据（支持指控）: <span class="negative">{len(negative_evidence)} 条</span></p>

        <h2>AI反驳</h2>
        <pre>{json.dumps(rebuttal_charges, ensure_ascii=False, indent=2)}</pre>

        <h2>申诉草稿</h2>
        {appeals_html}
    </div>
</body>
</html>"""


def run_single_case(
    case_id: str,
    pipeline: MedicareAdvocatePipeline,
    output_format: str = "text",
    generate_report: bool = False,
    report_output: Optional[str] = None,
    generate_docx: bool = False,
    docx_output: Optional[str] = None,
    docx_version: str = "all",
):
    """运行单病例模式"""
    result = pipeline.run_single(case_id)

    if result is None:
        print(f"错误: 未找到病例 {case_id}")
        return False

    print_case_summary(result, output_format)

    if generate_report:
        output_path = report_output or f"report_{case_id}.html"
        # 使用pipeline的export_html方法（使用Jinja2模板）
        success = pipeline.export_html(case_id, output_path)
        if success:
            print(f"HTML报告已生成: {output_path}")
        else:
            print(f"HTML报告生成失败")

    if generate_docx:
        output_dir = docx_output or "."
        docx_result = pipeline.export_docx(case_id, output_dir, docx_version)
        if docx_result:
            if isinstance(docx_result, dict):
                for version, path in docx_result.items():
                    version_name = {"technical": "技术版", "management": "管理版", "patient": "患者版"}.get(version, version)
                    print(f"Word文档已生成（{version_name}）: {path}")
            else:
                print(f"Word文档已生成: {docx_result}")
        else:
            print(f"Word文档生成失败")

    return True


def run_batch_mode(
    input_csv: str,
    pipeline: MedicareAdvocatePipeline,
    output_format: str = "text",
):
    """运行批量模式"""
    import pandas as pd
    from tqdm import tqdm

    # 读取CSV获取病例ID列表
    try:
        df = pd.read_csv(input_csv)
        if "case_id" not in df.columns:
            print(f"错误: CSV文件缺少 case_id 列")
            return False
        case_ids = df["case_id"].tolist()
    except Exception as e:
        print(f"错误: 无法读取CSV文件: {e}")
        return False

    print(f"开始批量处理: {len(case_ids)} 个病例")

    results = {}
    success_count = 0
    fail_count = 0

    # 使用tqdm显示进度
    for case_id in tqdm(case_ids, desc="处理中", unit="病例"):
        result = pipeline.run_single(case_id)
        if result is not None:
            results[case_id] = result
            success_count += 1
        else:
            fail_count += 1

    print(f"\n批量处理完成:")
    print(f"  总数: {len(case_ids)}")
    print(f"  成功: {success_count}")
    print(f"  失败: {fail_count}")

    # 生成汇总统计报告
    if results:
        print(f"\n【统计摘要】")
        # 使用SummaryReporter生成详细统计报告
        reporter = SummaryReporter(results)
        stats = reporter.generate_stats()

        # 打印文本摘要
        print(reporter.get_summary_text())

        # 生成HTML统计报告
        try:
            report_dir = Path(input_csv).parent if input_csv else Path(".")
            html_path = report_dir / "summary_report.html"
            csv_path = report_dir / "summary_report.csv"
            reporter.render_html(str(html_path))
            reporter.export_csv(str(csv_path))
            print(f"\n统计报告已生成:")
            print(f"  HTML: {html_path}")
            print(f"  CSV: {csv_path}")
        except Exception as e:
            logger.warning(f"生成统计报告文件失败: {e}")

    return True


def main():
    """主入口函数"""
    parser = argparse.ArgumentParser(
        description="医保AI审计辩护人 - 从病历中提取反驳证据，生成结构化申诉草稿",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  单病例模式:
    python -m src.cli --case-id A001

  批量模式:
    python -m src.cli --batch --input data/audit_flags.csv

  生成HTML报告:
    python -m src.cli --case-id A001 --report --output report.html

  导出Word文档:
    python -m src.cli --case-id A001 --docx
    python -m src.cli --case-id A001 --docx --docx-version technical
    python -m src.cli --case-id A001 --docx --docx-output ./output

  指定模型和API地址:
    python -m src.cli --case-id A001 --model gpt-4 --api-url https://api.openai.com/v1
        """,
    )

    # 基础参数
    parser.add_argument("--case-id", type=str, help="病例编号")
    parser.add_argument(
        "--batch",
        action="store_true",
        help="批量处理模式",
    )
    parser.add_argument(
        "--input",
        type=str,
        help="批量模式输入CSV文件路径",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="生成HTML报告",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="HTML报告输出路径",
    )
    parser.add_argument(
        "--docx",
        action="store_true",
        help="导出Word文档",
    )
    parser.add_argument(
        "--docx-output",
        type=str,
        help="Word文档输出目录（默认当前目录）",
    )
    parser.add_argument(
        "--docx-version",
        type=str,
        choices=["technical", "management", "patient", "all"],
        default="all",
        help="Word文档版本（默认all）",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["text", "json"],
        default="text",
        help="输出格式 (默认: text)",
    )

    # LLM参数
    parser.add_argument(
        "--model",
        type=str,
        help="指定LLM模型（覆盖.env默认值）",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        help="指定API地址（覆盖.env默认值）",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "anthropic", "siliconflow"],
        help="指定LLM提供商",
    )

    # 其他选项
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="干运行模式（不调用真实LLM）",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="禁用结果缓存",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="详细输出",
    )

    args = parser.parse_args()

    # 配置日志
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # 验证参数
    if args.batch and not args.input:
        parser.error("批量模式需要指定 --input 参数")
        sys.exit(1)

    if not args.case_id and not args.batch:
        parser.error("请指定 --case-id 或使用 --batch 模式")
        sys.exit(1)

    # 设置环境变量（如果命令行指定了）
    if args.model:
        os.environ["MODEL_NAME"] = args.model
    if args.api_url:
        os.environ["LLM_BASE_URL"] = args.api_url
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider

    # 初始化Pipeline
    try:
        pipeline = MedicareAdvocatePipeline(dry_run=args.dry_run)
    except Exception as e:
        logger.error(f"初始化Pipeline失败: {e}")
        sys.exit(1)

    # 执行
    if args.case_id:
        success = run_single_case(
            args.case_id,
            pipeline,
            output_format=args.format,
            generate_report=args.report,
            report_output=args.output,
            generate_docx=args.docx,
            docx_output=args.docx_output,
            docx_version=args.docx_version,
        )
    else:
        success = run_batch_mode(
            args.input,
            pipeline,
            output_format=args.format,
        )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()