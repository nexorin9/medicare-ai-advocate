"""指控分布统计报告生成器"""
import logging
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class SummaryReporter:
    """统计报告生成器

    批量处理后生成统计报告，包含：
    - 各科室/病组指控分布
    - 指控类型TOP10
    - 高频拒付路径分析
    - 置信度分布
    """

    def __init__(self, results: dict):
        """初始化统计报告生成器

        Args:
            results: dict[case_id, PipelineResult] 批量处理结果
        """
        self.results = results
        self.stats: dict = {}

    def generate_stats(self) -> dict:
        """生成统计数据

        Returns:
            dict 统计数据字典
        """
        if not self.results:
            logger.warning("没有可统计的结果")
            return {}

        total_cases = len(self.results)

        # 1. 科室分布统计
        dept_counter = Counter(
            r.audit_flag.department for r in self.results.values()
        )

        # 2. DRG病组分布统计
        drg_counter = Counter(
            r.audit_flag.drg_code for r in self.results.values()
        )

        # 3. 指控类型分布统计
        charge_counter = Counter(
            r.audit_flag.flag_reason.value for r in self.results.values()
        )

        # 4. 费用统计
        costs = [r.audit_flag.total_cost for r in self.results.values()]
        total_cost = sum(costs)
        avg_cost = total_cost / total_cases if total_cases else 0

        # 5. 置信度（flag_score）分布统计
        flag_scores = [r.audit_flag.flag_score for r in self.results.values()]
        avg_flag_score = sum(flag_scores) / total_cases if total_cases else 0

        # 6. 反驳置信度分布统计
        rebuttal_confidences = []
        for r in self.results.values():
            if r.rebuttal.charges:
                rebuttal_confidences.append(r.rebuttal.charges[0].confidence)
        avg_rebuttal_confidence = (
            sum(rebuttal_confidences) / len(rebuttal_confidences)
            if rebuttal_confidences else 0
        )

        # 7. 证据统计
        total_evidence = sum(len(r.evidence_list) for r in self.results.values())
        positive_evidence = sum(
            1 for r in self.results.values()
            for e in r.evidence_list if e.evidence_type.value == "positive"
        )
        negative_evidence = total_evidence - positive_evidence

        # 8. 科室-指控类型交叉分析（高频拒付路径）
        dept_charge_matrix = defaultdict(Counter)
        for r in self.results.values():
            dept_charge_matrix[r.audit_flag.department][
                r.audit_flag.flag_reason.value
            ] += 1

        # 9. 置信度区间分布
        confidence_buckets = Counter()
        for score in flag_scores:
            if score >= 0.8:
                confidence_buckets["高(≥0.8)"] += 1
            elif score >= 0.6:
                confidence_buckets["中(0.6-0.8)"] += 1
            else:
                confidence_buckets["低(<0.6)"] += 1

        # 构建统计数据
        self.stats = {
            "total_cases": total_cases,
            "department_distribution": dict(dept_counter.most_common(10)),
            "drg_distribution": dict(drg_counter.most_common(10)),
            "charge_type_distribution": dict(charge_counter.most_common()),
            "confidence_distribution": dict(confidence_buckets),
            "total_cost": total_cost,
            "avg_cost": avg_cost,
            "avg_flag_score": avg_flag_score,
            "avg_rebuttal_confidence": avg_rebuttal_confidence,
            "total_evidence": total_evidence,
            "positive_evidence": positive_evidence,
            "negative_evidence": negative_evidence,
            "dept_charge_matrix": {
                dept: dict(counts) for dept, counts in dept_charge_matrix.items()
            },
            "generate_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        logger.info(f"统计报告生成完成，共 {total_cases} 个病例")
        return self.stats

    def export_csv(self, output_path: str) -> bool:
        """导出统计数据为CSV

        Args:
            output_path: 输出CSV文件路径

        Returns:
            bool 是否成功
        """
        if not self.stats:
            self.generate_stats()

        import csv

        try:
            with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)

                # 基本统计
                writer.writerow(["统计项", "数值"])
                writer.writerow(["总病例数", self.stats["total_cases"]])
                writer.writerow(["总费用", f"{self.stats['total_cost']:.2f}"])
                writer.writerow(["平均费用", f"{self.stats['avg_cost']:.2f}"])
                writer.writerow(["平均AI置信度", f"{self.stats['avg_flag_score']:.3f}"])
                writer.writerow([
                    "平均反驳置信度",
                    f"{self.stats['avg_rebuttal_confidence']:.3f}"
                ])
                writer.writerow(["正向证据数", self.stats["positive_evidence"]])
                writer.writerow(["反向证据数", self.stats["negative_evidence"]])
                writer.writerow(["生成时间", self.stats["generate_time"]])
                writer.writerow([])

                # 指控类型分布
                writer.writerow(["指控类型", "病例数"])
                for charge, count in self.stats["charge_type_distribution"].items():
                    writer.writerow([charge, count])
                writer.writerow([])

                # 科室分布
                writer.writerow(["科室", "病例数"])
                for dept, count in self.stats["department_distribution"].items():
                    writer.writerow([dept, count])
                writer.writerow([])

                # DRG分布
                writer.writerow(["DRG编码", "病例数"])
                for drg, count in self.stats["drg_distribution"].items():
                    writer.writerow([drg, count])

            logger.info(f"CSV统计报告已导出: {output_path}")
            return True
        except Exception as e:
            logger.error(f"CSV导出失败: {e}")
            return False

    def render_html(self, output_path: Optional[str] = None) -> str:
        """渲染HTML统计报告

        Args:
            output_path: 可选，输出HTML文件路径

        Returns:
            str HTML内容
        """
        if not self.stats:
            self.generate_stats()

        # 准备图表数据
        dept_labels = list(self.stats["department_distribution"].keys())
        dept_values = list(self.stats["department_distribution"].values())

        charge_labels = list(self.stats["charge_type_distribution"].keys())
        charge_values = list(self.stats["charge_type_distribution"].values())

        drg_labels = list(self.stats["drg_distribution"].keys())
        drg_values = list(self.stats["drg_distribution"].values())

        confidence_labels = list(self.stats["confidence_distribution"].keys())
        confidence_values = list(self.stats["confidence_distribution"].values())

        # JS图表数据（内嵌到HTML）
        dept_chart_data = self._make_chart_data(dept_labels, dept_values)
        charge_chart_data = self._make_chart_data(charge_labels, charge_values)
        drg_chart_data = self._make_chart_data(drg_labels, drg_values)
        confidence_chart_data = self._make_chart_data(
            confidence_labels, confidence_values
        )

        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>医保AI审计辩护人 - 统计报告</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: "Microsoft YaHei", "PingFang SC", Arial, sans-serif;
            background: #f5f7fa;
            padding: 20px;
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        .header {{
            background: linear-gradient(135deg, #1890ff 0%, #096dd9 100%);
            color: white;
            padding: 30px;
            border-radius: 12px;
            margin-bottom: 24px;
            box-shadow: 0 4px 12px rgba(24, 144, 255, 0.3);
        }}
        .header h1 {{ font-size: 28px; margin-bottom: 8px; }}
        .header .subtitle {{ opacity: 0.9; font-size: 14px; }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .stat-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}
        .stat-card .label {{
            color: #8c8c8c;
            font-size: 13px;
            margin-bottom: 8px;
        }}
        .stat-card .value {{
            font-size: 28px;
            font-weight: bold;
            color: #262626;
        }}
        .stat-card .value.blue {{ color: #1890ff; }}
        .stat-card .value.green {{ color: #52c41a; }}
        .stat-card .value.orange {{ color: #fa8c16; }}
        .stat-card .value.red {{ color: #ff4d4f; }}
        .charts-grid {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 24px;
            margin-bottom: 24px;
        }}
        @media (max-width: 768px) {{
            .charts-grid {{ grid-template-columns: 1fr; }}
        }}
        .chart-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}
        .chart-card h3 {{
            font-size: 16px;
            color: #262626;
            margin-bottom: 16px;
            padding-bottom: 12px;
            border-bottom: 1px solid #f0f0f0;
        }}
        .chart-container {{ position: relative; height: 280px; }}
        .table-section {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            margin-bottom: 24px;
        }}
        .table-section h3 {{
            font-size: 16px;
            color: #262626;
            margin-bottom: 16px;
        }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #f0f0f0;
        }}
        th {{ background: #fafafa; font-weight: 600; color: #262626; }}
        tr:hover {{ background: #f5f5f5; }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 12px;
        }}
        .badge.high {{ background: #fff1f0; color: #cf1322; }}
        .badge.medium {{ background: #fff7e6; color: #d46b08; }}
        .badge.low {{ background: #f6ffed; color: #389e0d; }}
        .footer {{
            text-align: center;
            color: #8c8c8c;
            font-size: 12px;
            padding: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>医保AI审计辩护人 - 统计报告</h1>
            <div class="subtitle">生成时间: {self.stats['generate_time']}</div>
        </div>

        <div class="stats-grid">
            <div class="stat-card">
                <div class="label">总病例数</div>
                <div class="value blue">{self.stats['total_cases']}</div>
            </div>
            <div class="stat-card">
                <div class="label">总费用</div>
                <div class="value">¥{self.stats['total_cost']:,.2f}</div>
            </div>
            <div class="stat-card">
                <div class="label">平均费用</div>
                <div class="value">¥{self.stats['avg_cost']:,.2f}</div>
            </div>
            <div class="stat-card">
                <div class="label">平均AI置信度</div>
                <div class="value orange">{self.stats['avg_flag_score']:.3f}</div>
            </div>
            <div class="stat-card">
                <div class="label">平均反驳置信度</div>
                <div class="value green">{self.stats['avg_rebuttal_confidence']:.3f}</div>
            </div>
            <div class="stat-card">
                <div class="label">正向证据 / 反向证据</div>
                <div class="value">{self.stats['positive_evidence']} / {self.stats['negative_evidence']}</div>
            </div>
        </div>

        <div class="charts-grid">
            <div class="chart-card">
                <h3>科室分布</h3>
                <div class="chart-container">
                    <canvas id="deptChart"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <h3>指控类型分布</h3>
                <div class="chart-container">
                    <canvas id="chargeChart"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <h3>DRG病组分布</h3>
                <div class="chart-container">
                    <canvas id="drgChart"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <h3>置信度区间分布</h3>
                <div class="chart-container">
                    <canvas id="confidenceChart"></canvas>
                </div>
            </div>
        </div>

        <div class="table-section">
            <h3>科室-指控类型交叉分析（高频拒付路径）</h3>
            <table>
                <thead>
                    <tr>
                        <th>科室</th>
                        <th>指控类型</th>
                        <th>病例数</th>
                        <th>占比</th>
                        <th>风险等级</th>
                    </tr>
                </thead>
                <tbody>
"""

        # 添加交叉分析表格数据
        for dept, charges in self.stats["dept_charge_matrix"].items():
            for charge, count in charges.items():
                percentage = (count / self.stats["total_cases"]) * 100
                # 根据占比确定风险等级
                if percentage >= 15:
                    badge_class = "high"
                    risk = "高风险"
                elif percentage >= 8:
                    badge_class = "medium"
                    risk = "中风险"
                else:
                    badge_class = "low"
                    risk = "低风险"

                html_content += f"""
                    <tr>
                        <td>{dept}</td>
                        <td>{charge}</td>
                        <td>{count}</td>
                        <td>{percentage:.1f}%</td>
                        <td><span class="badge {badge_class}">{risk}</span></td>
                    </tr>
"""

        html_content += """
                </tbody>
            </table>
        </div>

        <div class="footer">
            医保AI审计辩护人统计报告 | 由 AI 自动生成
        </div>
    </div>

    <script>
        // 图表颜色配置
        const colors = [
            '#1890ff', '#52c41a', '#fa8c16', '#ff4d4f', '#722ed1',
            '#13c2c2', '#eb2f96', '#faad14', '#a0d911', '#2f54eb'
        ];

        const deptChartData = """ + dept_chart_data + """;
        const chargeChartData = """ + charge_chart_data + """;
        const drgChartData = """ + drg_chart_data + """;
        const confidenceChartData = """ + confidence_chart_data + """;

        // 科室分布柱状图
        new Chart(document.getElementById('deptChart'), {
            type: 'bar',
            data: {
                labels: deptChartData.labels,
                datasets: [{
                    label: '病例数',
                    data: deptChartData.values,
                    backgroundColor: colors,
                    borderRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    y: { beginAtZero: true }
                }
            }
        });

        // 指控类型饼图
        new Chart(document.getElementById('chargeChart'), {
            type: 'pie',
            data: {
                labels: chargeChartData.labels,
                datasets: [{
                    data: chargeChartData.values,
                    backgroundColor: colors.slice(0, chargeChartData.labels.length),
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'right' }
                }
            }
        });

        // DRG分布柱状图
        new Chart(document.getElementById('drgChart'), {
            type: 'bar',
            data: {
                labels: drgChartData.labels,
                datasets: [{
                    label: '病例数',
                    data: drgChartData.values,
                    backgroundColor: colors,
                    borderRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    y: { beginAtZero: true }
                }
            }
        });

        // 置信度区间柱状图
        new Chart(document.getElementById('confidenceChart'), {
            type: 'bar',
            data: {
                labels: confidenceChartData.labels,
                datasets: [{
                    label: '病例数',
                    data: confidenceChartData.values,
                    backgroundColor: ['#52c41a', '#fa8c16', '#ff4d4f'],
                    borderRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    y: { beginAtZero: true }
                }
            }
        });
    </script>
</body>
</html>"""

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html_content)
            logger.info(f"HTML统计报告已生成: {output_path}")

        return html_content

    def _make_chart_data(self, labels: list, values: list) -> str:
        """生成Chart.js数据字符串

        Args:
            labels: 标签列表
            values: 数值列表

        Returns:
            str JSON格式的图表数据
        """
        import json
        return json.dumps(
            {"labels": labels, "values": values},
            ensure_ascii=False
        )

    def get_summary_text(self) -> str:
        """获取文本格式的统计摘要

        Returns:
            str 统计摘要文本
        """
        if not self.stats:
            self.generate_stats()

        lines = [
            "=" * 50,
            "医保AI审计辩护人 - 批量处理统计报告",
            "=" * 50,
            f"生成时间: {self.stats['generate_time']}",
            "",
            "【基本统计】",
            f"  总病例数: {self.stats['total_cases']}",
            f"  总费用: ¥{self.stats['total_cost']:,.2f}",
            f"  平均费用: ¥{self.stats['avg_cost']:,.2f}",
            f"  平均AI置信度: {self.stats['avg_flag_score']:.3f}",
            f"  平均反驳置信度: {self.stats['avg_rebuttal_confidence']:.3f}",
            f"  正向证据: {self.stats['positive_evidence']}",
            f"  反向证据: {self.stats['negative_evidence']}",
            "",
            "【指控类型分布】",
        ]

        for charge, count in self.stats["charge_type_distribution"].items():
            lines.append(f"  {charge}: {count}")

        lines.extend([
            "",
            "【科室分布 TOP5】",
        ])

        for dept, count in list(self.stats["department_distribution"].items())[:5]:
            lines.append(f"  {dept}: {count}")

        lines.extend([
            "",
            "【DRG病组分布 TOP5】",
        ])

        for drg, count in list(self.stats["drg_distribution"].items())[:5]:
            lines.append(f"  {drg}: {count}")

        lines.append("=" * 50)

        return "\n".join(lines)


def generate_summary_report(
    results: dict,
    output_dir: str = ".",
    html_output: str = "summary_report.html",
    csv_output: str = "summary_report.csv",
) -> dict:
    """生成批量处理统计报告的便捷函数

    Args:
        results: dict[case_id, PipelineResult] 批量处理结果
        output_dir: 输出目录
        html_output: HTML报告文件名
        csv_output: CSV报告文件名

    Returns:
        dict 统计数据
    """
    reporter = SummaryReporter(results)
    stats = reporter.generate_stats()

    # 导出HTML报告
    html_path = str(Path(output_dir) / html_output)
    reporter.render_html(html_path)

    # 导出CSV报告
    csv_path = str(Path(output_dir) / csv_output)
    reporter.export_csv(csv_path)

    return stats