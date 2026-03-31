"""Word文档导出器 - 将申诉草稿导出为.docx格式"""

import logging
from pathlib import Path
from typing import Optional

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from src.engine.pipeline import MedicareAdvocatePipeline
from src.engine.appeal_drafter import AppealDraft

logger = logging.getLogger(__name__)


class DocxExporter:
    """Word文档导出器

    将三版本申诉草稿导出为.docx文件：
    - 技术版：给医保局审核员，证据链完整
    - 管理版：给科主任，重点说明科室管理和整改措施
    - 患者版：给患者，通俗易懂，避免专业术语
    """

    def __init__(self, pipeline: Optional[MedicareAdvocatePipeline] = None):
        """初始化导出器

        Args:
            pipeline: MedicareAdvocatePipeline实例，若不提供则创建新实例
        """
        self.pipeline = pipeline or MedicareAdvocatePipeline()

    def _create_document(self, title: str) -> Document:
        """创建新文档并设置默认样式

        Args:
            title: 文档标题

        Returns:
            Document对象
        """
        doc = Document()

        # 设置默认字体（宋体/黑体）
        style = doc.styles['Normal']
        font = style.font
        font.name = '宋体'
        font.size = Pt(11)

        # 设置默认段落样式
        style.paragraph_format.line_spacing = 1.5

        return doc

    def _add_heading(self, doc: Document, text: str, level: int = 1):
        """添加标题

        Args:
            doc: Document对象
            text: 标题文本
            level: 标题级别（1-3）
        """
        heading = doc.add_heading(text, level=level)
        heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
        # 设置标题字体
        for run in heading.runs:
            run.font.name = '黑体'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

    def _add_paragraph(self, doc: Document, text: str, bold: bool = False,
                      highlight: bool = False):
        """添加段落

        Args:
            doc: Document对象
            text: 段落文本
            bold: 是否加粗
            highlight: 是否高亮显示
        """
        para = doc.add_paragraph()
        run = para.add_run(text)
        run.bold = bold
        if highlight:
            # 高亮显示（黄色背景）
            run.font.highlight_color = 7  # WD_COLOR_INDEX.YELLOW
        return para

    def _add_separator(self, doc: Document):
        """添加分隔线"""
        doc.add_paragraph("-" * 40)

    def _format_content(self, doc: Document, content: str):
        """将文本内容格式化为文档

        Args:
            doc: Document对象
            content: 申诉草稿内容
        """
        lines = content.split("\n")

        for line in lines:
            # 跳过空行但保留结构
            if not line.strip():
                doc.add_paragraph()
                continue

            # 判断标题行（一、二、三... 或 （一）（二）... 或 ====）
            stripped = line.strip()
            if stripped.startswith("一、") or stripped.startswith("二、") or \
               stripped.startswith("三、") or stripped.startswith("四、") or \
               stripped.startswith("五、") or stripped.startswith("六、") or \
               stripped.startswith("七、"):
                # 一级标题
                self._add_heading(doc, stripped, level=1)
            elif stripped.startswith("（") and "）" in stripped:
                # 加粗项（指控点等）
                self._add_paragraph(doc, stripped, bold=True)
            elif stripped.startswith("=="):  # 患者版分隔线
                self._add_separator(doc)
            elif stripped.startswith("---"):  # 通用分隔线
                self._add_separator(doc)
            elif "：" in stripped and len(stripped) < 50:
                # 键值对格式，加粗键
                parts = stripped.split("：", 1)
                if len(parts) == 2:
                    para = doc.add_paragraph()
                    run_key = para.add_run(parts[0] + "：")
                    run_key.bold = True
                    para.add_run(parts[1])
                else:
                    self._add_paragraph(doc, stripped)
            elif stripped.startswith("关于病例") and "申诉" in stripped:
                # 文档主标题
                self._add_heading(doc, stripped, level=0)
            elif stripped.startswith("科室关于") or stripped.startswith("尊敬的患者"):
                # 文档主标题
                self._add_heading(doc, stripped, level=0)
            else:
                # 普通段落
                self._add_paragraph(doc, stripped)

    def export_technical(self, case_id: str, output_dir: str = ".") -> Optional[str]:
        """导出技术版申诉草稿

        Args:
            case_id: 病例编号
            output_dir: 输出目录

        Returns:
            导出文件路径，失败返回None
        """
        logger.info(f"导出技术版申诉草稿: case_id={case_id}")

        result = self.pipeline.run_single(case_id)
        if result is None:
            logger.error(f"未找到病例: {case_id}")
            return None

        appeal = result.appeals.get("technical")
        if appeal is None:
            logger.error(f"技术版申诉草稿不存在")
            return None

        doc = self._create_document(appeal.title)
        self._format_content(doc, appeal.content)

        # 保存文件
        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        output_file = output_dir_path / f"{case_id}_申诉说明书_技术版.docx"
        doc.save(str(output_file))

        logger.info(f"技术版申诉草稿已导出: {output_file}")
        return str(output_file)

    def export_management(self, case_id: str, output_dir: str = ".") -> Optional[str]:
        """导出管理版申诉草稿

        Args:
            case_id: 病例编号
            output_dir: 输出目录

        Returns:
            导出文件路径，失败返回None
        """
        logger.info(f"导出管理版申诉草稿: case_id={case_id}")

        result = self.pipeline.run_single(case_id)
        if result is None:
            logger.error(f"未找到病例: {case_id}")
            return None

        appeal = result.appeals.get("management")
        if appeal is None:
            logger.error(f"管理版申诉草稿不存在")
            return None

        doc = self._create_document(appeal.title)
        self._format_content(doc, appeal.content)

        # 保存文件
        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        output_file = output_dir_path / f"{case_id}_科室说明_管理版.docx"
        doc.save(str(output_file))

        logger.info(f"管理版申诉草稿已导出: {output_file}")
        return str(output_file)

    def export_patient(self, case_id: str, output_dir: str = ".") -> Optional[str]:
        """导出患者版申诉草稿

        Args:
            case_id: 病例编号
            output_dir: 输出目录

        Returns:
            导出文件路径，失败返回None
        """
        logger.info(f"导出患者版申诉草稿: case_id={case_id}")

        result = self.pipeline.run_single(case_id)
        if result is None:
            logger.error(f"未找到病例: {case_id}")
            return None

        appeal = result.appeals.get("patient")
        if appeal is None:
            logger.error(f"患者版申诉草稿不存在")
            return None

        doc = self._create_document(appeal.title)
        self._format_content(doc, appeal.content)

        # 保存文件
        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        output_file = output_dir_path / f"{case_id}_患者费用说明_患者版.docx"
        doc.save(str(output_file))

        logger.info(f"患者版申诉草稿已导出: {output_file}")
        return str(output_file)

    def export_all(self, case_id: str, output_dir: str = ".") -> dict[str, str]:
        """导出所有版本申诉草稿

        Args:
            case_id: 病例编号
            output_dir: 输出目录

        Returns:
            dict: 版本名称 -> 导出文件路径
        """
        logger.info(f"导出全部版本申诉草稿: case_id={case_id}")

        results = {}
        failed = []

        # 导出技术版
        path = self.export_technical(case_id, output_dir)
        if path:
            results["technical"] = path
        else:
            failed.append("technical")

        # 导出管理版
        path = self.export_management(case_id, output_dir)
        if path:
            results["management"] = path
        else:
            failed.append("management")

        # 导出患者版
        path = self.export_patient(case_id, output_dir)
        if path:
            results["patient"] = path
        else:
            failed.append("patient")

        if failed:
            logger.warning(f"部分版本导出失败: {failed}")
        else:
            logger.info(f"全部版本导出成功: {list(results.keys())}")

        return results
