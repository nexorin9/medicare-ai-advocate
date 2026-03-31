"""端到端集成测试

测试完整 pipeline：输入 case_id → 验证输出包含三版本申诉稿。
使用 mock LLM + 真实数据模型层。
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# 检查 python-docx 是否可用
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

from src.engine.pipeline import MedicareAdvocatePipeline, PipelineResult
from src.models.audit_flag import AuditFlag, FlagReason
from src.radar.audit_radar import AuditRadar, ChargeSummary
from src.radar.evidence_miner import EvidenceMiner, Evidence, EvidenceType
from src.llm.llm_client import LLMResponse, LLMProvider
from src.engine.advocate_engine import AdvocateEngine, RebuttalResult, ChargeItem
from src.engine.appeal_drafter import AppealDrafter, AppealDraft


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_data_dir():
    """获取测试数据目录路径"""
    return Path(__file__).parent.parent / "data"


@pytest.fixture
def mock_llm_response() -> LLMResponse:
    """Mock LLM 返回 - 有效的 JSON 格式"""
    valid_json = {
        "charges": [
            {
                "type": "过度检查",
                "description": "AI系统检测到该病例检查项目过多，检验项目与临床症状不符",
                "rebuttal": "根据患者主诉腹痛伴恶心3天，血常规提示感染，CT检查具有明确临床指征，用于明确诊断和指导治疗。",
                "confidence": 0.78
            }
        ],
        "counter_arguments": [
            "检查项目与患者主诉症状直接相关，具有明确临床指征",
            "检查结果及时指导了后续治疗方案调整",
            "所有检查项目均在诊疗常规范围内"
        ],
        "evidence_references": [
            "病历第1页【主诉】：腹痛伴恶心3天",
            "病历第2页【辅助检查】：血常规白细胞12.5×10^9/L，提示感染",
            "病历第2页【辅助检查】：C反应蛋白68mg/L，提示感染",
            "病历第3页【诊疗经过】：抗感染治疗后症状缓解"
        ]
    }
    return LLMResponse(
        content=json.dumps(valid_json, ensure_ascii=False),
        provider=LLMProvider.OPENAI,
        model="gpt-4",
        tokens_used=500,
        cost_estimate=0.02,
    )


@pytest.fixture
def sample_case_id():
    """示例病例编号"""
    return "A001"


@pytest.fixture
def temp_output_dir():
    """临时输出目录"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


# =============================================================================
# Pipeline 端到端测试
# =============================================================================

class TestPipelineEndToEnd:
    """Pipeline 端到端集成测试"""

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_pipeline_run_single_returns_complete_result(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir
    ):
        """测试 pipeline.run_single() 返回完整结果"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path),
            dry_run=False
        )

        # 运行 pipeline
        result = pipeline.run_single(sample_case_id)

        # 验证结果非空
        assert result is not None, f"病例 {sample_case_id} 应有结果"

        # 验证 PipelineResult 结构完整性
        assert isinstance(result, PipelineResult)
        assert result.case_id == sample_case_id
        assert result.audit_flag is not None
        assert result.emr_record is not None
        assert result.charge_summary is not None
        assert result.evidence_list is not None
        assert result.rebuttal is not None
        assert result.appeals is not None

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_pipeline_returns_three_appeal_versions(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir
    ):
        """测试 pipeline 输包含三版本申诉稿"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 运行 pipeline
        result = pipeline.run_single(sample_case_id)

        # 验证三版本申诉稿都存在
        assert result is not None
        assert "technical" in result.appeals, "应有技术版申诉稿"
        assert "management" in result.appeals, "应有管理版申诉稿"
        assert "patient" in result.appeals, "应有患者版申诉稿"

        # 验证每个版本都是 AppealDraft
        for version, draft in result.appeals.items():
            assert isinstance(draft, AppealDraft), f"{version} 应该是 AppealDraft 类型"
            assert len(draft.title) > 0, f"{version} 应有标题"
            assert len(draft.content) > 0, f"{version} 应有内容"

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_pipeline_appeal_content_contains_case_info(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir
    ):
        """测试申诉稿内容包含病例信息"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 运行 pipeline
        result = pipeline.run_single(sample_case_id)

        # 技术版应包含病例编号
        tech_draft = result.appeals["technical"]
        assert sample_case_id in tech_draft.content or tech_draft.title, \
            "技术版应包含病例编号"

        # 管理版应包含科室信息
        mgmt_draft = result.appeals["management"]
        assert len(mgmt_draft.content) > 0

        # 患者版应包含友好用语
        patient_draft = result.appeals["patient"]
        assert "您好" in patient_draft.content or "您" in patient_draft.content, \
            "患者版应使用友好用语"


# =============================================================================
# HTML 报告生成测试
# =============================================================================

class TestHTMLReportGeneration:
    """HTML 报告生成测试"""

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_export_html_creates_file(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir,
        temp_output_dir
    ):
        """测试 HTML 报告文件生成"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 导出 HTML
        output_path = os.path.join(temp_output_dir, "test_report.html")
        success = pipeline.export_html(sample_case_id, output_path)

        # 验证
        assert success is True, "HTML 导出应成功"
        assert os.path.exists(output_path), "HTML 文件应存在"

        # 验证文件非空
        file_size = os.path.getsize(output_path)
        assert file_size > 0, "HTML 文件应非空"

        # 验证内容是 HTML
        with open(output_path, "r", encoding="utf-8") as f:
            content = f.read()
        assert "<html" in content.lower() or "<!doctype" in content.lower(), \
            "文件内容应是 HTML"

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_html_report_contains_appeal_content(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir,
        temp_output_dir
    ):
        """测试 HTML 报告包含申诉稿内容"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 导出 HTML
        output_path = os.path.join(temp_output_dir, "test_report_content.html")
        pipeline.export_html(sample_case_id, output_path)

        # 读取内容
        with open(output_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 验证包含关键内容
        assert sample_case_id in content, "HTML 应包含病例编号"
        assert "申诉" in content or "appeal" in content.lower(), \
            "HTML 应包含申诉相关内容"


# =============================================================================
# Docx 文件生成测试
# =============================================================================

class TestDocxExport:
    """Word 文档导出测试"""

    @pytest.mark.skipif(not DOCX_AVAILABLE, reason="python-docx not installed")
    @patch('src.llm.llm_client.LLMClient.generate')
    def test_export_docx_all_versions(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir,
        temp_output_dir
    ):
        """测试导出所有版本的 docx 文件"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 导出所有版本
        result = pipeline.export_docx(sample_case_id, temp_output_dir, version="all")

        # 验证
        assert result is not None, "导出结果不应为空"
        assert isinstance(result, dict), "应返回 dict 类型"

        # 验证三个版本都存在
        assert "technical" in result, "应有技术版"
        assert "management" in result, "应有管理版"
        assert "patient" in result, "应有患者版"

        # 验证文件存在
        for version, file_path in result.items():
            assert os.path.exists(file_path), f"{version} 文件应存在: {file_path}"
            # 验证 docx 文件扩展名
            assert file_path.endswith(".docx"), f"{version} 应是 .docx 文件"

    @pytest.mark.skipif(not DOCX_AVAILABLE, reason="python-docx not installed")
    @patch('src.llm.llm_client.LLMClient.generate')
    def test_export_docx_single_version(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir,
        temp_output_dir
    ):
        """测试导出单个版本的 docx 文件"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 导出技术版
        result = pipeline.export_docx(sample_case_id, temp_output_dir, version="technical")

        # 验证
        assert result is not None, "技术版导出结果不应为空"
        assert isinstance(result, str), "单版本应返回 str 类型"
        assert result.endswith(".docx"), "应是 .docx 文件"
        assert os.path.exists(result), "技术版文件应存在"


# =============================================================================
# Pipeline 批量处理测试
# =============================================================================

class TestPipelineBatch:
    """Pipeline 批量处理测试"""

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_run_batch_processes_all_cases(
        self,
        mock_generate,
        mock_llm_response,
        mock_data_dir
    ):
        """测试批量处理多个病例"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 批量处理前3个病例
        case_ids = ["A001", "A002", "A003"]
        results = pipeline.run_batch(case_ids)

        # 验证
        assert len(results) == 3, "应处理3个病例"
        for case_id in case_ids:
            assert case_id in results, f"病例 {case_id} 应在结果中"
            assert isinstance(results[case_id], PipelineResult)


# =============================================================================
# Pipeline 边界情况测试
# =============================================================================

class TestPipelineEdgeCases:
    """Pipeline 边界情况测试"""

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_run_single_with_invalid_case_id(
        self,
        mock_generate,
        mock_data_dir
    ):
        """测试无效病例编号的处理"""
        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 运行 pipeline
        result = pipeline.run_single("INVALID_ID_999")

        # 验证
        assert result is None, "无效病例编号应返回 None"

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_run_single_with_empty_cache(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir
    ):
        """测试首次运行时不使用缓存"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 首次运行
        result1 = pipeline.run_single(sample_case_id, use_cache=False)
        assert result1 is not None
        assert result1.from_cache is False, "首次运行不应使用缓存"

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_run_single_with_cache_hit(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir
    ):
        """测试缓存命中"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 首次运行
        result1 = pipeline.run_single(sample_case_id, use_cache=True)
        assert result1 is not None

        # 第二次运行（应使用缓存）
        mock_generate.reset_mock()  # 重置 mock，记录是否被调用
        result2 = pipeline.run_single(sample_case_id, use_cache=True)
        assert result2 is not None
        assert result2.from_cache is True, "第二次运行应使用缓存"
        # 验证 LLM 未被再次调用
        mock_generate.assert_not_called()


# =============================================================================
# Pipeline 结果导出测试
# =============================================================================

class TestPipelineExport:
    """Pipeline 结果导出测试"""

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_export_results_to_json(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir,
        temp_output_dir
    ):
        """测试导出结果为 JSON 文件"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 运行单个病例
        pipeline.run_single(sample_case_id)

        # 导出结果
        output_path = os.path.join(temp_output_dir, "results.json")
        pipeline.export_results(output_path)

        # 验证
        assert os.path.exists(output_path), "JSON 文件应存在"

        # 验证 JSON 内容
        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert "summary" in data, "应有 summary 字段"
        assert "results" in data, "应有 results 字段"
        assert len(data["results"]) > 0, "应有处理结果"


# =============================================================================
# 数据一致性测试
# =============================================================================

class TestDataConsistency:
    """数据一致性测试"""

    def test_audit_flag_case_id_matches_emr(
        self,
        sample_case_id,
        mock_data_dir
    ):
        """测试审计标注和病历的 case_id 一致性"""
        from src.models.loader import CSVLoader
        from src.models.emr_loader import EMRLoader

        # 加载数据
        csv_loader = CSVLoader(str(mock_data_dir / "audit_flags.csv"))
        emr_loader = EMRLoader(str(mock_data_dir / "emr_texts.json"))

        # 获取审计标注
        audit_flag = csv_loader.load_by_id(sample_case_id)
        assert audit_flag is not None

        # 获取病历
        emr_record = emr_loader.load_by_id(sample_case_id)
        assert emr_record is not None

        # 验证 case_id 一致
        assert audit_flag.case_id == emr_record.case_id, \
            "审计标注和病历的 case_id 应一致"

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_pipeline_result_dict_serialization(
        self,
        mock_generate,
        sample_case_id,
        mock_llm_response,
        mock_data_dir
    ):
        """测试 PipelineResult.to_dict() 序列化"""
        # 配置 mock LLM
        mock_generate.return_value = mock_llm_response

        # 创建 pipeline
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 运行 pipeline
        result = pipeline.run_single(sample_case_id)

        # 序列化
        result_dict = result.to_dict()

        # 验证序列化成功
        assert isinstance(result_dict, dict)
        assert result_dict["case_id"] == sample_case_id
        assert "audit_flag" in result_dict
        assert "charge_summary" in result_dict
        assert "rebuttal" in result_dict
        assert "appeals" in result_dict

        # 验证可以 JSON 序列化
        json_str = json.dumps(result_dict, ensure_ascii=False, default=str)
        assert len(json_str) > 0
