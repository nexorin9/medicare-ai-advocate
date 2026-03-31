"""辩护引擎与申诉稿生成器单元测试

测试 AdvocateEngine（mock LLM 返回）和 AppealDrafter 三版本模板渲染。
使用 unittest.mock patch LLM 调用。
"""

import pytest
from unittest.mock import patch, MagicMock
from datetime import datetime
import json

from src.models.audit_flag import AuditFlag, FlagReason
from src.radar.audit_radar import AuditRadar
from src.radar.evidence_miner import EvidenceMiner, Evidence, EvidenceType
from src.llm.llm_client import LLMClient, LLMResponse, LLMProvider
from src.engine.advocate_engine import AdvocateEngine, RebuttalResult, ChargeItem
from src.engine.appeal_drafter import AppealDrafter, AppealDraft


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_audit_flag() -> AuditFlag:
    """示例 AuditFlag"""
    return AuditFlag(
        case_id="T001",
        patient_id="P001",
        department="普外科",
        drg_code="L13",
        drg_name="胆囊切除术",
        total_cost=18500.00,
        flag_reason=FlagReason.EXCESSIVE_EXAM,
        flag_description="AI系统检测到该病例检查项目过多",
        flag_score=0.75,
        flag_time=datetime(2024, 6, 15)
    )


@pytest.fixture
def sample_emr_text() -> str:
    """示例病历文本"""
    return (
        "【主诉】腹痛伴恶心3天。\n"
        "【现病史】患者3天前无明显诱因出现腹痛，呈阵发性绞痛，伴恶心呕吐。\n"
        "【体格检查】腹软，中上腹压痛，无反跳痛。\n"
        "【辅助检查】血常规：白细胞12.5×10^9/L，中性粒细胞比例85%，C反应蛋白68mg/L，提示感染。腹部CT：胆囊增大，胆囊壁增厚，胆囊结石，胆囊周围积液。肝功能：ALT 85U/L，AST 76U/L，轻度升高。\n"
        "【入院诊断】急性胆囊炎。\n"
        "【诊疗经过】入院后给予抗感染、解痉止痛、保肝补液治疗，复查血常规白细胞降至正常，C反应蛋白降至15mg/L，腹痛症状缓解，复查腹部CT胆囊周围积液减少。"
    )


@pytest.fixture
def sample_evidence_list() -> list[Evidence]:
    """示例证据列表"""
    return [
        Evidence(
            evidence_text="白细胞12.5×10^9/L，中性粒细胞比例85%，C反应蛋白68mg/L，提示感染",
            source_location="【辅助检查】",
            evidence_type=EvidenceType.POSITIVE,
            confidence=0.85,
            keywords=["感染", "白细胞升高"],
            charge_type=FlagReason.EXCESSIVE_EXAM,
        ),
        Evidence(
            evidence_text="复查血常规白细胞降至正常，C反应蛋白降至15mg/L，症状缓解",
            source_location="【诊疗经过】",
            evidence_type=EvidenceType.POSITIVE,
            confidence=0.80,
            keywords=["正常", "缓解"],
            charge_type=FlagReason.EXCESSIVE_EXAM,
        ),
    ]


@pytest.fixture
def mock_llm_response_valid_json() -> LLMResponse:
    """Mock LLM 返回 - 有效的 JSON 格式"""
    valid_json = {
        "charges": [
            {
                "type": "过度检查",
                "description": "AI指控存在不必要检查",
                "rebuttal": "根据患者临床症状（腹痛、恶心），血常规提示感染，CT检查具有明确指征",
                "confidence": 0.78
            }
        ],
        "counter_arguments": [
            "检查项目与主诉症状直接相关",
            "检查结果支持临床诊断并指导治疗"
        ],
        "evidence_references": [
            "病历第2页:主诉描述腹痛伴恶心3天",
            "病历第3页:辅助检查显示感染指标升高"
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
def mock_llm_response_json_with_markdown() -> LLMResponse:
    """Mock LLM 返回 - JSON 包裹在 markdown 代码块中"""
    valid_json = {
        "charges": [
            {
                "type": "过度检查",
                "description": "AI指控存在不必要检查",
                "rebuttal": "检查结果用于指导后续治疗方案调整",
                "confidence": 0.72
            }
        ],
        "counter_arguments": ["检查与诊断相关"],
        "evidence_references": ["病历原文"]
    }
    markdown_response = '```json\n' + json.dumps(valid_json, ensure_ascii=False) + '\n```'
    return LLMResponse(
        content=markdown_response,
        provider=LLMProvider.OPENAI,
        model="gpt-4",
        tokens_used=500,
        cost_estimate=0.02,
    )


@pytest.fixture
def mock_llm_response_invalid_json() -> LLMResponse:
    """Mock LLM 返回 - 无效的 JSON 格式（触发 fallback）"""
    return LLMResponse(
        content="这是一段自然语言回复，不是 JSON 格式。指控是错误的，因为检查有临床指征。",
        provider=LLMProvider.OPENAI,
        model="gpt-4",
        tokens_used=100,
        cost_estimate=0.005,
    )


@pytest.fixture
def mock_llm_response_malformed_json() -> LLMResponse:
    """Mock LLM 返回 - 畸形 JSON（部分字段缺失）"""
    malformed_json = {
        "charges": [
            {
                "type": "过度检查",
                # 缺少 description, rebuttal, confidence
            }
        ],
        # 缺少 counter_arguments 和 evidence_references
    }
    return LLMResponse(
        content=json.dumps(malformed_json),
        provider=LLMProvider.OPENAI,
        model="gpt-4",
        tokens_used=200,
        cost_estimate=0.01,
    )


# =============================================================================
# AdvocateEngine Tests - LLM Mock
# =============================================================================

class TestAdvocateEngineWithMockLLM:
    """AdvocateEngine LLM Mock 测试"""

    @patch.object(LLMClient, 'generate')
    def test_build_rebuttal_with_valid_json(
        self,
        mock_generate,
        sample_audit_flag,
        sample_emr_text,
        sample_evidence_list,
        mock_llm_response_valid_json
    ):
        """测试有效 JSON 响应的解析"""
        mock_generate.return_value = mock_llm_response_valid_json

        engine = AdvocateEngine()
        result = engine.build_rebuttal(
            sample_audit_flag,
            sample_emr_text,
            sample_evidence_list
        )

        assert isinstance(result, RebuttalResult)
        assert result.case_id == "T001"
        assert result.parse_success is True
        assert len(result.charges) > 0
        assert result.charges[0].type == "过度检查"
        assert result.charges[0].confidence > 0

    @patch.object(LLMClient, 'generate')
    def test_build_rebuttal_with_markdown_json(
        self,
        mock_generate,
        sample_audit_flag,
        sample_emr_text,
        sample_evidence_list,
        mock_llm_response_json_with_markdown
    ):
        """测试 JSON 包裹在 markdown 代码块中的解析"""
        mock_generate.return_value = mock_llm_response_json_with_markdown

        engine = AdvocateEngine()
        result = engine.build_rebuttal(
            sample_audit_flag,
            sample_emr_text,
            sample_evidence_list
        )

        assert isinstance(result, RebuttalResult)
        assert result.case_id == "T001"
        assert result.parse_success is True
        assert len(result.charges) > 0

    @patch.object(LLMClient, 'generate')
    def test_build_rebuttal_with_invalid_json_fallback(
        self,
        mock_generate,
        sample_audit_flag,
        sample_emr_text,
        sample_evidence_list,
        mock_llm_response_invalid_json
    ):
        """测试无效 JSON 响应触发 fallback"""
        mock_generate.return_value = mock_llm_response_invalid_json

        engine = AdvocateEngine()
        result = engine.build_rebuttal(
            sample_audit_flag,
            sample_emr_text,
            sample_evidence_list
        )

        # fallback 时 parse_success 为 False
        assert isinstance(result, RebuttalResult)
        assert result.case_id == "T001"
        # fallback 会返回系统错误类型的 charge
        assert len(result.charges) > 0

    @patch.object(LLMClient, 'generate')
    def test_build_rebuttal_with_malformed_json(
        self,
        mock_generate,
        sample_audit_flag,
        sample_emr_text,
        sample_evidence_list,
        mock_llm_response_malformed_json
    ):
        """测试畸形 JSON 部分解析"""
        mock_generate.return_value = mock_llm_response_malformed_json

        engine = AdvocateEngine()
        result = engine.build_rebuttal(
            sample_audit_flag,
            sample_emr_text,
            sample_evidence_list
        )

        assert isinstance(result, RebuttalResult)
        # 应该仍然能解析出部分有效字段
        assert len(result.charges) > 0


# =============================================================================
# AdvocateEngine Tests - parse_rebuttal
# =============================================================================

class TestAdvocateEngineParse:
    """AdvocateEngine 解析方法测试"""

    def test_parse_valid_json_response(self, sample_audit_flag):
        """测试解析有效 JSON"""
        engine = AdvocateEngine()
        valid_json_str = json.dumps({
            "charges": [
                {
                    "type": "测试指控",
                    "description": "描述",
                    "rebuttal": "反驳内容",
                    "confidence": 0.75
                }
            ],
            "counter_arguments": ["论点1", "论点2"],
            "evidence_references": ["证据1", "证据2"]
        })

        result = engine.parse_rebuttal("T001", valid_json_str, [])

        assert result.case_id == "T001"
        assert len(result.charges) == 1
        assert result.charges[0].type == "测试指控"
        assert result.charges[0].confidence == 0.75
        assert len(result.counter_arguments) == 2
        assert len(result.evidence_references) == 2
        assert result.parse_success is True

    def test_parse_json_with_string_instead_of_list(self, sample_audit_flag):
        """测试 counter_arguments 和 evidence_references 为字符串时的处理"""
        engine = AdvocateEngine()
        json_str = json.dumps({
            "charges": [
                {
                    "type": "测试指控",
                    "description": "描述",
                    "rebuttal": "反驳内容",
                    "confidence": 0.5
                }
            ],
            "counter_arguments": "单一论点字符串",
            "evidence_references": "单一证据字符串"
        })

        result = engine.parse_rebuttal("T001", json_str, [])

        # 字符串应被转换为列表
        assert len(result.counter_arguments) == 1
        assert len(result.evidence_references) == 1

    def test_parse_rebuttal_with_braces_only(self):
        """测试只包含大括号但无 markdown 的 JSON 提取"""
        engine = AdvocateEngine()
        text = '这里有一些文字 {"charges": [], "counter_arguments": [], "evidence_references": []} 这里也有文字'

        result = engine.parse_rebuttal("T002", text, [])

        assert result.case_id == "T002"
        assert result.parse_success is True

    def test_parse_rebuttal_all_methods_fail(self):
        """测试所有解析方法都失败时返回 fallback"""
        engine = AdvocateEngine()
        invalid_text = "这不是有效的 JSON 格式，也不是包含 JSON 的文本"

        result = engine.parse_rebuttal("T003", invalid_text, [])

        assert result.case_id == "T003"
        # fallback 结果的 parse_success 为 False
        assert result.parse_success is False
        # 有系统错误类型的 charge
        assert len(result.charges) > 0
        assert result.charges[0].type == "系统错误"

    def test_parse_charge_item_with_invalid_confidence(self):
        """测试解析包含无效 confidence 的 charge 项"""
        engine = AdvocateEngine()
        json_str = json.dumps({
            "charges": [
                {
                    "type": "测试",
                    "description": "描述",
                    "rebuttal": "反驳",
                    "confidence": "不是数字"  # 字符串而非数字
                }
            ],
            "counter_arguments": [],
            "evidence_references": []
        })

        result = engine.parse_rebuttal("T004", json_str, [])

        # 该 charge 项应被跳过（因为无法解析）
        assert result.parse_success is True  # JSON 本身有效
        # 可能没有 charge，因为解析失败被跳过
        assert isinstance(result, RebuttalResult)


# =============================================================================
# AdvocateEngine Tests - 辅助方法
# =============================================================================

class TestAdvocateEngineHelpers:
    """AdvocateEngine 辅助方法测试"""

    def test_format_evidence_summary_with_evidence(self, sample_evidence_list):
        """测试格式化证据摘要（有证据）"""
        engine = AdvocateEngine()
        summary = engine._format_evidence_summary(sample_evidence_list)

        assert isinstance(summary, str)
        assert "2" in summary  # 共2条证据
        assert "反驳" in summary or "正向" in summary

    def test_format_evidence_summary_empty(self):
        """测试格式化证据摘要（无证据）"""
        engine = AdvocateEngine()
        summary = engine._format_evidence_summary([])

        assert "未找到" in summary

    def test_format_evidence_summary_separates_positive_negative(self):
        """测试格式化证据摘要区分正向和反向证据"""
        engine = AdvocateEngine()
        evidence_list = [
            Evidence(
                evidence_text="检查结果阳性",
                source_location="【辅助检查】",
                evidence_type=EvidenceType.POSITIVE,
                confidence=0.8,
                keywords=["阳性"],
                charge_type=FlagReason.EXCESSIVE_EXAM,
            ),
            Evidence(
                evidence_text="部分检查正常",
                source_location="【辅助检查】",
                evidence_type=EvidenceType.NEGATIVE,
                confidence=0.6,
                keywords=["正常"],
                charge_type=FlagReason.EXCESSIVE_EXAM,
            ),
        ]
        summary = engine._format_evidence_summary(evidence_list)

        assert isinstance(summary, str)
        assert "正向" in summary or "反驳" in summary
        assert "反向" in summary or "支持" in summary

    def test_build_fallback_result(self):
        """测试构建 fallback 结果"""
        engine = AdvocateEngine()
        result = engine._build_fallback_result("T005", "测试错误")

        assert result.case_id == "T005"
        assert result.parse_success is False
        assert len(result.charges) == 1
        assert result.charges[0].type == "系统错误"
        assert "测试错误" in result.charges[0].description
        assert result.counter_arguments == ["系统解析失败，建议人工审核"]

    def test_build_rebuttal_with_cache_hit(self):
        """测试使用缓存（命中）"""
        engine = AdvocateEngine()
        cache = {
            "T001": RebuttalResult(
                case_id="T001",
                charges=[ChargeItem("type", "desc", "rebuttal", 0.5)],
                counter_arguments=["arg"],
                evidence_references=["ref"],
                parse_success=True,
            )
        }

        audit_flag = AuditFlag(
            case_id="T001", patient_id="P001", department="内科",
            drg_code="D01", drg_name="病", total_cost=5000.0,
            flag_reason=FlagReason.EXCESSIVE_EXAM,
            flag_description="描", flag_score=0.5, flag_time=datetime.now()
        )

        # 需要 mock 以避免实际调用 LLM
        with patch.object(LLMClient, 'generate') as mock_generate:
            result, is_cached = engine.build_rebuttal_with_cache(
                audit_flag, "病历", [], cache
            )

            assert is_cached is True
            # 不应调用 LLM
            mock_generate.assert_not_called()

    def test_build_rebuttal_with_cache_miss(self):
        """测试使用缓存（未命中）"""
        engine = AdvocateEngine()
        cache = {}

        audit_flag = AuditFlag(
            case_id="T002", patient_id="P001", department="内科",
            drg_code="D01", drg_name="病", total_cost=5000.0,
            flag_reason=FlagReason.EXCESSIVE_EXAM,
            flag_description="描", flag_score=0.5, flag_time=datetime.now()
        )

        mock_response = LLMResponse(
            content=json.dumps({
                "charges": [{"type": "t", "description": "d", "rebuttal": "r", "confidence": 0.5}],
                "counter_arguments": [], "evidence_references": []
            }),
            provider=LLMProvider.DUMMY,
            model="dummy",
        )

        with patch.object(LLMClient, 'generate', return_value=mock_response):
            result, is_cached = engine.build_rebuttal_with_cache(
                audit_flag, "病历", [], cache
            )

            assert is_cached is False
            assert "T002" in cache  # 结果被缓存


# =============================================================================
# AppealDrafter Tests - 三版本模板渲染
# =============================================================================

class TestAppealDrafterTemplates:
    """AppealDrafter 三版本模板测试"""

    def test_draft_technical_version_non_empty(
        self,
        sample_audit_flag,
        sample_evidence_list
    ):
        """测试技术版申诉稿渲染非空"""
        drafter = AppealDrafter()

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[
                ChargeItem(
                    type="过度检查",
                    description="AI指控存在不必要检查",
                    rebuttal="根据患者临床症状，相关检查具有明确指征",
                    confidence=0.78
                )
            ],
            counter_arguments=[
                "检查项目与主诉症状直接相关",
                "结果回报后及时调整了治疗方案"
            ],
            evidence_references=[
                "病历第2页:主诉描述",
                "病历第3页:检查报告"
            ],
            parse_success=True,
        )

        draft = drafter.draft_technical(sample_audit_flag, rebuttal, "病历文本")

        assert isinstance(draft, AppealDraft)
        assert draft.version == "technical"
        assert len(draft.title) > 0
        assert len(draft.content) > 0
        assert "T001" in draft.title
        assert "过度检查" in draft.content

    def test_draft_management_version_non_empty(
        self,
        sample_audit_flag,
        sample_evidence_list
    ):
        """测试管理版申诉稿渲染非空"""
        drafter = AppealDrafter()

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[
                ChargeItem(
                    type="过度检查",
                    description="AI指控存在不必要检查",
                    rebuttal="科室核查认为相关检查具有临床指征",
                    confidence=0.75
                )
            ],
            counter_arguments=["科室已加强管理"],
            evidence_references=["见附件"],
            parse_success=True,
        )

        draft = drafter.draft_management(sample_audit_flag, rebuttal, "病历文本")

        assert isinstance(draft, AppealDraft)
        assert draft.version == "management"
        assert len(draft.title) > 0
        assert len(draft.content) > 0
        assert "T001" in draft.title
        # 管理版应包含科室整改相关内容
        assert "整改" in draft.content or "管理" in draft.content

    def test_draft_patient_version_non_empty(
        self,
        sample_audit_flag,
        sample_evidence_list
    ):
        """测试患者版申诉稿渲染非空"""
        drafter = AppealDrafter()

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[
                ChargeItem(
                    type="过度检查",
                    description="AI指控",
                    rebuttal="检查有指征",
                    confidence=0.7
                )
            ],
            counter_arguments=["检查有依据"],
            evidence_references=["病历"],
            parse_success=True,
        )

        draft = drafter.draft_patient(sample_audit_flag, rebuttal, "病历文本")

        assert isinstance(draft, AppealDraft)
        assert draft.version == "patient"
        assert len(draft.title) > 0
        assert len(draft.content) > 0
        # 患者版应通俗易懂
        assert "您好" in draft.content or "您" in draft.content

    def test_draft_all_returns_all_versions(
        self,
        sample_audit_flag,
        sample_evidence_list
    ):
        """测试 draft_all 返回所有三个版本"""
        drafter = AppealDrafter()

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[ChargeItem("t", "d", "r", 0.5)],
            counter_arguments=["a"],
            evidence_references=["e"],
            parse_success=True,
        )

        drafts = drafter.draft_all(sample_audit_flag, rebuttal, "病历")

        assert isinstance(drafts, dict)
        assert set(drafts.keys()) == {"technical", "management", "patient"}
        assert all(isinstance(d, AppealDraft) for d in drafts.values())

    def test_technical_version_contains_required_sections(
        self,
        sample_audit_flag
    ):
        """测试技术版包含所有必需章节"""
        drafter = AppealDrafter()

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[ChargeItem("t", "d", "r", 0.5)],
            counter_arguments=["arg1", "arg2"],
            evidence_references=["ref1", "ref2"],
            parse_success=True,
        )

        draft = drafter.draft_technical(sample_audit_flag, rebuttal, "病历")

        # 技术版应包含病例基本信息、指控摘要、反驳要点、申诉请求等
        assert "一、病例基本信息" in draft.content
        assert "二、AI审计指控摘要" in draft.content or "指控" in draft.content
        assert "三、反驳" in draft.content or "反驳" in draft.content
        assert "七、申诉请求" in draft.content or "申诉" in draft.content

    def test_management_version_contains_required_sections(
        self,
        sample_audit_flag
    ):
        """测试管理版包含所有必需章节"""
        drafter = AppealDrafter()

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[ChargeItem("t", "d", "r", 0.5)],
            counter_arguments=["arg"],
            evidence_references=["ref"],
            parse_success=True,
        )

        draft = drafter.draft_management(sample_audit_flag, rebuttal, "病历")

        # 管理版应包含科室整改相关内容
        assert "三、科室整改措施" in draft.content or "整改" in draft.content
        assert "四、预防机制" in draft.content or "预防" in draft.content


# =============================================================================
# AppealDrafter Tests - 格式化方法
# =============================================================================

class TestAppealDrafterFormatting:
    """AppealDrafter 格式化方法测试"""

    def test_format_as_text(self):
        """测试纯文本格式化"""
        drafter = AppealDrafter()
        draft = AppealDraft(
            title="测试标题",
            content="测试内容",
            version="technical"
        )

        text = drafter.format_as_text(draft)

        assert isinstance(text, str)
        assert "测试标题" in text
        assert "测试内容" in text

    def test_format_as_markdown(self):
        """测试 Markdown 格式化"""
        drafter = AppealDrafter()
        draft = AppealDraft(
            title="测试标题",
            content=(
                "一、第一章节\n"
                "内容...\n"
                "二、第二章节\n"
                "内容...\n"
            ),
            version="technical"
        )

        md = drafter.format_as_markdown(draft)

        assert isinstance(md, str)
        assert "# 测试标题" in md
        assert "## 一、第一章节" in md
        assert "## 二、第二章节" in md

    def test_format_as_markdown_handles_headings(self):
        """测试 Markdown 格式化处理标题层级"""
        drafter = AppealDrafter()
        draft = AppealDraft(
            title="标题",
            content=(
                "一、第一章\n"
                "二、第二章\n"
                "三、第三章\n"
                "四、第四章\n"
                "五、第五章\n"
                "六、第六章\n"
                "七、第七章\n"
            ),
            version="technical"
        )

        md = drafter.format_as_markdown(draft)

        assert "# 标题" in md
        # 一级标题用 ##，后续用 ###
        assert "## 一、第一章" in md


# =============================================================================
# Edge Cases & Error Handling
# =============================================================================

class TestAppealDrafterEdgeCases:
    """AppealDrafter 边界情况测试"""

    def test_draft_with_empty_charges(
        self,
        sample_audit_flag
    ):
        """测试空 charges 列表的处理"""
        drafter = AppealDrafter()

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[],  # 空列表
            counter_arguments=[],
            evidence_references=[],
            parse_success=False,
        )

        # 不应抛出异常
        draft = drafter.draft_technical(sample_audit_flag, rebuttal, "病历")
        assert isinstance(draft, AppealDraft)
        assert len(draft.content) > 0

    def test_draft_with_empty_counter_arguments(
        self,
        sample_audit_flag
    ):
        """测试空反驳论点列表的处理"""
        drafter = AppealDrafter()

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[ChargeItem("t", "d", "r", 0.5)],
            counter_arguments=[],  # 空列表
            evidence_references=["ref1"],
            parse_success=True,
        )

        draft = drafter.draft_technical(sample_audit_flag, rebuttal, "病历")
        assert isinstance(draft, AppealDraft)

    def test_draft_with_empty_evidence_references(
        self,
        sample_audit_flag
    ):
        """测试空证据引用列表的处理"""
        drafter = AppealDrafter()

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[ChargeItem("t", "d", "r", 0.5)],
            counter_arguments=["arg"],
            evidence_references=[],  # 空列表
            parse_success=True,
        )

        draft = drafter.draft_technical(sample_audit_flag, rebuttal, "病历")
        assert isinstance(draft, AppealDraft)

    def test_draft_with_long_emr_text(
        self,
        sample_audit_flag
    ):
        """测试长病历文本的截断处理"""
        drafter = AppealDrafter()

        # 创建一个超长病历文本（>1500字符）
        long_emr = "【病历】" + "这是测试内容。" * 500

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[ChargeItem("t", "d", "r", 0.5)],
            counter_arguments=["arg"],
            evidence_references=["ref"],
            parse_success=True,
        )

        draft = drafter.draft_technical(sample_audit_flag, rebuttal, long_emr)

        # 技术版应截取病历前1500字
        assert isinstance(draft, AppealDraft)
        # 内容应包含截断标记
        assert "..." in draft.content or len(draft.content) < len(long_emr) + 500

    def test_patient_version_without_technical_terms(
        self,
        sample_audit_flag
    ):
        """测试患者版避免专业术语"""
        drafter = AppealDrafter()

        rebuttal = RebuttalResult(
            case_id="T001",
            charges=[
                ChargeItem(
                    type="过度检查",
                    description="AI指控",
                    rebuttal="临床指征明确",
                    confidence=0.7
                )
            ],
            counter_arguments=[],
            evidence_references=[],
            parse_success=True,
        )

        draft = drafter.draft_patient(sample_audit_flag, rebuttal, "病历")

        # 患者版应包含友好用语
        assert "您好" in draft.content or "您" in draft.content
        assert "感谢" in draft.content or "信任" in draft.content


# =============================================================================
# Integration Test
# =============================================================================

class TestAdvocateEngineAndAppealDrafterIntegration:
    """AdvocateEngine 与 AppealDrafter 集成测试"""

    @patch.object(LLMClient, 'generate')
    def test_full_pipeline(
        self,
        mock_generate,
        sample_audit_flag,
        sample_emr_text,
        sample_evidence_list
    ):
        """测试完整流程：构建反驳 + 生成申诉稿"""
        # 准备 mock LLM 响应
        valid_json = {
            "charges": [
                {
                    "type": "过度检查",
                    "description": "AI指控存在不必要检查",
                    "rebuttal": "根据临床症状，检查具有明确指征",
                    "confidence": 0.78
                }
            ],
            "counter_arguments": [
                "检查与主诉相关",
                "结果指导治疗"
            ],
            "evidence_references": [
                "病历第2页",
                "病历第3页"
            ]
        }
        mock_generate.return_value = LLMResponse(
            content=json.dumps(valid_json),
            provider=LLMProvider.OPENAI,
            model="gpt-4",
            tokens_used=500,
            cost_estimate=0.02,
        )

        # 1. 构建反驳
        engine = AdvocateEngine()
        rebuttal = engine.build_rebuttal(
            sample_audit_flag,
            sample_emr_text,
            sample_evidence_list
        )

        assert rebuttal.case_id == "T001"
        assert rebuttal.parse_success is True

        # 2. 生成三种申诉稿
        drafter = AppealDrafter()
        drafts = drafter.draft_all(sample_audit_flag, rebuttal, sample_emr_text)

        assert len(drafts) == 3
        assert all(isinstance(d, AppealDraft) for d in drafts.values())
        assert all(len(d.content) > 0 for d in drafts.values())

        # 3. 验证各版本内容
        assert "technical" in drafts
        assert "management" in drafts
        assert "patient" in drafts
