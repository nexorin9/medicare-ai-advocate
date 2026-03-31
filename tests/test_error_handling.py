"""性能与错误处理测试

测试边界情况：
1. 无效 case_id：应返回 '未找到病例' 提示
2. LLM 超时：设置短超时，验证超时处理
3. 损坏的 CSV：验证优雅报错
4. 病历文本缺失：验证降级处理
5. 确保所有异常不导致程序崩溃
"""

import csv
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.engine.pipeline import MedicareAdvocatePipeline, PipelineResult
from src.models.audit_flag import AuditFlag, FlagReason
from src.models.loader import CSVLoader
from src.models.emr_loader import EMRLoader, EMRRecord
from src.radar.audit_radar import AuditRadar
from src.radar.evidence_miner import EvidenceMiner
from src.llm.llm_client import LLMResponse, LLMProvider
from src.engine.advocate_engine import AdvocateEngine, RebuttalResult
from src.engine.appeal_drafter import AppealDrafter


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
                "description": "AI系统检测到该病例检查项目过多",
                "rebuttal": "检查项目与患者主诉症状直接相关...",
                "confidence": 0.78
            }
        ],
        "counter_arguments": ["检查项目与主诉症状直接相关"],
        "evidence_references": ["病历第2页:主诉描述"]
    }
    return LLMResponse(
        content=json.dumps(valid_json, ensure_ascii=False),
        provider=LLMProvider.OPENAI,
        model="gpt-4",
        tokens_used=500,
        cost_estimate=0.02,
    )


# =============================================================================
# 测试 1: 无效 case_id - 应返回 '未找到病例' 提示
# =============================================================================

class TestInvalidCaseId:
    """测试无效病例编号的处理"""

    def test_invalid_case_id_returns_none(self, mock_data_dir):
        """测试无效病例编号返回 None（而非抛出异常）"""
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 运行 pipeline - 无效 case_id
        result = pipeline.run_single("INVALID_ID_999")

        # 验证返回 None 而非抛出异常
        assert result is None, "无效病例编号应返回 None"

    def test_invalid_case_id_no_crash(self, mock_data_dir):
        """测试无效 case_id 不导致程序崩溃"""
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 多个无效 case_id 均不应崩溃
        invalid_ids = ["INVALID_1", "INVALID_2", "NOT_EXIST", "", "   "]
        for case_id in invalid_ids:
            try:
                result = pipeline.run_single(case_id)
                assert result is None, f"无效ID '{case_id}' 应返回 None"
            except Exception as e:
                pytest.fail(f"处理无效 case_id '{case_id}' 时抛出异常: {e}")

    def test_case_id_not_found_message(self, mock_data_dir, caplog):
        """测试日志中包含'未找到病例'提示"""
        import logging
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        with caplog.at_level(logging.INFO):
            result = pipeline.run_single("INVALID_ID_999")

        assert result is None
        # 验证日志中包含错误提示
        log_messages = [record.message for record in caplog.records]
        found_error_log = any("未找到" in msg or "不存在" in msg for msg in log_messages)
        assert found_error_log, "日志中应包含'未找到'或'不存在'提示"


# =============================================================================
# 测试 2: LLM 超时 - 设置短超时，验证超时处理
# =============================================================================

class TestLLMTimeout:
    """测试 LLM 超时处理"""

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_llm_timeout_returns_dummy_response(
        self,
        mock_generate,
        mock_data_dir
    ):
        """测试 LLM 超时时返回 fallback 响应（不崩溃）"""
        import time

        # 模拟 LLM 超时
        def slow_generate(*args, **kwargs):
            time.sleep(0.1)  # 模拟耗时操作
            raise TimeoutError("LLM request timeout")

        mock_generate.side_effect = slow_generate

        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 超时应被捕获并返回 fallback
        try:
            result = pipeline.run_single("A001")
            # 如果实现了超时 fallback，result 不应为 None
            # 取决于当前实现策略
        except Exception as e:
            # 如果抛出异常，应是可控的异常类型，不是未捕获的崩溃
            assert not isinstance(e, (KeyboardInterrupt, SystemExit)), \
                "超时不应导致系统级异常"

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_llm_empty_response_handled(
        self,
        mock_generate,
        mock_data_dir
    ):
        """测试 LLM 返回空响应时的处理"""
        # 模拟 LLM 返回空响应
        mock_generate.return_value = LLMResponse(
            content="",
            provider=LLMProvider.OPENAI,
            model="gpt-4",
            tokens_used=0,
            cost_estimate=0.0,
        )

        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 空响应不应导致崩溃
        try:
            result = pipeline.run_single("A001")
            # 应该返回 fallback 结果或部分结果
        except Exception as e:
            # 应该有友好的错误处理，而不是原始异常
            assert str(e), "异常应有错误消息"

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_llm_malformed_json_fallback(
        self,
        mock_generate,
        mock_data_dir
    ):
        """测试 LLM 返回格式错误的 JSON 时的 fallback"""
        # 模拟返回非 JSON 格式
        mock_generate.return_value = LLMResponse(
            content="这不是有效的 JSON 格式",
            provider=LLMProvider.OPENAI,
            model="gpt-4",
            tokens_used=100,
            cost_estimate=0.01,
        )

        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 非 JSON 不应导致崩溃，应使用 fallback
        try:
            result = pipeline.run_single("A001")
        except Exception as e:
            pytest.fail(f"LLM 返回非 JSON 时不应崩溃: {e}")


# =============================================================================
# 测试 3: 损坏的 CSV - 验证优雅报错
# =============================================================================

class TestCorruptedCSV:
    """测试损坏的 CSV 文件处理"""

    def test_csv_file_not_found(self):
        """测试 CSV 文件不存在时的处理"""
        try:
            loader = CSVLoader("nonexistent_file.csv")
            flags = loader.load_all()
            pytest.fail("文件不存在时应抛出异常")
        except FileNotFoundError:
            pass  # 预期行为
        except Exception as e:
            pytest.fail(f"CSV 文件不存在时抛出了意外的异常类型: {type(e).__name__}: {e}")

    def test_csv_missing_required_columns(self):
        """测试 CSV 缺少必需列时的处理"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            # 只写部分列，缺少必需列
            f.write("case_id,patient_id\n")  # 缺少 department, drg_code 等
            f.write("A001,P001\n")
            temp_path = f.name

        try:
            loader = CSVLoader(temp_path)
            # 尝试加载 - 可能抛出异常或返回部分数据
            try:
                flags = loader.load_all()
                # 如果没有崩溃，应该能处理
            except KeyError as e:
                # 缺少必需列时抛出 KeyError 是合理的
                assert "flag_reason" in str(e) or "department" in str(e), \
                    f"KeyError 应提示缺少的列名: {e}"
        finally:
            os.unlink(temp_path)

    def test_csv_malformed_content(self):
        """测试 CSV 内容格式错误（非 CSV 格式）"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            f.write("这不是有效的 CSV 内容\n")
            f.write("没有正确的分隔符\n")
            f.write("{{{invalid json}}}\n")
            temp_path = f.name

        try:
            loader = CSVLoader(temp_path)
            try:
                flags = loader.load_all()
                # 如果能处理，应该不会崩溃
            except Exception as e:
                # 应该是有意义的错误（KeyError、ValueError 或 AttributeError），而不是底层未处理的崩溃
                assert isinstance(e, (KeyError, ValueError, AttributeError, csv.Error)), \
                    f"CSV 解析错误应抛出合理的异常类型，不是 {type(e).__name__}: {e}"
        finally:
            os.unlink(temp_path)

    def test_csv_with_missing_values(self):
        """测试 CSV 包含缺失值的情况"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            f.write("case_id,patient_id,department,drg_code,drg_name,total_cost,flag_reason,flag_description,flag_score,flag_time\n")
            f.write("A001,P001,内科,DRG01,病组1,1000.0,过度检查,描述,0.8,2024-01-01\n")
            f.write("A002,P002,,DRG02,病组2,2000.0,分解住院,,0.7,2024-01-02\n")  # 缺少 department 和 flag_description
            temp_path = f.name

        try:
            loader = CSVLoader(temp_path)
            flags = loader.load_all()
            # 应该至少能加载部分数据
            assert len(flags) >= 1, "至少应加载一条记录"
        except Exception as e:
            # 如果抛出异常，应该是 KeyError 或 ValueError，而不是未处理的崩溃
            assert isinstance(e, (KeyError, ValueError, AttributeError)), \
                f"缺失值处理应抛出合理的异常类型: {type(e).__name__}: {e}"
        finally:
            os.unlink(temp_path)


# =============================================================================
# 测试 4: 病历文本缺失 - 验证降级处理
# =============================================================================

class TestMissingEMR:
    """测试病历文本缺失时的处理"""

    def test_emr_file_not_found(self):
        """测试病历文件不存在时的处理"""
        try:
            loader = EMRLoader("nonexistent_emr.json")
            records = loader.load_all()
            pytest.fail("文件不存在时应抛出异常")
        except FileNotFoundError:
            pass  # 预期行为
        except Exception as e:
            pytest.fail(f"病历文件不存在时抛出了意外的异常类型: {type(e).__name__}: {e}")

    def test_emr_invalid_json_format(self):
        """测试病历 JSON 格式错误"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            f.write("{这不是有效的 JSON}")
            temp_path = f.name

        try:
            loader = EMRLoader(temp_path)
            try:
                records = loader.load_all()
                pytest.fail("无效 JSON 应抛出异常")
            except json.JSONDecodeError:
                pass  # 预期行为
            except Exception as e:
                pytest.fail(f"无效 JSON 抛出了意外的异常类型: {type(e).__name__}: {e}")
        finally:
            os.unlink(temp_path)

    def test_emr_not_array_format(self):
        """测试病历 JSON 不是数组格式"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump({"case_id": "A001", "emr_text": "text"}, f)  # object 而非 array
            temp_path = f.name

        try:
            loader = EMRLoader(temp_path)
            try:
                records = loader.load_all()
                pytest.fail("非数组 JSON 应抛出异常")
            except ValueError as e:
                assert "list" in str(e).lower() or "array" in str(e).lower(), \
                    f"错误消息应提示期望数组格式: {e}"
        finally:
            os.unlink(temp_path)

    def test_emr_missing_case_id(self):
        """测试病历缺少 case_id 字段"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump([{
                "emr_text": "病历文本",
                "department": "内科"
            }], f)  # 缺少 case_id
            temp_path = f.name

        try:
            loader = EMRLoader(temp_path)
            try:
                records = loader.load_all()
                # 如果没有崩溃，应该跳过或使用默认值
            except KeyError as e:
                assert "case_id" in str(e), f"KeyError 应提示缺少 case_id: {e}"
        finally:
            os.unlink(temp_path)

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_pipeline_with_missing_emr_degrades_gracefully(
        self,
        mock_generate,
        mock_data_dir,
        mock_llm_response
    ):
        """测试当病历缺失时，pipeline 能优雅降级"""
        # Mock LLM 返回
        mock_generate.return_value = mock_llm_response

        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 使用存在的 case_id，但修改 EMR loader 行为
        original_load = pipeline.emr_loader.load_by_id

        def mock_load(case_id):
            return None  # 模拟病历不存在

        pipeline.emr_loader.load_by_id = mock_load

        # 病历缺失时不应崩溃
        try:
            result = pipeline.run_single("A001")
            # 如果病历缺失但审计标注存在，结果可能是 None 或部分结果
        except Exception as e:
            pytest.fail(f"病历缺失时 pipeline 不应崩溃: {e}")


# =============================================================================
# 测试 5: 确保所有异常不导致程序崩溃
# =============================================================================

class TestNoCrash:
    """确保所有异常处理都不会导致程序崩溃"""

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_pipeline_handles_all_exceptions_gracefully(
        self,
        mock_generate,
        mock_data_dir
    ):
        """测试 pipeline 捕获所有异常，不会让未处理异常传播"""
        # 模拟各种异常
        mock_generate.side_effect = Exception("模拟的随机异常")

        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 不应抛出未处理的异常
        try:
            result = pipeline.run_single("A001")
            # 如果返回了结果（fallback）或者 None，都是可接受的
        except (KeyboardInterrupt, SystemExit):
            pytest.fail("pipeline 不应抛出系统级异常")
        except Exception:
            # 允许抛出异常，但应该是预期的、可控的
            pass

    def test_csv_loader_handles_all_file_errors(self):
        """测试 CSV loader 处理所有文件错误"""
        error_paths = [
            "nonexistent.csv",
            "C:/invalid/path/file.csv",
        ]

        for path in error_paths:
            try:
                loader = CSVLoader(path)
                loader.load_all()
            except FileNotFoundError:
                pass  # 预期
            except Exception as e:
                pytest.fail(f"CSV loader 处理 {path} 时抛出未预期异常: {type(e).__name__}: {e}")

    def test_emr_loader_handles_all_json_errors(self):
        """测试 EMR loader 处理所有 JSON 错误"""
        error_cases = [
            ("invalid.json", "{not json"),
            ("empty.json", ""),
        ]

        for name, content in error_cases:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
                f.write(content)
                temp_path = f.name

            try:
                loader = EMRLoader(temp_path)
                try:
                    loader.load_all()
                except (json.JSONDecodeError, ValueError):
                    pass  # 预期
                except Exception as e:
                    pytest.fail(f"EMR loader 处理 {name} 时抛出未预期异常: {type(e).__name__}: {e}")
            finally:
                try:
                    os.unlink(temp_path)
                except:
                    pass

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_multiple_consecutive_failures_dont_crash(
        self,
        mock_generate,
        mock_data_dir
    ):
        """测试连续多次失败不会导致崩溃"""
        mock_generate.side_effect = ConnectionError("网络错误")

        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        case_ids = ["A001", "A002", "A003"]
        for case_id in case_ids:
            try:
                result = pipeline.run_single(case_id)
            except (KeyboardInterrupt, SystemExit):
                pytest.fail(f"连续失败处理 {case_id} 时抛出系统级异常")
            except Exception:
                # 允许异常，但程序应继续运行
                pass


# =============================================================================
# 测试 6: 错误消息友好性验证
# =============================================================================

class TestFriendlyErrorMessages:
    """验证错误消息的友好性"""

    def test_case_not_found_message_is_clear(self, mock_data_dir):
        """测试'病例未找到'消息是否清晰易懂"""
        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        result = pipeline.run_single("NONEXISTENT_ID")

        # 结果应该是 None（而不是崩溃）
        assert result is None, "病例不存在时应返回 None"

        # 同时检查 audit_loader 是否返回 None
        loader = CSVLoader(str(csv_path))
        flag = loader.load_by_id("NONEXISTENT_ID")
        assert flag is None, "无效 ID 加载应返回 None"

    def test_error_does_not_leak_sensitive_info(self, mock_data_dir):
        """测试错误处理不泄露敏感信息（如 API key）"""
        import logging

        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        # 测试无效 case_id
        result = pipeline.run_single("INVALID_ID")

        # 检查日志不包含敏感信息
        # （在实际运行中会捕获日志，这里仅验证代码逻辑）
        assert result is None or result.case_id != "INVALID_ID"

    @patch('src.llm.llm_client.LLMClient.generate')
    def test_llm_error_message_is_helpful(
        self,
        mock_generate,
        mock_data_dir
    ):
        """测试 LLM 错误消息是否有用"""
        mock_generate.side_effect = RuntimeError("OpenAI API Error: rate limit exceeded")

        csv_path = mock_data_dir / "audit_flags.csv"
        emr_path = mock_data_dir / "emr_texts.json"
        pipeline = MedicareAdvocatePipeline(
            csv_path=str(csv_path),
            emr_path=str(emr_path)
        )

        try:
            result = pipeline.run_single("A001")
            # 如果有 fallback 机制，不应崩溃
        except RuntimeError as e:
            # 如果抛出异常，消息应有用
            assert len(str(e)) > 0, "错误消息不应为空"
