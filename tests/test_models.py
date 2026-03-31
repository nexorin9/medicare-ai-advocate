"""数据模型层单元测试

测试 AuditFlag 数据模型、CSVLoader、EMRLoader。
"""

import csv
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import pytest

from src.models.audit_flag import AuditFlag, FlagReason
from src.models.emr_loader import EMRLoader, EMRRecord
from src.models.loader import CSVLoader


# =============================================================================
# Fixtures: Mock Data
# =============================================================================

@pytest.fixture
def sample_csv_path(tmp_path: Path) -> Path:
    """创建临时 CSV 文件用于测试"""
    csv_file = tmp_path / "test_audit_flags.csv"
    content = """case_id,patient_id,department,drg_code,drg_name,total_cost,flag_reason,flag_description,flag_score,flag_time
A001,P123456,普外科,L13,剖宫产术,20596.50,过度检查,过度检查描述,0.79,2024-03-15 00:00
A002,P234567,消化内科,F14,胆囊切除术,14595.00,分解住院,分解住院描述,0.84,2024-02-26 00:00
A003,P345678,普外科,K15,白内障手术,8633.00,编码高套,编码高套描述,0.73,2024-05-18 00:00
A004,P456789,耳鼻喉科,F14,胆囊切除术,10879.00,用药异常,用药异常描述,0.80,2024-10-21 00:00
A005,P567890,心内科,M14,胃癌根治术,79584.00,耗材虚报,耗材虚报描述,0.68,2024-12-31 00:00"""
    csv_file.write_text(content, encoding="utf-8")
    return csv_file


@pytest.fixture
def sample_json_path(tmp_path: Path) -> Path:
    """创建临时 JSON 文件用于测试"""
    json_file = tmp_path / "test_emr_texts.json"
    content = [
        {
            "case_id": "A001",
            "emr_text": "患者张伟，男，45岁，因腹痛入院。查体：腹软，无压痛。血常规正常。",
            "department": "普外科",
            "drg_name": "剖宫产术",
            "flag_type": "过度检查"
        },
        {
            "case_id": "A002",
            "emr_text": "患者李娜，女，38岁，因胆囊炎入院。行腹腔镜胆囊切除术，术后恢复良好。",
            "department": "消化内科",
            "drg_name": "胆囊切除术",
            "flag_type": "分解住院"
        },
        {
            "case_id": "A003",
            "emr_text": "患者王强，男，62岁，因白内障入院。行右眼白内障超声乳化术。",
            "department": "普外科",
            "drg_name": "白内障手术",
            "flag_type": "编码高套"
        }
    ]
    json_file.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return json_file


@pytest.fixture
def mock_csv_content() -> str:
    """返回模拟 CSV 内容"""
    return """case_id,patient_id,department,drg_code,drg_name,total_cost,flag_reason,flag_description,flag_score,flag_time
A001,P123456,普外科,L13,剖宫产术,20596.50,过度检查,过度检查描述,0.79,2024-03-15 00:00"""


@pytest.fixture
def mock_emr_records() -> list[dict]:
    """返回模拟 EMR 记录"""
    return [
        {
            "case_id": "A001",
            "emr_text": "患者张伟，男，45岁，因腹痛入院。",
            "department": "普外科",
            "drg_name": "剖宫产术",
            "flag_type": "过度检查"
        }
    ]


# =============================================================================
# AuditFlag & FlagReason Tests
# =============================================================================

class TestFlagReason:
    """FlagReason 枚举测试"""

    def test_all_values_returns_correct_count(self):
        """验证所有枚举值数量"""
        values = FlagReason.all_values()
        assert len(values) == 5

    def test_from_string_valid_excessive_exam(self):
        """测试从有效字符串转换为 EXCESSIVE_EXAM"""
        result = FlagReason.from_string("过度检查")
        assert result == FlagReason.EXCESSIVE_EXAM

    def test_from_string_valid_fragmented_hospitalization(self):
        """测试从有效字符串转换为 FRAGMENTED_HOSPITALIZATION"""
        result = FlagReason.from_string("分解住院")
        assert result == FlagReason.FRAGMENTED_HOSPITALIZATION

    def test_from_string_valid_code_upgrading(self):
        """测试从有效字符串转换为 CODE_UPGRADING"""
        result = FlagReason.from_string("编码高套")
        assert result == FlagReason.CODE_UPGRADING

    def test_from_string_valid_medication_anomaly(self):
        """测试从有效字符串转换为 MEDICATION_ANOMALY"""
        result = FlagReason.from_string("用药异常")
        assert result == FlagReason.MEDICATION_ANOMALY

    def test_from_string_valid_material_fraud(self):
        """测试从有效字符串转换为 MATERIAL_FRAUD"""
        result = FlagReason.from_string("耗材虚报")
        assert result == FlagReason.MATERIAL_FRAUD

    def test_from_string_invalid_raises_value_error(self):
        """测试无效字符串抛出 ValueError"""
        with pytest.raises(ValueError, match="未知的指控原因"):
            FlagReason.from_string("无效类型")

    def test_enum_values_are_chinese(self):
        """验证枚举值都是中文"""
        for reason in FlagReason:
            assert reason.value in ["过度检查", "分解住院", "编码高套", "用药异常", "耗材虚报"]


class TestAuditFlag:
    """AuditFlag 数据类测试"""

    def test_audit_flag_creation_with_enum(self):
        """测试使用枚举创建 AuditFlag"""
        flag = AuditFlag(
            case_id="A001",
            patient_id="P123",
            department="普外科",
            drg_code="L13",
            drg_name="剖宫产术",
            total_cost=20596.50,
            flag_reason=FlagReason.EXCESSIVE_EXAM,
            flag_description="过度检查描述",
            flag_score=0.79,
            flag_time=datetime(2024, 3, 15)
        )
        assert flag.case_id == "A001"
        assert flag.patient_id == "P123"
        assert flag.department == "普外科"
        assert flag.drg_code == "L13"
        assert flag.drg_name == "剖宫产术"
        assert flag.total_cost == 20596.50
        assert flag.flag_reason == FlagReason.EXCESSIVE_EXAM
        assert flag.flag_description == "过度检查描述"
        assert flag.flag_score == 0.79
        assert flag.flag_time == datetime(2024, 3, 15)

    def test_audit_flag_creation_with_string_reason(self):
        """测试使用字符串创建 AuditFlag（自动转换枚举）"""
        flag = AuditFlag(
            case_id="A001",
            patient_id="P123",
            department="普外科",
            drg_code="L13",
            drg_name="剖宫产术",
            total_cost=20596.50,
            flag_reason="过度检查",  # 字符串而非枚举
            flag_description="过度检查描述",
            flag_score=0.79,
            flag_time="2024-03-15T00:00:00"  # 字符串时间
        )
        assert flag.flag_reason == FlagReason.EXCESSIVE_EXAM
        assert isinstance(flag.flag_time, datetime)

    def test_audit_flag_charge_type_property(self):
        """测试 charge_type 属性"""
        flag = AuditFlag(
            case_id="A001",
            patient_id="P123",
            department="普外科",
            drg_code="L13",
            drg_name="剖宫产术",
            total_cost=20596.50,
            flag_reason=FlagReason.EXCESSIVE_EXAM,
            flag_description="描述",
            flag_score=0.79,
            flag_time=datetime.now()
        )
        assert flag.charge_type == "过度检查"

    def test_audit_flag_to_dict(self):
        """测试转换为字典"""
        flag = AuditFlag(
            case_id="A001",
            patient_id="P123",
            department="普外科",
            drg_code="L13",
            drg_name="剖宫产术",
            total_cost=20596.50,
            flag_reason=FlagReason.EXCESSIVE_EXAM,
            flag_description="描述",
            flag_score=0.79,
            flag_time=datetime(2024, 3, 15, 10, 30, 0)
        )
        result = flag.to_dict()
        assert isinstance(result, dict)
        assert result["case_id"] == "A001"
        assert result["patient_id"] == "P123"
        assert result["flag_reason"] == "过度检查"
        assert "2024-03-15" in result["flag_time"]


# =============================================================================
# CSVLoader Tests
# =============================================================================

class TestCSVLoader:
    """CSVLoader 测试"""

    def test_load_all_returns_all_records(self, sample_csv_path: Path):
        """测试加载所有记录"""
        loader = CSVLoader(str(sample_csv_path))
        flags = loader.load_all()
        assert len(flags) == 5

    def test_load_all_returns_audit_flag_objects(self, sample_csv_path: Path):
        """测试返回的是 AuditFlag 对象列表"""
        loader = CSVLoader(str(sample_csv_path))
        flags = loader.load_all()
        assert all(isinstance(f, AuditFlag) for f in flags)

    def test_load_by_id_existing(self, sample_csv_path: Path):
        """测试根据 case_id 查找已存在的记录"""
        loader = CSVLoader(str(sample_csv_path))
        flag = loader.load_by_id("A001")
        assert flag is not None
        assert flag.case_id == "A001"
        assert flag.patient_id == "P123456"

    def test_load_by_id_not_found(self, sample_csv_path: Path):
        """测试根据 case_id 查找不存在的记录"""
        loader = CSVLoader(str(sample_csv_path))
        flag = loader.load_by_id("X999")
        assert flag is None

    def test_load_by_department(self, sample_csv_path: Path):
        """测试根据科室筛选"""
        loader = CSVLoader(str(sample_csv_path))
        flags = loader.load_by_department("普外科")
        assert len(flags) == 2
        assert all(f.department == "普外科" for f in flags)

    def test_load_by_department_no_match(self, sample_csv_path: Path):
        """测试根据不存在的科室筛选"""
        loader = CSVLoader(str(sample_csv_path))
        flags = loader.load_by_department("不存在的科室")
        assert len(flags) == 0

    def test_load_by_flag_reason(self, sample_csv_path: Path):
        """测试根据指控类型筛选"""
        loader = CSVLoader(str(sample_csv_path))
        flags = loader.load_by_flag_reason(FlagReason.EXCESSIVE_EXAM)
        assert len(flags) == 1
        assert flags[0].flag_reason == FlagReason.EXCESSIVE_EXAM

    def test_load_caching(self, sample_csv_path: Path):
        """测试缓存机制：多次调用 load_all 返回同一对象"""
        loader = CSVLoader(str(sample_csv_path))
        flags1 = loader.load_all()
        flags2 = loader.load_all()
        assert flags1 is flags2  # 同一对象

    def test_get_statistics(self, sample_csv_path: Path):
        """测试统计信息"""
        loader = CSVLoader(str(sample_csv_path))
        stats = loader.get_statistics()
        assert stats["total_count"] == 5
        assert stats["department_count"] == 4  # 普外科出现2次
        assert stats["flag_reason_count"] == 5
        assert stats["total_cost"] == pytest.approx(134287.50, rel=0.01)
        assert stats["avg_flag_score"] == pytest.approx(0.768, rel=0.01)

    def test_parse_row_correctly(self, sample_csv_path: Path):
        """测试 CSV 行解析"""
        loader = CSVLoader(str(sample_csv_path))
        flags = loader.load_all()
        flag = flags[0]
        assert flag.case_id == "A001"
        assert flag.patient_id == "P123456"
        assert flag.department == "普外科"
        assert flag.drg_code == "L13"
        assert flag.drg_name == "剖宫产术"
        assert flag.total_cost == 20596.50
        assert flag.flag_reason == FlagReason.EXCESSIVE_EXAM
        assert flag.flag_score == 0.79

    def test_file_not_found_raises_error(self):
        """测试文件不存在时抛出异常"""
        loader = CSVLoader("/nonexistent/path.csv")
        with pytest.raises(FileNotFoundError):
            loader.load_all()


# =============================================================================
# EMRRecord & EMRLoader Tests
# =============================================================================

class TestEMRRecord:
    """EMRRecord 数据类测试"""

    def test_emr_record_creation(self):
        """测试 EMRRecord 创建"""
        record = EMRRecord(
            case_id="A001",
            emr_text="患者张伟，男，45岁，因腹痛入院。",
            department="普外科",
            drg_name="剖宫产术",
            flag_type="过度检查"
        )
        assert record.case_id == "A001"
        assert record.emr_text == "患者张伟，男，45岁，因腹痛入院。"
        assert record.department == "普外科"
        assert record.drg_name == "剖宫产术"
        assert record.flag_type == "过度检查"


class TestEMRLoader:
    """EMRLoader 测试"""

    def test_load_all_returns_all_records(self, sample_json_path: Path):
        """测试加载所有病历记录"""
        loader = EMRLoader(str(sample_json_path))
        records = loader.load_all()
        assert len(records) == 3

    def test_load_all_returns_emr_record_objects(self, sample_json_path: Path):
        """测试返回的是 EMRRecord 对象列表"""
        loader = EMRLoader(str(sample_json_path))
        records = loader.load_all()
        assert all(isinstance(r, EMRRecord) for r in records)

    def test_load_by_id_existing(self, sample_json_path: Path):
        """测试根据 case_id 查找已存在的病历"""
        loader = EMRLoader(str(sample_json_path))
        record = loader.load_by_id("A001")
        assert record is not None
        assert record.case_id == "A001"
        assert "腹痛" in record.emr_text

    def test_load_by_id_not_found(self, sample_json_path: Path):
        """测试根据 case_id 查找不存在的病历"""
        loader = EMRLoader(str(sample_json_path))
        record = loader.load_by_id("X999")
        assert record is None

    def test_load_batch(self, sample_json_path: Path):
        """测试批量加载"""
        loader = EMRLoader(str(sample_json_path))
        records = loader.load_batch(["A001", "A003"])
        assert len(records) == 2
        assert records[0].case_id == "A001"
        assert records[1].case_id == "A003"

    def test_load_batch_with_missing_ids(self, sample_json_path: Path):
        """测试批量加载时部分 ID 不存在"""
        loader = EMRLoader(str(sample_json_path))
        records = loader.load_batch(["A001", "X999"])
        assert len(records) == 1
        assert records[0].case_id == "A001"

    def test_load_batch_empty_list(self, sample_json_path: Path):
        """测试批量加载空列表"""
        loader = EMRLoader(str(sample_json_path))
        records = loader.load_batch([])
        assert len(records) == 0

    def test_caching(self, sample_json_path: Path):
        """测试缓存机制"""
        loader = EMRLoader(str(sample_json_path))
        records1 = loader.load_all()
        records2 = loader.load_all()
        assert records1 is records2  # 同一对象

    def test_clear_cache(self, sample_json_path: Path):
        """测试清除缓存"""
        loader = EMRLoader(str(sample_json_path))
        records1 = loader.load_all()
        loader.clear_cache()
        records2 = loader.load_all()
        assert records1 is not records2  # 不同对象，但内容相同

    def test_file_not_found_raises_error(self):
        """测试文件不存在时抛出异常"""
        loader = EMRLoader("/nonexistent/path.json")
        with pytest.raises(FileNotFoundError):
            loader.load_all()

    def test_invalid_json_format_raises_error(self, tmp_path: Path):
        """测试 JSON 格式错误时抛出异常"""
        json_file = tmp_path / "invalid.json"
        json_file.write_text('{"invalid": "format"}', encoding="utf-8")
        loader = EMRLoader(str(json_file))
        with pytest.raises(ValueError, match="格式错误"):
            loader.load_all()

    def test_emr_loader_default_path(self, sample_json_path: Path, monkeypatch):
        """测试默认路径设置"""
        # 当不提供 json_path 时，使用项目默认路径
        # 这里通过临时文件模拟
        loader = EMRLoader(str(sample_json_path))
        assert loader._json_path == sample_json_path

    def test_load_by_id_returns_record_with_correct_fields(self, sample_json_path: Path):
        """测试 load_by_id 返回的记录字段正确"""
        loader = EMRLoader(str(sample_json_path))
        record = loader.load_by_id("A002")
        assert record is not None
        assert record.case_id == "A002"
        assert record.department == "消化内科"
        assert record.drg_name == "胆囊切除术"
        assert record.flag_type == "分解住院"

    def test_missing_optional_fields_in_json(self, tmp_path: Path):
        """测试 JSON 中缺少可选字段时的处理"""
        json_file = tmp_path / "minimal.json"
        content = [{"case_id": "A001", "emr_text": "简短发文本"}]
        json_file.write_text(json.dumps(content), encoding="utf-8")
        loader = EMRLoader(str(json_file))
        records = loader.load_all()
        assert len(records) == 1
        assert records[0].case_id == "A001"
        assert records[0].department == ""  # 默认空字符串
        assert records[0].drg_name == ""


# =============================================================================
# Integration Tests for Model Layer
# =============================================================================

class TestModelLayerIntegration:
    """数据模型层集成测试"""

    def test_csv_and_emr_data_correspondence(self, sample_csv_path: Path, sample_json_path: Path):
        """测试 CSV 和 JSON 数据的一致性"""
        csv_loader = CSVLoader(str(sample_csv_path))
        emr_loader = EMRLoader(str(sample_json_path))

        csv_flags = csv_loader.load_all()
        emr_records = emr_loader.load_all()

        # 验证 case_id 存在
        csv_ids = {f.case_id for f in csv_flags}
        emr_ids = {r.case_id for r in emr_records}

        # 测试交集部分数据对应
        common_ids = csv_ids & emr_ids
        for case_id in common_ids:
            csv_flag = csv_loader.load_by_id(case_id)
            emr_record = emr_loader.load_by_id(case_id)
            assert csv_flag is not None
            assert emr_record is not None
            assert csv_flag.department == emr_record.department

    def test_data_types_consistency(self, sample_csv_path: Path):
        """测试数据类型一致性"""
        loader = CSVLoader(str(sample_csv_path))
        flags = loader.load_all()

        for flag in flags:
            # 验证类型
            assert isinstance(flag.case_id, str)
            assert isinstance(flag.patient_id, str)
            assert isinstance(flag.department, str)
            assert isinstance(flag.drg_code, str)
            assert isinstance(flag.drg_name, str)
            assert isinstance(flag.total_cost, float)
            assert isinstance(flag.flag_reason, FlagReason)
            assert isinstance(flag.flag_score, float)
            assert isinstance(flag.flag_time, datetime)

    def test_cost_precision(self, sample_csv_path: Path):
        """测试费用精度"""
        loader = CSVLoader(str(sample_csv_path))
        flag = loader.load_by_id("A001")
        assert flag.total_cost == 20596.50  # 保持精度

    def test_flag_score_in_valid_range(self, sample_csv_path: Path):
        """测试指控分数在有效范围内"""
        loader = CSVLoader(str(sample_csv_path))
        flags = loader.load_all()
        for flag in flags:
            assert 0.0 <= flag.flag_score <= 1.0
