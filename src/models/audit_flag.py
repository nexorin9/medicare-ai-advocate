"""审计标注数据模型"""
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional


class FlagReason(Enum):
    """指控原因枚举"""
    EXCESSIVE_EXAM = "过度检查"       # 过度检查
    FRAGMENTED_HOSPITALIZATION = "分解住院"  # 分解住院
    CODE_UPGRADING = "编码高套"       # 编码高套
    MEDICATION_ANOMALY = "用药异常"   # 用药异常
    MATERIAL_FRAUD = "耗材虚报"       # 耗材虚报

    @classmethod
    def from_string(cls, value: str) -> "FlagReason":
        """从字符串转换为枚举值"""
        for reason in cls:
            if reason.value == value:
                return reason
        raise ValueError(f"未知的指控原因: {value}")

    @classmethod
    def all_values(cls) -> list[str]:
        """返回所有枚举值的字符串列表"""
        return [r.value for r in cls]


@dataclass
class AuditFlag:
    """审计标注数据类"""
    case_id: str
    patient_id: str
    department: str
    drg_code: str
    drg_name: str
    total_cost: float
    flag_reason: FlagReason
    flag_description: str
    flag_score: float
    flag_time: datetime

    def __post_init__(self):
        """数据类型校验"""
        if isinstance(self.flag_reason, str):
            self.flag_reason = FlagReason.from_string(self.flag_reason)
        if isinstance(self.flag_time, str):
            self.flag_time = datetime.fromisoformat(self.flag_time)

    @property
    def charge_type(self) -> str:
        """返回指控类型（枚举值的字符串）"""
        return self.flag_reason.value

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "case_id": self.case_id,
            "patient_id": self.patient_id,
            "department": self.department,
            "drg_code": self.drg_code,
            "drg_name": self.drg_name,
            "total_cost": self.total_cost,
            "flag_reason": self.flag_reason.value,
            "flag_description": self.flag_description,
            "flag_score": self.flag_score,
            "flag_time": self.flag_time.isoformat(),
        }
