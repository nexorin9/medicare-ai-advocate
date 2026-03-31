"""CSV数据加载器"""
import csv
import logging
from pathlib import Path
from typing import Optional

from .audit_flag import AuditFlag, FlagReason

logger = logging.getLogger(__name__)


class CSVLoader:
    """CSV文件加载器"""

    def __init__(self, csv_path: str):
        """
        初始化加载器

        Args:
            csv_path: CSV文件路径
        """
        self.csv_path = Path(csv_path)
        self._cache: Optional[list[AuditFlag]] = None

    def load_all(self) -> list[AuditFlag]:
        """
        加载所有审计标注数据

        Returns:
            AuditFlag对象列表
        """
        if self._cache is not None:
            return self._cache

        flags = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                flag = self._parse_row(row)
                flags.append(flag)

        self._cache = flags
        return flags

    def load_by_id(self, case_id: str) -> Optional[AuditFlag]:
        """
        根据case_id加载单条数据

        Args:
            case_id: 病例ID

        Returns:
            AuditFlag对象，如果未找到则返回None
        """
        flags = self.load_all()
        for flag in flags:
            if flag.case_id == case_id:
                return flag
        return None

    def load_by_department(self, department: str) -> list[AuditFlag]:
        """
        根据科室筛选数据

        Args:
            department: 科室名称

        Returns:
            符合条件的AuditFlag列表
        """
        flags = self.load_all()
        return [f for f in flags if f.department == department]

    def load_by_flag_reason(self, reason: FlagReason) -> list[AuditFlag]:
        """
        根据指控类型筛选数据

        Args:
            reason: 指控原因枚举

        Returns:
            符合条件的AuditFlag列表
        """
        flags = self.load_all()
        return [f for f in flags if f.flag_reason == reason]

    def _parse_row(self, row: dict) -> AuditFlag:
        """解析CSV行数据为AuditFlag对象"""
        return AuditFlag(
            case_id=row["case_id"],
            patient_id=row["patient_id"],
            department=row["department"],
            drg_code=row["drg_code"],
            drg_name=row["drg_name"],
            total_cost=float(row["total_cost"]),
            flag_reason=FlagReason.from_string(row["flag_reason"]),
            flag_description=row["flag_description"],
            flag_score=float(row["flag_score"]),
            flag_time=row["flag_time"],
        )

    def get_statistics(self) -> dict:
        """
        获取数据统计信息

        Returns:
            包含统计信息的字典
        """
        flags = self.load_all()
        departments = set(f.department for f in flags)
        reasons = set(f.flag_reason for f in flags)

        return {
            "total_count": len(flags),
            "department_count": len(departments),
            "flag_reason_count": len(reasons),
            "total_cost": sum(f.total_cost for f in flags),
            "avg_flag_score": sum(f.flag_score for f in flags) / len(flags) if flags else 0,
        }
