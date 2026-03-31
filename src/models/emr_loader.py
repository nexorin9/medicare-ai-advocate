"""病历文本加载器

从 emr_texts.json 加载病历文本，支持按 case_id 查询单条病历文本，支持批量加载。
"""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class EMRRecord:
    """单条病历记录"""
    case_id: str
    emr_text: str
    department: str
    drg_name: str
    flag_type: str


class EMRLoader:
    """病历文本加载器

    从 JSON 文件加载病历文本，支持按 case_id 查询单条病历文本，支持批量加载。
    实现 JSON 文件缓存避免重复读取。
    """

    def __init__(self, json_path: Optional[str] = None):
        """初始化加载器

        Args:
            json_path: emr_texts.json 文件路径，默认为 data/emr_texts.json
        """
        if json_path is None:
            # 默认路径：项目根目录 / data / emr_texts.json
            base_dir = Path(__file__).parent.parent.parent
            json_path = base_dir / "data" / "emr_texts.json"
        else:
            json_path = Path(json_path)

        self._json_path = json_path
        self._cache: Optional[list[EMRRecord]] = None

    def _load_raw(self) -> list[dict]:
        """加载原始 JSON 数据（带缓存）"""
        if self._cache is not None:
            return [{"case_id": r.case_id, "emr_text": r.emr_text,
                     "department": r.department, "drg_name": r.drg_name,
                     "flag_type": r.flag_type} for r in self._load_all()]

        if not self._json_path.exists():
            raise FileNotFoundError(f"病历数据文件不存在: {self._json_path}")

        with open(self._json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError(f"emr_texts.json 格式错误：期望 list，实际 {type(data).__name__}")

        return data

    def load_all(self) -> list[EMRRecord]:
        """加载全部病历记录

        Returns:
            全部 EMRRecord 列表
        """
        if self._cache is not None:
            return self._cache

        raw_data = self._load_raw()
        self._cache = [
            EMRRecord(
                case_id=item["case_id"],
                emr_text=item["emr_text"],
                department=item.get("department", ""),
                drg_name=item.get("drg_name", ""),
                flag_type=item.get("flag_type", ""),
            )
            for item in raw_data
        ]
        return self._cache

    def load_by_id(self, case_id: str) -> Optional[EMRRecord]:
        """根据 case_id 查询单条病历文本

        Args:
            case_id: 病历案号，如 "A001"

        Returns:
            对应的 EMRRecord，若不存在则返回 None
        """
        all_records = self.load_all()
        for record in all_records:
            if record.case_id == case_id:
                return record
        return None

    def load_batch(self, case_ids: list[str]) -> list[EMRRecord]:
        """批量加载指定 case_id 的病历记录

        Args:
            case_ids: case_id 列表

        Returns:
            匹配的 EMRRecord 列表（保持 case_ids 顺序，未找到的会被跳过）
        """
        all_records = self.load_all()
        id_to_record = {r.case_id: r for r in all_records}
        result = []
        for cid in case_ids:
            if cid in id_to_record:
                result.append(id_to_record[cid])
        return result

    def clear_cache(self) -> None:
        """清除内部缓存，强制下次从文件重新加载"""
        self._cache = None
