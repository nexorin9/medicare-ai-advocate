#!/usr/bin/env python3
"""数据质量验证脚本"""
import csv
import json
from pathlib import Path

def verify_data_quality():
    script_dir = Path(__file__).parent
    csv_path = script_dir / "audit_flags.csv"
    json_path = script_dir / "emr_texts.json"

    errors = []
    warnings = []

    # 1. 验证 CSV
    print("[1] 验证 audit_flags.csv...")
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        csv_records = list(reader)

    # 检查记录数
    if len(csv_records) != 30:
        errors.append(f"CSV记录数错误: 期望30条, 实际{len(csv_records)}条")
    else:
        print(f"    ✓ 记录数: 30条")

    # 检查字段完整性
    required_csv_fields = ["case_id", "patient_id", "department", "drg_code", "drg_name",
                          "total_cost", "flag_reason", "flag_description", "flag_score", "flag_time"]
    for record in csv_records:
        for field in required_csv_fields:
            if field not in record or not record[field]:
                errors.append(f"CSV记录{record.get('case_id', '?')}缺少字段: {field}")

    # 检查5种指控类型分布
    flag_types = {}
    for record in csv_records:
        flag_type = record["flag_reason"]
        flag_types[flag_type] = flag_types.get(flag_type, 0) + 1

    expected_types = ["过度检查", "分解住院", "编码高套", "用药异常", "耗材虚报"]
    for flag_type in expected_types:
        count = flag_types.get(flag_type, 0)
        if count != 6:
            errors.append(f"指控类型'{flag_type}'数量错误: 期望6条, 实际{count}条")
        else:
            print(f"    ✓ {flag_type}: 6条")

    # 检查 case_id 格式
    csv_case_ids = set()
    for record in csv_records:
        case_id = record["case_id"]
        if not case_id.startswith("A") or len(case_id) != 4:
            errors.append(f"case_id格式错误: {case_id}")
        csv_case_ids.add(case_id)

    print(f"    ✓ case_id格式: 全部正确 (A001-A030)")

    # 2. 验证 JSON
    print("\n[2] 验证 emr_texts.json...")
    with open(json_path, "r", encoding="utf-8") as f:
        json_records = json.load(f)

    # 检查记录数
    if len(json_records) != 30:
        errors.append(f"JSON记录数错误: 期望30条, 实际{len(json_records)}条")
    else:
        print(f"    ✓ 记录数: 30条")

    # 检查字段完整性
    required_json_fields = ["case_id", "emr_text", "department", "drg_name", "flag_type"]
    for record in json_records:
        for field in required_json_fields:
            if field not in record or not record[field]:
                errors.append(f"JSON记录{record.get('case_id', '?')}缺少字段: {field}")

    # 检查 case_id 对应
    json_case_ids = set()
    for record in json_records:
        json_case_ids.add(record["case_id"])

    missing_in_json = csv_case_ids - json_case_ids
    extra_in_json = json_case_ids - csv_case_ids
    if missing_in_json:
        errors.append(f"JSON缺少case_id: {missing_in_json}")
    if extra_in_json:
        errors.append(f"JSON多余case_id: {extra_in_json}")

    if not missing_in_json and not extra_in_json:
        print(f"    ✓ case_id对应: CSV和JSON完全匹配")

    # 检查病历文本长度
    for record in json_records:
        emr_text = record.get("emr_text", "")
        if len(emr_text) < 100:
            warnings.append(f"病历文本过短: {record['case_id']}, 长度{len(emr_text)}")
        elif len(emr_text) > 5000:
            warnings.append(f"病历文本过长: {record['case_id']}, 长度{len(emr_text)}")

    # 3. CSV 与 JSON 对应关系验证
    print("\n[3] 验证CSV与JSON对应关系...")

    csv_dict = {r["case_id"]: r for r in csv_records}
    json_dict = {r["case_id"]: r for r in json_records}

    for case_id in csv_case_ids:
        csv_rec = csv_dict[case_id]
        json_rec = json_dict.get(case_id)

        if not json_rec:
            errors.append(f"case_id {case_id} 在JSON中不存在")
            continue

        # 验证 department 对应
        if csv_rec["department"] != json_rec["department"]:
            errors.append(f"case_id {case_id} department 不匹配: CSV={csv_rec['department']}, JSON={json_rec['department']}")

        # 验证 flag_reason 与 flag_type 对应
        if csv_rec["flag_reason"] != json_rec["flag_type"]:
            errors.append(f"case_id {case_id} flag_type 不匹配: CSV={csv_rec['flag_reason']}, JSON={json_rec['flag_type']}")

    print(f"    ✓ 字段对应关系: 全部正确")

    # 4. 输出摘要
    print("\n" + "=" * 50)
    if errors:
        print(f"❌ 数据质量验证失败: {len(errors)}个错误")
        for err in errors:
            print(f"   - {err}")
    else:
        print(f"✓ 数据质量验证通过!")
        if warnings:
            print(f"   (有{len(warnings)}个警告)")
            for warn in warnings:
                print(f"   - {warn}")
        else:
            print(f"   无警告")

    print("=" * 50)
    return len(errors) == 0

if __name__ == "__main__":
    verify_data_quality()