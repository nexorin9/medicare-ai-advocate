#!/usr/bin/env python3
"""
模拟数据生成器
生成医保AI审计标注数据（audit_flags.csv）和对应病历文本（emr_texts.json）
覆盖5种典型指控类型：过度检查、分解住院、编码高套、用药异常、耗材虚报
"""

import csv
import json
import random
import hashlib
from datetime import datetime, timedelta
from pathlib import Path

# 科室列表
DEPARTMENTS = [
    "心内科", "呼吸内科", "消化内科", "神经内科", "内分泌科",
    "骨科", "普外科", "泌尿外科", "神经外科", "妇科",
    "产科", "儿科", "眼科", "耳鼻喉科", "肿瘤科"
]

# DRG编码及对应名称（示例）
DRG_CODES = {
    "F13": ("阑尾切除术", 8500),
    "F14": ("胆囊切除术", 12000),
    "G25": ("结肠镜检查", 4500),
    "G26": ("胃镜检查", 3800),
    "H13": ("髋关节置换术", 45000),
    "H14": ("膝关节置换术", 52000),
    "J13": ("冠脉支架植入术", 38000),
    "J14": ("起搏器植入术", 28000),
    "K15": ("白内障手术", 6500),
    "L13": ("剖宫产术", 12000),
    "L14": ("顺产接生", 4500),
    "M13": ("肺癌根治术", 48000),
    "M14": ("胃癌根治术", 55000),
    "O13": ("乳腺改良根治术", 22000),
    "O14": ("甲状腺切除术", 8500),
    "R54": ("重症肺炎", 18000),
    "R55": ("急性支气管炎", 6500),
    "S55": ("糖尿病及其并发症", 12000),
    "S56": ("高血压病", 7500),
    "T45": ("急性肾衰竭", 22000),
    "T46": ("慢性肾功能不全", 15000),
}

# 五种指控类型及描述
FLAG_REASONS = {
    "过度检查": "该病例存在过度检查嫌疑，检验项目与临床症状不符",
    "分解住院": "将同一疾病或手术拆分为多次住院结算，涉嫌分解住院",
    "编码高套": "主要诊断或手术操作编码选择高于实际诊疗内容",
    "用药异常": "药品使用与诊断不符，或超出常规剂量/疗程",
    "耗材虚报": ("使用高值耗材数量与实际使用不符，或耗材品规与收费不符", "耗材使用与手术操作不匹配")
}

# 指控严重度评分范围
FLAG_SCORE_RANGE = {
    "过度检查": (0.6, 0.85),
    "分解住院": (0.7, 0.95),
    "编码高套": (0.5, 0.80),
    "用药异常": (0.55, 0.85),
    "耗材虚报": (0.65, 0.90),
}


def generate_case_id(index: int) -> str:
    """生成病例ID"""
    return f"A{index:03d}"


def generate_patient_id() -> str:
    """生成患者ID"""
    chars = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    return f"P{random.choice(chars)}{random.choice(chars)}{random.randint(100000, 999999)}"


def generate_date(base_date: datetime = None) -> str:
    """生成随机日期"""
    if base_date is None:
        base_date = datetime(2024, 1, 1)
    random_days = random.randint(0, 365)
    return (base_date + timedelta(days=random_days)).strftime("%Y-%m-%d %H:%M")


def generate_audit_flags(num_cases: int = 30) -> list:
    """
    生成审计标注数据
    确保5种指控类型均衡分布：每种6条
    """
    flags = []
    flag_types = list(FLAG_REASONS.keys())

    # 确保每种指控类型至少6条
    for i in range(num_cases):
        flag_type = flag_types[i % len(flag_types)]
        case_id = generate_case_id(i + 1)
        patient_id = generate_patient_id()
        department = random.choice(DEPARTMENTS)

        # 随机选择DRG
        drg_code = random.choice(list(DRG_CODES.keys()))
        drg_name, base_cost = DRG_CODES[drg_code]

        # 根据指控类型调整费用
        score_min, score_max = FLAG_SCORE_RANGE[flag_type]
        flag_score = round(random.uniform(score_min, score_max), 2)

        # 费用偏移：过度检查增加费用，分解住院和编码高套也增加费用
        if flag_type == "过度检查":
            total_cost = int(base_cost * random.uniform(1.3, 1.8))
        elif flag_type == "分解住院":
            total_cost = int(base_cost * random.uniform(1.2, 1.5))
        elif flag_type == "编码高套":
            total_cost = int(base_cost * random.uniform(1.15, 1.4))
        elif flag_type == "用药异常":
            total_cost = int(base_cost * random.uniform(0.9, 1.2))
        else:  # 耗材虚报
            total_cost = int(base_cost * random.uniform(1.25, 1.6))

        flag_time = generate_date()
        flag_reason = FLAG_REASONS[flag_type]

        flags.append({
            "case_id": case_id,
            "patient_id": patient_id,
            "department": department,
            "drg_code": drg_code,
            "drg_name": drg_name,
            "total_cost": total_cost,
            "flag_reason": flag_type,
            "flag_description": flag_reason if isinstance(flag_reason, str) else flag_reason[0],
            "flag_score": flag_score,
            "flag_time": flag_time
        })

    return flags


def generate_emr_text(flag_data: dict) -> dict:
    """根据审计标注数据生成对应的病历文本"""
    case_id = flag_data["case_id"]
    department = flag_data["department"]
    drg_name = flag_data["drg_name"]
    flag_type = flag_data["flag_reason"]

    # 基础病历模板
    templates = {
        "过度检查": """入院记录
姓名：患者{case_id}
科室：{department}
入院日期：{date}

【主诉】
胸闷、心悸3天，加重1天。

【现病史】
患者3天前无明显诱因出现胸闷、心悸，呈阵发性，每次持续数分钟至十余分钟不等，可自行缓解。1天前上述症状加重，伴乏力，无胸痛、无呼吸困难、无恶心呕吐、无发热寒战。为求进一步诊治来我院，门诊以"心悸原因待查"收入院。病程中，精神、食欲欠佳，睡眠一般，大小便正常。

【既往史】
平素体健。否认高血压、糖尿病、冠心病史。否认肝炎、结核等传染病史。否认手术、外伤史。否认药物过敏史。

【体格检查】
T 36.8℃，P 78次/分，R 18次/分，BP 128/82mmHg。神志清，精神可。皮肤黏膜无黄染，浅表淋巴结未及肿大。颈软，气管居中，甲状腺不大。胸廓无畸形，双肺呼吸音粗，未闻及干湿性啰音。心率78次/分，律齐，各瓣膜区未闻及病理性杂音。腹平软，无压痛及反跳痛，肝脾肋下未及。双下肢无水肿。

【辅助检查】
（入院后）心电图：窦性心律，大致正常心电图。
心脏超声：左室舒张功能减退，射血分数58%。
甲状腺功能全套：T3、T4、TSH均正常。
肝肾功能：ALT 28U/L，AST 32U/L，Cr 78μmol/L，BUN 5.2mmol/L。
血脂全套：TC 5.2mmol/L，TG 1.8mmol/L，LDL-C 3.1mmol/L。
空腹血糖：5.4mmol/L。
糖化血红蛋白：5.6%。
电解质：K+ 4.2mmol/L，Na+ 142mmol/L，Cl- 102mmol/L。
凝血功能：PT 12.5s，APTT 28.6s。
血常规：WBC 6.5×10^9/L，N 62%，L 28%，Hb 138g/L，PLT 210×10^9/L。
尿常规：淡黄色，清亮，比重1.015，pH 6.0，蛋白阴性，糖阴性，酮体阴性。
大便常规：黄色成形便，潜血阴性。
肿瘤标志物：CEA 2.8μg/L，AFP 3.5μg/L，CA125 8.2U/mL，CA19-9 12U/mL。
自身抗体谱：ANA 阴性，ENA 阴性。
类风湿因子：阴性。
血沉：8mm/h。
C反应蛋白：3.2mg/L。
传染病筛查：HBsAg阴性，HCV抗体阴性，HIV抗体阴性。
24小时动态心电图：窦性心律，偶发室性早搏，ST-T段未见明显异常。
胸部CT：双肺纹理增粗，余未见明显异常。
腹部B超：肝胆脾胰未见明显异常。
双肾输尿管B超：双肾未见结石及积水。

【入院诊断】
心悸原因待查：心律失常？心脏神经官能症？

【诊疗经过】
入院后完善相关检查，给予营养心肌、改善循环等对症治疗。患者症状缓解后出院。

【出院诊断】
心脏神经官能症

【住院天数】5天
【住院总费用】{cost}元""",

        "分解住院": """入院记录
姓名：患者{case_id}
科室：{department}
入院日期：{date}

【主诉】
发现胆囊结石1月余，腹痛伴发热3天。

【现病史】
患者1月余前于外院体检时行腹部彩超发现胆囊结石，大小约0.8cm×0.6cm，无腹痛、腹胀等不适，未予特殊处理。3天前无明显诱因出现右上腹疼痛，呈阵发性绞痛，伴发热，体温最高38.5℃，伴恶心、呕吐胃内容物数次，无黄疸、无皮肤瘙痒，无尿色加深，就诊于当地医院，予以抗感染治疗后症状可缓解。为求进一步诊治来我院，门诊以"胆囊结石伴急性胆囊炎"收入院。病程中，精神差，食欲不佳，睡眠尚可，小便正常，大便稍干。

【既往史】
否认高血压、糖尿病史。否认肝炎、结核等传染病史。2018年因"阑尾炎"于外院行阑尾切除术。否认药物过敏史。

【体格检查】
T 37.2℃，P 88次/分，R 20次/分，BP 118/76mmHg。神志清，精神可。全身皮肤黏膜轻度黄染，浅表淋巴结未及肿大。眼睑无苍白，巩膜轻度黄染。颈软，气管居中，甲状腺不大。胸廓无畸形，双肺呼吸音粗，未闻及干湿性啰音。心率88次/分，律齐，各瓣膜区未闻及病理性杂音。腹平软，右上腹压痛，无反跳痛，Murphy征阳性，肝脾肋下未及，移动性浊音阴性，肠鸣音正常。双下肢无水肿。

【辅助检查】
（2024-02-15 本院）腹部CT：胆囊结石，胆囊壁增厚，胆总管未见扩张。
肝功能：ALT 86U/L，AST 68U/L，GGT 128U/L，ALP 156U/L，TBIL 38.6μmol/L，DBIL 15.2μmol/L。
血常规：WBC 11.2×10^9/L，N 78%。
C反应蛋白：45.6mg/L。
降钙素原：0.8ng/mL。

【入院诊断】
1.胆囊结石伴急性胆囊炎
2.梗阻性黄疸

【诊疗经过】
入院后完善术前检查，于2024-02-17在全麻下行腹腔镜胆囊切除术。手术顺利，术后恢复良好。术后第1天出现发热，体温38.2℃，予以抗感染、补液治疗后体温降至正常。术后第3天复查血常规、CRP降至正常。伤口愈合良好，无胆漏、出血等并发症。

【出院诊断】
1.胆囊结石伴急性胆囊炎
2.梗阻性黄疸

【住院天数】7天
【住院总费用】{cost}元""",

        "编码高套": """入院记录
姓名：患者{case_id}
科室：{department}
入院日期：{date}

【主诉】
咳嗽、咳痰10天，加重伴发热3天。

【现病史】
患者10天前受凉后出现咳嗽、咳痰，痰量少，呈白色粘痰，不易咳出，伴鼻塞、流涕，无发热、胸痛、呼吸困难，就诊于社区医院，予以"头孢呋辛"口服3天，症状无明显好转。3天前咳嗽加重，痰量增多，呈黄色脓痰，伴发热，体温最高38.2℃，无畏寒、寒战，无恶心、呕吐，无尿频、尿急，就诊于我院门诊，查血常规：WBC 10.5×10^9/L，N 75%，CRP 32mg/L。胸片示：支气管炎。予以"左氧氟沙星"输液治疗3天，症状有所缓解。为求进一步系统诊治来我院，门诊以"社区获得性肺炎"收入院。病程中，精神、食欲欠佳，睡眠一般，大小便正常。

【既往史】
平素体健。否认高血压、糖尿病史。否认冠心病、心脏支架术史。否认肝炎、结核等传染病史。否认手术、外伤史。否认药物过敏史。

【体格检查】
T 37.4℃，P 86次/分，R 20次/分，BP 124/78mmHg。神志清，精神可。全身皮肤黏膜无黄染，浅表淋巴结未及肿大。咽充血，扁桃体不大。颈软，气管居中，甲状腺不大。胸廓无畸形，双肺呼吸音粗，左下肺可闻及少量湿啰音，叩诊清音。心率86次/分，律齐，各瓣膜区未闻及病理性杂音。腹平软，无压痛及反跳痛，肝脾肋下未及。双下肢无水肿。

【辅助检查】
（入院后）血常规：WBC 8.6×10^9/L，N 68%，L 26%，Hb 136g/L，PLT 220×10^9/L。
C反应蛋白：18mg/L。
降钙素原：0.15ng/mL。
肝肾功能：ALT 25U/L，AST 28U/L，Cr 72μmol/L，BUN 4.8mmol/L。
电解质：K+ 4.0mmol/L，Na+ 141mmol/L。
凝血功能：PT 11.8s，APTT 26.5s。
痰培养：未见致病菌生长。
呼吸道病原体谱：肺炎支原体抗体阳性（1:80）。
胸部CT：左肺下叶少许炎症。
肺功能：通气功能正常，弥散功能正常。

【入院诊断】
社区获得性肺炎（左侧）

【诊疗经过】
入院后予以左氧氟沙星抗感染、氨溴索祛痰、布地奈德雾化吸入等对症治疗。治疗5天后，患者咳嗽、咳痰明显减少，体温正常，复查血常规、CRP降至正常。复查胸部CT示左肺炎症明显吸收。予以带药出院。

【出院诊断】
社区获得性肺炎（左侧）

【住院天数】6天
【住院总费用】{cost}元""",

        "用药异常": """入院记录
姓名：患者{case_id}
科室：{department}
入院日期：{date}

【主诉】
多饮、多尿、消瘦2月余。

【现病史】
患者2月余前无明显诱因出现多饮、多尿，日饮水量约3000-4000ml，夜尿3-4次/夜，伴体重下降，约下降5kg，无明显多食、易饥，无乏力、视物模糊，无手足麻木、刺痛，无发热、咳嗽，无尿频、尿急、尿痛，就诊于当地医院，查空腹血糖12.5mmol/L，诊断为"2型糖尿病"，予以"二甲双胍0.5g tid"口服，后监测空腹血糖波动在8-10mmol/L，餐后2小时血糖波动在12-16mmol/L。为求进一步诊治来我院，门诊以"2型糖尿病"收入院。病程中，精神可，食欲亢进，睡眠一般，大便正常。

【既往史】
否认高血压、冠心病史。否认肝炎、结核等传染病史。否认手术、外伤史。否认药物过敏史。

【体格检查】
T 36.6℃，P 78次/分，R 18次/分，BP 126/80mmHg。身高175cm，体重72kg，BMI 23.5。神志清，精神可。皮肤黏膜无黄染，浅表淋巴结未及肿大。颈软，气管居中，甲状腺不大。胸廓无畸形，双肺呼吸音清，未闻及干湿性啰音。心率78次/分，律齐，各瓣膜区未闻及病理性杂音。腹平软，无压痛及反跳痛，肝脾肋下未及。双下肢无水肿，双足背动脉搏动可。

【辅助检查】
（入院后）空腹血糖：9.8mmol/L。
餐后2小时血糖：14.6mmol/L。
糖化血红蛋白：8.9%。
空腹胰岛素：18.5μU/mL（正常值2.6-24.2）。
C肽：2.8ng/mL（空腹）。
尿常规：尿糖阳性（++），尿酮体阴性，尿蛋白阴性。
尿微量白蛋白/肌酐比值：28mg/g。
肝肾功能：ALT 26U/L，AST 30U/L，Cr 68μmol/L，BUN 5.0mmol/L。
血脂全套：TC 5.8mmol/L，TG 2.6mmol/L，HDL-C 1.1mmol/L，LDL-C 3.6mmol/L。
眼底检查：双眼底未见明显异常。
神经传导速度：双下肢感觉神经传导速度正常。
心电图：窦性心律，正常心电图。
腹部B超：脂肪肝，余未见异常。

【入院诊断】
2型糖尿病

【诊疗经过】
入院后完善糖尿病相关检查，给予糖尿病饮食、运动指导。原有二甲双胍加量至0.85g bid联合阿卡波糖50mg tid控制血糖，辅以甲钴胺营养神经治疗。监测血糖，空腹6.1-7.8mmol/L，餐后2小时8.2-11.5mmol/L。住院10天后血糖控制平稳出院。

【出院诊断】
2型糖尿病
糖尿病性周围神经病变？

【住院天数】10天
【住院总费用】{cost}元""",

        "耗材虚报": """入院记录
姓名：患者{case_id}
科室：{department}
入院日期：{date}

【主诉】
右膝关节疼痛、肿胀3周，加重1周。

【现病史】
患者3周前无明显诱因出现右膝关节疼痛、肿胀，活动后加重，休息后可稍缓解，无关节交锁、无弹响，未予特殊诊治。1周前右膝关节肿胀加重，疼痛明显，影响行走，无发热、无皮温升高，就诊于我院门诊，查右膝MRI：右膝内侧半月板桶柄样撕裂，前交叉韧带损伤，关节积液。门诊以"右膝半月板撕裂"收入院。病程中，精神、食欲欠佳，睡眠一般，大小便正常。

【既往史】
否认高血压、糖尿病史。否认冠心病、心脏支架术史。否认肝炎、结核等传染病史。2021年因"左膝半月板损伤"于外院行左膝关节镜下半月板成形术。否认药物过敏史。

【体格检查】
T 36.8℃，P 72次/分，R 18次/分，BP 130/82mmHg。神志清，精神可。全身皮肤黏膜无黄染，浅表淋巴结未及肿大。颈软，气管居中，甲状腺不大。胸廓无畸形，双肺呼吸音清，未闻及干湿性啰音。心率72次/分，律齐，各瓣膜区未闻及病理性杂音。脊柱无侧弯，四肢活动自如。右膝关节肿胀，浮髌试验阳性，内侧间隙压痛，麦氏征阳性，前抽屉试验阴性， Lachman试验阴性。双下肢无水肿。

【辅助检查】
右膝MRI：内侧半月板桶柄样撕裂，前交叉韧带未见明确损伤，关节积液（中等量）。
血常规、凝血功能、肝肾功能均正常。
传染病筛查阴性。

【入院诊断】
右膝内侧半月板桶柄样撕裂

【诊疗经过】
入院后完善术前检查，于2024-03-05在椎管内麻醉下行右膝关节镜下内侧半月板部分切除成形术。术中见：关节腔内中等量淡黄色关节液，内侧半月板后角至体部桶柄样撕裂，撕裂累及关节面，予以部分切除成形。术中使用一次性关节镜手术包1套，一次性等离子刀头1把，关节冲洗液3袋。手术顺利，术后恢复良好。术后予以抗感染、消肿、镇痛治疗。复查血常规正常。伤口愈合良好，关节活动度恢复良好。

【出院诊断】
右膝内侧半月板桶柄样撕裂

【住院天数】5天
【住院总费用】{cost}元"""
    }

    template = templates.get(flag_type, templates["编码高套"])
    date_str = generate_date()

    # 格式化费用
    cost = f"{flag_data['total_cost']:,}"

    # 替换模板中的占位符
    emr_text = template.format(
        case_id=case_id,
        department=department,
        date=date_str,
        cost=cost
    )

    return {
        "case_id": case_id,
        "emr_text": emr_text,
        "department": department,
        "drg_name": drg_name,
        "flag_type": flag_type
    }


def main():
    """主函数：生成所有模拟数据"""
    script_dir = Path(__file__).parent
    output_csv = script_dir / "audit_flags.csv"
    output_json = script_dir / "emr_texts.json"

    print("=" * 60)
    print("医保AI审计辩护人 - 模拟数据生成器")
    print("=" * 60)

    # 生成审计标注数据
    print("\n[1/3] 生成审计标注数据...")
    audit_flags = generate_audit_flags(30)
    print(f"    生成完成：共 {len(audit_flags)} 条记录")

    # 统计各指控类型数量
    type_counts = {}
    for flag in audit_flags:
        flag_type = flag["flag_reason"]
        type_counts[flag_type] = type_counts.get(flag_type, 0) + 1
    print("    指控类型分布：")
    for flag_type, count in type_counts.items():
        print(f"      - {flag_type}: {count}条")

    # 保存CSV
    print(f"\n[2/3] 保存到 {output_csv}...")
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["case_id", "patient_id", "department", "drg_code", "drg_name",
                      "total_cost", "flag_reason", "flag_description", "flag_score", "flag_time"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audit_flags)
    print("    CSV保存完成")

    # 生成病历文本
    print("\n[3/3] 生成病历文本...")
    emr_texts = []
    for flag in audit_flags:
        emr = generate_emr_text(flag)
        emr_texts.append(emr)
    print(f"    生成完成：共 {len(emr_texts)} 条病历记录")

    # 保存JSON
    print(f"\n[4/3] 保存到 {output_json}...")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(emr_texts, f, ensure_ascii=False, indent=2)
    print("    JSON保存完成")

    print("\n" + "=" * 60)
    print("模拟数据生成完成！")
    print(f"  - audit_flags.csv: {output_csv}")
    print(f"  - emr_texts.json: {output_json}")
    print("=" * 60)

    # 打印数据摘要
    print("\n数据摘要：")
    total_cost = sum(flag["total_cost"] for flag in audit_flags)
    avg_cost = total_cost / len(audit_flags)
    avg_score = sum(flag["flag_score"] for flag in audit_flags) / len(audit_flags)
    print(f"  - 总费用: {total_cost:,} 元")
    print(f"  - 平均费用: {avg_cost:,.0f} 元")
    print(f"  - 平均指控分数: {avg_score:.2f}")


if __name__ == "__main__":
    main()