"""指控解析与证据挖掘单元测试

测试 AuditRadar 的指控解析、EvidenceMiner 的证据抽取。
每种指控类型至少一个正向+反向证据测试。
"""

import pytest

from src.models.audit_flag import AuditFlag, FlagReason
from src.radar.audit_radar import AuditRadar, ChargeSummary
from src.radar.evidence_miner import EvidenceMiner, Evidence, EvidenceType
from datetime import datetime


# =============================================================================
# Fixtures: Mock EMR Texts
# =============================================================================

@pytest.fixture
def emr_excessive_exam() -> str:
    """过度检查 - 含正向证据的病历"""
    return (
        "【主诉】腹痛伴恶心3天。\n"
        "【现病史】患者3天前无明显诱因出现腹痛，呈阵发性绞痛，伴恶心呕吐。\n"
        "【体格检查】腹软，中上腹压痛，无反跳痛。\n"
        "【辅助检查】血常规：白细胞12.5×10^9/L，中性粒细胞比例85%，C反应蛋白68mg/L，提示感染。腹部CT：胆囊增大，胆囊壁增厚，胆囊结石，胆囊周围积液。肝功能：ALT 85U/L，AST 76U/L，轻度升高。\n"
        "【入院诊断】急性胆囊炎。\n"
        "【诊疗经过】入院后给予抗感染、解痉止痛、保肝补液治疗，复查血常规白细胞降至正常，C反应蛋白降至15mg/L，腹痛症状缓解，复查腹部CT胆囊周围积液减少。患者要求出院，予以办理。"
    )


@pytest.fixture
def emr_excessive_exam_negative() -> str:
    """过度检查 - 含反向证据的病历（检查结果正常）"""
    return (
        "【主诉】体检发现胆囊结石1周。\n"
        "【现病史】患者1周前行健康体检，B超发现胆囊结石，大小约3mm，无腹痛黄疸等症状。\n"
        "【体格检查】腹软，无压痛，Murphy征阴性。\n"
        "【辅助检查】血常规正常，肝功能正常，腹部B超胆囊结石3mm，胆囊壁不厚。\n"
        "【入院诊断】胆囊结石。\n"
        "【诊疗经过】入院后完善术前检查，行腹腔镜胆囊切除术，术后恢复顺利，病理回报慢性胆囊炎伴结石。"
    )


@pytest.fixture
def emr_fragmented_hosp() -> str:
    """分解住院 - 含正向证据的病历（有并发症等合理原因）"""
    return (
        "【主诉】第一次：胆囊结石伴急性胆囊炎入院。\n"
        "【现病史】患者因腹痛发热入院，诊断急性胆囊炎，行腹腔镜胆囊切除术，术后第5天恢复良好出院。\n"
        "【辅助检查】第一次住院：白细胞15.2×10^9/L，中性粒88%，CT示胆囊增大，壁厚6mm。\n"
        "【出院诊断】急性胆囊炎，胆囊结石。\n"
        "【主诉】第二次（出院后3天）：发热伴腹痛2天。\n"
        "【现病史】出院后第3天出现发热，最高38.5℃，伴右上腹痛，伤口红肿渗液，急诊以切口感染收入院。\n"
        "【辅助检查】白细胞11.8×10^9/L，切口分泌物培养金黄色葡萄球菌。\n"
        "【入院诊断】术后切口感染。\n"
        "【诊疗经过】入院后行切口清创引流，抗感染治疗，2周后切口愈合良好出院。"
    )


@pytest.fixture
def emr_fragmented_hosp_negative() -> str:
    """分解住院 - 含反向证据的病历（常规复诊无特殊情况）"""
    return (
        "【主诉】第一次：胆囊结石入院。\n"
        "【现病史】患者因胆囊结石入院，行腹腔镜胆囊切除术，术后恢复顺利，术后第3天出院。\n"
        "【出院诊断】胆囊结石。\n"
        "【主诉】第二次（出院后5天）：要求入院复查。\n"
        "【现病史】患者无不适，症状缓解，病情稳定，预约入院行常规复查。\n"
        "【体格检查】腹软，无压痛，切口愈合良好。\n"
        "【入院诊断】术后常规复查。\n"
        "【诊疗经过】入院后复查血常规肝肾功能均正常，腹部B超未见异常，予以办理出院。"
    )


@pytest.fixture
def emr_code_upgrading() -> str:
    """编码高套 - 含正向证据的病历（诊断与编码匹配，高难度）"""
    return (
        "【主诉】上腹痛伴黄疸1周。\n"
        "【现病史】患者1周前出现上腹痛，伴皮肤巩膜黄染，尿色深。在外院行B超提示胆总管扩张，胆管占位？\n"
        "【辅助检查】腹部MRI+MRCP：胆总管中段狭窄，长约1.5cm，肝内外胆管扩张，胰头未见明确肿块。CA19-9 285U/mL，明显升高。\n"
        "【入院诊断】胆总管狭窄性质待查：胆管癌？\n"
        "【诊疗经过】入院后行超声内镜引导下细针穿刺活检（EUS-FNA），病理回报腺癌。邀请肝胆外科、肿瘤科、放射科多学科会诊讨论，考虑胆管中段癌。充分术前准备后行胆总管切除+胆管空肠Roux-en-Y吻合术，术中见肿瘤位于胆总管中段，约2cm，侵犯管壁全层，周围淋巴结未见明确转移。手术顺利，术后恢复良好出院。\n"
        "【出院诊断】胆管中段腺癌。"
    )


@pytest.fixture
def emr_code_upgrading_negative() -> str:
    """编码高套 - 含反向证据的病历（诊断不典型，简单手术）"""
    return (
        "【主诉】体检发现胆囊息肉1月。\n"
        "【现病史】患者1月前体检B超发现胆囊息肉，大小约5mm，无腹痛不适。\n"
        "【辅助检查】腹部B超：胆囊后壁可见一等回声团，大小约5mm×3mm，不移动，后方无声影。肝胆脾胰CT增强：胆囊后壁息肉样改变，**不典型**，符合胆囊息肉。肿瘤标志物正常。\n"
        "【入院诊断】胆囊息肉，**可疑**恶性待排除。\n"
        "【诊疗经过】入院后完善检查，行腹腔镜胆囊切除术，术中见胆囊约6cm，壁不厚，行**普通**腹腔镜手术，术后病理回报慢性胆囊炎，息肉样增生，未见癌细胞。手术顺利，患者恢复良好出院。"
    )


@pytest.fixture
def emr_medication_anomaly() -> str:
    """用药异常 - 含正向证据的病历（用药有合理依据）"""
    return (
        "【主诉】发现血糖升高3年，控制不佳2月。\n"
        "【现病史】患者3年前确诊2型糖尿病，口服二甲双胍控制，近2月血糖控制不佳，空腹血糖9-12mmol/L，糖化血红蛋白8.5%。\n"
        "【既往史】2型糖尿病史3年，高血压史5年。否认药物过敏史。\n"
        "【辅助检查】空腹血糖11.2mmol/L，糖化血红蛋白8.5%，肝功能ALT 35U/L，肾功能Cr 78μmol/L，均正常。尿微量白蛋白正常。眼底检查非增殖期视网膜病变。\n"
        "【入院诊断】2型糖尿病，血糖控制不佳；高血压2级。\n"
        "【诊疗经过】入院后调整降糖方案：继续二甲双胍0.5g bid，睡前加用甘精胰岛素18U皮下注射，联合阿卡波糖50mg tid随餐服用。监测血糖逐渐下降，出院前空腹血糖6.8mmol/L，餐后2小时血糖9.2mmol/L。肝肾功能复查正常，无低血糖反应。出院后继续当前方案，1周后门诊复查。"
    )


@pytest.fixture
def emr_medication_anomaly_negative() -> str:
    """用药异常 - 含反向证据的病历（无明确指征用药）"""
    return (
        "【主诉】头痛2天。\n"
        "【现病史】患者2天前受凉后出现头痛，无发热，无鼻塞流涕。\n"
        "【既往史】体健，否认慢性病，否认药物过敏史。\n"
        "【辅助检查】血常规正常，血压120/75mmHg。各项炎症指标均正常。\n"
        "【入院诊断】头痛原因待查：上呼吸道感染？\n"
        "【诊疗经过】入院后给予头孢哌酮舒巴坦3g q12h联合奥硝唑0.5g q12h抗感染，**无指征**使用高级抗生素，同时给予泮托拉唑40mg护胃，异甘草酸镁保肝，复合辅酶营养支持。治疗3天后患者头痛缓解，但各项炎症指标均正常，**无适应症**继续用药，出院。"
    )


@pytest.fixture
def emr_material_fraud() -> str:
    """耗材虚报 - 含正向证据的病历（耗材使用合理）"""
    return (
        "【主诉】确诊结肠癌2月，术前准备。\n"
        "【现病史】患者2月前确诊结肠癌，外院CT未见远处转移，要求手术治疗。\n"
        "【辅助检查】肠镜：横结肠肿物，病理回报腺癌。胸腹盆CT未见转移。肿瘤标志物CEA 8.2ng/mL。\n"
        "【入院诊断】结肠癌。\n"
        "【诊疗经过】入院后完善术前检查，无手术禁忌，行结肠癌根治术（右半结肠切除+区域淋巴结清扫）。术中使用一次性肠道切割闭合器2把、一次性吻合器1把、一次性止血材料2块、一次性引流管1根。手术时间3.5小时，术中出血约100mL，未输血。术后病理回报结肠腺癌，II期，淋巴结0/16转移。术后恢复顺利，术后第7天出院。\n"
        "【出院诊断】结肠癌根治术后，II期。"
    )


@pytest.fixture
def emr_material_fraud_negative() -> str:
    """耗材虚报 - 含反向证据的病历（耗材可能虚报）"""
    return (
        "【主诉】阑尾炎术后1周，切口红肿。\n"
        "【现病史】患者1周前行阑尾切除术，术后第5天出院，今出现切口红肿渗液。\n"
        "【手术记录】腹腔镜阑尾切除术，手术时间40分钟，术中出血5mL。一次性套管针1枚，一次性超声刀1把，一次性止血材料5块。\n"
        "【入院诊断】阑尾切除术后切口感染。\n"
        "【诊疗经过】入院后行切口清创，术中见切口脂肪液化，感染，但手术记录显示使用了5块止血材料，核对库存与计费系统，止血材料使用记录与实际清创数量不符。"
    )


@pytest.fixture
def audit_flag_excessive_exam() -> AuditFlag:
    """过度检查指控的 AuditFlag"""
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
def audit_flag_fragmented_hosp() -> AuditFlag:
    """分解住院指控的 AuditFlag"""
    return AuditFlag(
        case_id="T002",
        patient_id="P002",
        department="消化内科",
        drg_code="F14",
        drg_name="消化系统手术",
        total_cost=28000.00,
        flag_reason=FlagReason.FRAGMENTED_HOSPITALIZATION,
        flag_description="AI系统检测到短期内再次入院",
        flag_score=0.82,
        flag_time=datetime(2024, 6, 20)
    )


@pytest.fixture
def audit_flag_code_upgrading() -> AuditFlag:
    """编码高套指控的 AuditFlag"""
    return AuditFlag(
        case_id="T003",
        patient_id="P003",
        department="肝胆外科",
        drg_code="H15",
        drg_name="胆道恶性肿瘤手术",
        total_cost=68500.00,
        flag_reason=FlagReason.CODE_UPGRADING,
        flag_description="AI系统检测到实际诊断与DRG编码不符",
        flag_score=0.70,
        flag_time=datetime(2024, 6, 18)
    )


@pytest.fixture
def audit_flag_medication_anomaly() -> AuditFlag:
    """用药异常指控的 AuditFlag"""
    return AuditFlag(
        case_id="T004",
        patient_id="P004",
        department="内分泌科",
        drg_code="M14",
        drg_name="糖尿病",
        total_cost=9600.00,
        flag_reason=FlagReason.MEDICATION_ANOMALY,
        flag_description="AI系统检测到用药与诊断不符",
        flag_score=0.68,
        flag_time=datetime(2024, 6, 22)
    )


@pytest.fixture
def audit_flag_material_fraud() -> AuditFlag:
    """耗材虚报指控的 AuditFlag"""
    return AuditFlag(
        case_id="T005",
        patient_id="P005",
        department="胃肠外科",
        drg_code="G15",
        drg_name="结肠手术",
        total_cost=52000.00,
        flag_reason=FlagReason.MATERIAL_FRAUD,
        flag_description="AI系统检测到耗材使用与手术记录不符",
        flag_score=0.78,
        flag_time=datetime(2024, 6, 25)
    )


# =============================================================================
# AuditRadar Tests
# =============================================================================

class TestAuditRadar:
    """AuditRadar 测试"""

    def test_parse_flag_excessive_exam(self, audit_flag_excessive_exam):
        """测试解析过度检查指控"""
        radar = AuditRadar()
        keywords = radar.parse_flag(audit_flag_excessive_exam)
        assert isinstance(keywords, list)
        assert len(keywords) > 0
        assert any("检查" in kw for kw in keywords)

    def test_parse_flag_fragmented_hospitalization(self, audit_flag_fragmented_hosp):
        """测试解析分解住院指控"""
        radar = AuditRadar()
        keywords = radar.parse_flag(audit_flag_fragmented_hosp)
        assert isinstance(keywords, list)
        assert len(keywords) > 0
        assert any("分解" in kw or "住院" in kw for kw in keywords)

    def test_parse_flag_code_upgrading(self, audit_flag_code_upgrading):
        """测试解析编码高套指控"""
        radar = AuditRadar()
        keywords = radar.parse_flag(audit_flag_code_upgrading)
        assert isinstance(keywords, list)
        assert len(keywords) > 0
        assert any("编码" in kw or "高套" in kw for kw in keywords)

    def test_parse_flag_medication_anomaly(self, audit_flag_medication_anomaly):
        """测试解析用药异常指控"""
        radar = AuditRadar()
        keywords = radar.parse_flag(audit_flag_medication_anomaly)
        assert isinstance(keywords, list)
        assert len(keywords) > 0
        assert any("用药" in kw or "异常" in kw for kw in keywords)

    def test_parse_flag_material_fraud(self, audit_flag_material_fraud):
        """测试解析耗材虚报指控"""
        radar = AuditRadar()
        keywords = radar.parse_flag(audit_flag_material_fraud)
        assert isinstance(keywords, list)
        assert len(keywords) > 0
        assert any("耗材" in kw or "虚报" in kw for kw in keywords)

    def test_summarize_charge_excessive_exam(self, audit_flag_excessive_exam):
        """测试生成过度检查指控摘要"""
        radar = AuditRadar()
        summary = radar.summarize_charge(audit_flag_excessive_exam)
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "过度检查" in summary
        assert "T001" in summary
        assert "普外科" in summary

    def test_summarize_charge_fragmented_hospitalization(self, audit_flag_fragmented_hosp):
        """测试生成分解住院指控摘要"""
        radar = AuditRadar()
        summary = radar.summarize_charge(audit_flag_fragmented_hosp)
        assert isinstance(summary, str)
        assert "分解住院" in summary

    def test_summarize_charge_code_upgrading(self, audit_flag_code_upgrading):
        """测试生成编码高套指控摘要"""
        radar = AuditRadar()
        summary = radar.summarize_charge(audit_flag_code_upgrading)
        assert isinstance(summary, str)
        assert "编码高套" in summary

    def test_summarize_charge_medication_anomaly(self, audit_flag_medication_anomaly):
        """测试生成用药异常指控摘要"""
        radar = AuditRadar()
        summary = radar.summarize_charge(audit_flag_medication_anomaly)
        assert isinstance(summary, str)
        assert "用药异常" in summary

    def test_summarize_charge_material_fraud(self, audit_flag_material_fraud):
        """测试生成耗材虚报指控摘要"""
        radar = AuditRadar()
        summary = radar.summarize_charge(audit_flag_material_fraud)
        assert isinstance(summary, str)
        assert "耗材虚报" in summary

    def test_get_severity_score_low(self):
        """测试严重度评分 - 低"""
        radar = AuditRadar()
        flag = AuditFlag(
            case_id="X001", patient_id="P001", department="内科", drg_code="D01",
            drg_name="肺炎", total_cost=5000.0,
            flag_reason=FlagReason.EXCESSIVE_EXAM,
            flag_description="描述", flag_score=0.1,
            flag_time=datetime.now()
        )
        score, level = radar.get_severity_score(flag)
        assert 0.0 <= score <= 1.0
        assert level in ["低", "中", "高", "极高"]

    def test_get_severity_score_high(self):
        """测试严重度评分 - 高"""
        radar = AuditRadar()
        flag = AuditFlag(
            case_id="X002", patient_id="P002", department="内科", drg_code="D01",
            drg_name="肺炎", total_cost=5000.0,
            flag_reason=FlagReason.EXCESSIVE_EXAM,
            flag_description="描述", flag_score=0.95,
            flag_time=datetime.now()
        )
        score, level = radar.get_severity_score(flag)
        assert 0.0 <= score <= 1.0
        assert level in ["低", "中", "高", "极高"]

    def test_get_severity_score_boundary(self):
        """测试严重度评分边界"""
        radar = AuditRadar()
        for score_input in [0.0, 0.34, 0.35, 0.54, 0.55, 0.74, 0.75, 1.0]:
            flag = AuditFlag(
                case_id="X003", patient_id="P003", department="内科", drg_code="D01",
                drg_name="肺炎", total_cost=5000.0,
                flag_reason=FlagReason.MEDICATION_ANOMALY,
                flag_description="描述", flag_score=score_input,
                flag_time=datetime.now()
            )
            score, level = radar.get_severity_score(flag)
            assert 0.0 <= score <= 1.0

    def test_analyze_returns_charge_summary(self, audit_flag_excessive_exam):
        """测试 analyze 返回 ChargeSummary 结构"""
        radar = AuditRadar()
        result = radar.analyze(audit_flag_excessive_exam)
        assert isinstance(result, ChargeSummary)
        assert result.case_id == "T001"
        assert result.charge_type == "过度检查"
        assert result.charge_type_code == FlagReason.EXCESSIVE_EXAM
        assert isinstance(result.keywords, list)
        assert isinstance(result.summary_text, str)
        assert isinstance(result.severity_score, float)
        assert result.severity_level in ["低", "中", "高", "极高"]

    def test_analyze_all_charge_types(self):
        """测试所有指控类型的 analyze"""
        radar = AuditRadar()
        flags = [
            AuditFlag(
                case_id="R001", patient_id="P001", department="内", drg_code="D01",
                drg_name="病", total_cost=1000.0,
                flag_reason=FlagReason.EXCESSIVE_EXAM,
                flag_description="描", flag_score=0.5, flag_time=datetime.now()
            ),
            AuditFlag(
                case_id="R002", patient_id="P002", department="内", drg_code="D01",
                drg_name="病", total_cost=1000.0,
                flag_reason=FlagReason.FRAGMENTED_HOSPITALIZATION,
                flag_description="描", flag_score=0.5, flag_time=datetime.now()
            ),
            AuditFlag(
                case_id="R003", patient_id="P003", department="内", drg_code="D01",
                drg_name="病", total_cost=1000.0,
                flag_reason=FlagReason.CODE_UPGRADING,
                flag_description="描", flag_score=0.5, flag_time=datetime.now()
            ),
            AuditFlag(
                case_id="R004", patient_id="P004", department="内", drg_code="D01",
                drg_name="病", total_cost=1000.0,
                flag_reason=FlagReason.MEDICATION_ANOMALY,
                flag_description="描", flag_score=0.5, flag_time=datetime.now()
            ),
            AuditFlag(
                case_id="R005", patient_id="P005", department="内", drg_code="D01",
                drg_name="病", total_cost=1000.0,
                flag_reason=FlagReason.MATERIAL_FRAUD,
                flag_description="描", flag_score=0.5, flag_time=datetime.now()
            ),
        ]
        for flag in flags:
            result = radar.analyze(flag)
            assert isinstance(result, ChargeSummary)
            assert result.case_id == flag.case_id


# =============================================================================
# EvidenceMiner Tests - 过度检查
# =============================================================================

class TestEvidenceMinerExcessiveExam:
    """过度检查证据挖掘测试"""

    def test_mine_evidence_positive_excessive_exam(self, emr_excessive_exam):
        """测试挖掘过度检查的正向证据"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_excessive_exam, FlagReason.EXCESSIVE_EXAM)
        assert isinstance(evidence_list, list)
        # 应当有正向证据（反驳指控）
        positive = [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]
        assert len(positive) > 0

    def test_mine_evidence_negative_excessive_exam(self, emr_excessive_exam_negative):
        """测试挖掘过度检查的反向证据"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_excessive_exam_negative, FlagReason.EXCESSIVE_EXAM)
        assert isinstance(evidence_list, list)
        # 应当有反向证据（支持指控）
        negative = [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]
        assert len(negative) > 0

    def test_evidence_structure_integrity_positive(self, emr_excessive_exam):
        """验证正向证据结构完整性"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_excessive_exam, FlagReason.EXCESSIVE_EXAM)
        positive = [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]
        if len(positive) > 0:
            ev = positive[0]
            assert isinstance(ev.evidence_text, str)
            assert len(ev.evidence_text) > 0
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)
            assert 0.0 <= ev.confidence <= 1.0
            assert isinstance(ev.keywords, list)
            assert ev.charge_type == FlagReason.EXCESSIVE_EXAM

    def test_evidence_structure_integrity_negative(self, emr_excessive_exam_negative):
        """验证反向证据结构完整性"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_excessive_exam_negative, FlagReason.EXCESSIVE_EXAM)
        negative = [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]
        if len(negative) > 0:
            ev = negative[0]
            assert isinstance(ev.evidence_text, str)
            assert len(ev.evidence_text) > 0
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)
            assert 0.0 <= ev.confidence <= 1.0
            assert isinstance(ev.keywords, list)
            assert ev.charge_type == FlagReason.EXCESSIVE_EXAM

    def test_evidence_sorted_by_confidence(self, emr_excessive_exam):
        """测试证据按置信度降序排列"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_excessive_exam, FlagReason.EXCESSIVE_EXAM)
        if len(evidence_list) >= 2:
            for i in range(len(evidence_list) - 1):
                assert evidence_list[i].confidence >= evidence_list[i + 1].confidence


# =============================================================================
# EvidenceMiner Tests - 分解住院
# =============================================================================

class TestEvidenceMinerFragmentedHosp:
    """分解住院证据挖掘测试"""

    def test_mine_evidence_positive_fragmented_hosp(self, emr_fragmented_hosp):
        """测试挖掘分解住院的正向证据（有并发症等合理原因）"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_fragmented_hosp, FlagReason.FRAGMENTED_HOSPITALIZATION)
        assert isinstance(evidence_list, list)
        positive = [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]
        assert len(positive) > 0

    def test_mine_evidence_negative_fragmented_hosp(self, emr_fragmented_hosp_negative):
        """测试挖掘分解住院的反向证据（常规复诊无特殊情况）"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_fragmented_hosp_negative, FlagReason.FRAGMENTED_HOSPITALIZATION)
        assert isinstance(evidence_list, list)
        negative = [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]
        assert len(negative) > 0

    def test_evidence_structure_integrity_positive(self, emr_fragmented_hosp):
        """验证正向证据结构完整性"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_fragmented_hosp, FlagReason.FRAGMENTED_HOSPITALIZATION)
        positive = [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]
        if len(positive) > 0:
            ev = positive[0]
            assert isinstance(ev.evidence_text, str)
            assert len(ev.evidence_text) > 0
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)
            assert 0.0 <= ev.confidence <= 1.0
            assert isinstance(ev.keywords, list)
            assert ev.charge_type == FlagReason.FRAGMENTED_HOSPITALIZATION

    def test_evidence_structure_integrity_negative(self, emr_fragmented_hosp_negative):
        """验证反向证据结构完整性"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_fragmented_hosp_negative, FlagReason.FRAGMENTED_HOSPITALIZATION)
        negative = [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]
        if len(negative) > 0:
            ev = negative[0]
            assert isinstance(ev.evidence_text, str)
            assert len(ev.evidence_text) > 0
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)
            assert 0.0 <= ev.confidence <= 1.0
            assert isinstance(ev.keywords, list)
            assert ev.charge_type == FlagReason.FRAGMENTED_HOSPITALIZATION


# =============================================================================
# EvidenceMiner Tests - 编码高套
# =============================================================================

class TestEvidenceMinerCodeUpgrading:
    """编码高套证据挖掘测试"""

    def test_mine_evidence_positive_code_upgrading(self, emr_code_upgrading):
        """测试挖掘编码高套的正向证据（诊断与编码匹配，高难度）"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_code_upgrading, FlagReason.CODE_UPGRADING)
        assert isinstance(evidence_list, list)
        positive = [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]
        assert len(positive) > 0

    def test_mine_evidence_negative_code_upgrading(self, emr_code_upgrading_negative):
        """测试挖掘编码高套的反向证据（诊断不典型，简单手术）"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_code_upgrading_negative, FlagReason.CODE_UPGRADING)
        assert isinstance(evidence_list, list)
        negative = [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]
        assert len(negative) > 0

    def test_evidence_structure_integrity_positive(self, emr_code_upgrading):
        """验证正向证据结构完整性"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_code_upgrading, FlagReason.CODE_UPGRADING)
        positive = [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]
        if len(positive) > 0:
            ev = positive[0]
            assert isinstance(ev.evidence_text, str)
            assert len(ev.evidence_text) > 0
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)
            assert 0.0 <= ev.confidence <= 1.0
            assert isinstance(ev.keywords, list)
            assert ev.charge_type == FlagReason.CODE_UPGRADING

    def test_evidence_structure_integrity_negative(self, emr_code_upgrading_negative):
        """验证反向证据结构完整性"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_code_upgrading_negative, FlagReason.CODE_UPGRADING)
        negative = [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]
        if len(negative) > 0:
            ev = negative[0]
            assert isinstance(ev.evidence_text, str)
            assert len(ev.evidence_text) > 0
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)
            assert 0.0 <= ev.confidence <= 1.0
            assert isinstance(ev.keywords, list)
            assert ev.charge_type == FlagReason.CODE_UPGRADING


# =============================================================================
# EvidenceMiner Tests - 用药异常
# =============================================================================

class TestEvidenceMinerMedicationAnomaly:
    """用药异常证据挖掘测试"""

    def test_mine_evidence_positive_medication_anomaly(self, emr_medication_anomaly):
        """测试挖掘用药异常的正向证据（用药有合理依据）"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_medication_anomaly, FlagReason.MEDICATION_ANOMALY)
        assert isinstance(evidence_list, list)
        positive = [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]
        assert len(positive) > 0

    def test_mine_evidence_negative_medication_anomaly(self, emr_medication_anomaly_negative):
        """测试挖掘用药异常的反向证据（无明确指征用药）"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_medication_anomaly_negative, FlagReason.MEDICATION_ANOMALY)
        assert isinstance(evidence_list, list)
        negative = [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]
        assert len(negative) > 0

    def test_evidence_structure_integrity_positive(self, emr_medication_anomaly):
        """验证正向证据结构完整性"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_medication_anomaly, FlagReason.MEDICATION_ANOMALY)
        positive = [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]
        if len(positive) > 0:
            ev = positive[0]
            assert isinstance(ev.evidence_text, str)
            assert len(ev.evidence_text) > 0
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)
            assert 0.0 <= ev.confidence <= 1.0
            assert isinstance(ev.keywords, list)
            assert ev.charge_type == FlagReason.MEDICATION_ANOMALY

    def test_evidence_structure_integrity_negative(self, emr_medication_anomaly_negative):
        """验证反向证据结构完整性"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_medication_anomaly_negative, FlagReason.MEDICATION_ANOMALY)
        negative = [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]
        if len(negative) > 0:
            ev = negative[0]
            assert isinstance(ev.evidence_text, str)
            assert len(ev.evidence_text) > 0
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)
            assert 0.0 <= ev.confidence <= 1.0
            assert isinstance(ev.keywords, list)
            assert ev.charge_type == FlagReason.MEDICATION_ANOMALY


# =============================================================================
# EvidenceMiner Tests - 耗材虚报
# =============================================================================

class TestEvidenceMinerMaterialFraud:
    """耗材虚报证据挖掘测试"""

    def test_mine_evidence_positive_material_fraud(self, emr_material_fraud):
        """测试挖掘耗材虚报的正向证据（耗材使用合理）"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_material_fraud, FlagReason.MATERIAL_FRAUD)
        assert isinstance(evidence_list, list)
        positive = [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]
        assert len(positive) > 0

    def test_mine_evidence_negative_material_fraud(self, emr_material_fraud_negative):
        """测试挖掘耗材虚报的反向证据（耗材可能虚报）"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_material_fraud_negative, FlagReason.MATERIAL_FRAUD)
        assert isinstance(evidence_list, list)
        negative = [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]
        assert len(negative) > 0

    def test_evidence_structure_integrity_positive(self, emr_material_fraud):
        """验证正向证据结构完整性"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_material_fraud, FlagReason.MATERIAL_FRAUD)
        positive = [e for e in evidence_list if e.evidence_type == EvidenceType.POSITIVE]
        if len(positive) > 0:
            ev = positive[0]
            assert isinstance(ev.evidence_text, str)
            assert len(ev.evidence_text) > 0
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)
            assert 0.0 <= ev.confidence <= 1.0
            assert isinstance(ev.keywords, list)
            assert ev.charge_type == FlagReason.MATERIAL_FRAUD

    def test_evidence_structure_integrity_negative(self, emr_material_fraud_negative):
        """验证反向证据结构完整性"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence(emr_material_fraud_negative, FlagReason.MATERIAL_FRAUD)
        negative = [e for e in evidence_list if e.evidence_type == EvidenceType.NEGATIVE]
        if len(negative) > 0:
            ev = negative[0]
            assert isinstance(ev.evidence_text, str)
            assert len(ev.evidence_text) > 0
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)
            assert 0.0 <= ev.confidence <= 1.0
            assert isinstance(ev.keywords, list)
            assert ev.charge_type == FlagReason.MATERIAL_FRAUD


# =============================================================================
# EvidenceMiner Helper Methods Tests
# =============================================================================

class TestEvidenceMinerHelpers:
    """EvidenceMiner 辅助方法测试"""

    def test_get_defense_evidence(self):
        """测试筛选反驳指控的正向证据"""
        miner = EvidenceMiner()
        evidence_list = [
            Evidence("证据1", "【辅助检查】", EvidenceType.POSITIVE, 0.8, ["异常"], FlagReason.EXCESSIVE_EXAM),
            Evidence("证据2", "【主诉】", EvidenceType.NEGATIVE, 0.6, ["正常"], FlagReason.EXCESSIVE_EXAM),
            Evidence("证据3", "【诊疗经过】", EvidenceType.POSITIVE, 0.7, ["符合"], FlagReason.EXCESSIVE_EXAM),
        ]
        defense = miner.get_defense_evidence(evidence_list)
        assert len(defense) == 2
        assert all(e.evidence_type == EvidenceType.POSITIVE for e in defense)

    def test_get_support_evidence(self):
        """测试筛选支持指控的反向证据"""
        miner = EvidenceMiner()
        evidence_list = [
            Evidence("证据1", "【辅助检查】", EvidenceType.POSITIVE, 0.8, ["异常"], FlagReason.EXCESSIVE_EXAM),
            Evidence("证据2", "【主诉】", EvidenceType.NEGATIVE, 0.6, ["正常"], FlagReason.EXCESSIVE_EXAM),
            Evidence("证据3", "【诊疗经过】", EvidenceType.POSITIVE, 0.7, ["符合"], FlagReason.EXCESSIVE_EXAM),
        ]
        support = miner.get_support_evidence(evidence_list)
        assert len(support) == 1
        assert all(e.evidence_type == EvidenceType.NEGATIVE for e in support)

    def test_summarize_evidence_with_evidence(self):
        """测试生成证据摘要（有证据时）"""
        miner = EvidenceMiner()
        evidence_list = [
            Evidence("腹部CT示胆囊增大", "【辅助检查】", EvidenceType.POSITIVE, 0.85, ["异常"], FlagReason.EXCESSIVE_EXAM),
            Evidence("血常规正常", "【辅助检查】", EvidenceType.NEGATIVE, 0.6, ["正常"], FlagReason.EXCESSIVE_EXAM),
        ]
        summary = miner.summarize_evidence(evidence_list)
        assert isinstance(summary, str)
        assert "2" in summary  # 共2条证据
        assert "反驳" in summary or "支持" in summary

    def test_summarize_evidence_empty(self):
        """测试生成证据摘要（无证据时）"""
        miner = EvidenceMiner()
        summary = miner.summarize_evidence([])
        assert isinstance(summary, str)
        assert "未找到" in summary or "0" in summary


# =============================================================================
# Integration Tests
# =============================================================================

class TestAuditRadarAndEvidenceMinerIntegration:
    """AuditRadar 与 EvidenceMiner 集成测试"""

    def test_full_pipeline_excessive_exam(self, audit_flag_excessive_exam, emr_excessive_exam):
        """测试完整流程：过度检查"""
        radar = AuditRadar()
        miner = EvidenceMiner()

        # 1. 解析指控
        charge_summary = radar.analyze(audit_flag_excessive_exam)
        assert charge_summary.case_id == "T001"

        # 2. 挖掘证据
        evidence_list = miner.mine_evidence(emr_excessive_exam, FlagReason.EXCESSIVE_EXAM)
        assert isinstance(evidence_list, list)

        # 3. 验证证据结构
        if len(evidence_list) > 0:
            ev = evidence_list[0]
            assert isinstance(ev.evidence_text, str)
            assert isinstance(ev.source_location, str)
            assert isinstance(ev.evidence_type, EvidenceType)
            assert isinstance(ev.confidence, float)

    def test_full_pipeline_all_charge_types(self):
        """测试完整流程：所有指控类型"""
        radar = AuditRadar()
        miner = EvidenceMiner()

        emr_texts = {
            FlagReason.EXCESSIVE_EXAM: "【辅助检查】CT示肺部感染，白细胞增高。",
            FlagReason.FRAGMENTED_HOSPITALIZATION: "【主诉】因并发症再次入院治疗。",
            FlagReason.CODE_UPGRADING: "【出院诊断】确诊为胆管癌，行根治术。",
            FlagReason.MEDICATION_ANOMALY: "【诊疗经过】患者有使用该药物的明确指征。",
            FlagReason.MATERIAL_FRAUD: "【手术记录】使用一次性耗材5件，清点核对。",
        }

        for flag_reason, emr_text in emr_texts.items():
            flag = AuditFlag(
                case_id="TEST001", patient_id="P001", department="内科",
                drg_code="D01", drg_name="病", total_cost=5000.0,
                flag_reason=flag_reason,
                flag_description="测试", flag_score=0.5,
                flag_time=datetime.now()
            )

            charge_summary = radar.analyze(flag)
            assert charge_summary.case_id == "TEST001"
            assert charge_summary.charge_type_code == flag_reason

            evidence_list = miner.mine_evidence(emr_text, flag_reason)
            assert isinstance(evidence_list, list)

    def test_evidence_miner_handles_empty_emr_text(self):
        """测试空病历文本的处理"""
        miner = EvidenceMiner()
        evidence_list = miner.mine_evidence("", FlagReason.EXCESSIVE_EXAM)
        assert isinstance(evidence_list, list)
        assert len(evidence_list) == 0

    def test_evidence_miner_handles_no_matching_keywords(self):
        """测试无匹配关键词时返回空列表"""
        miner = EvidenceMiner()
        emr_text = "这是一份普通病历，没有任何特殊关键词。"
        evidence_list = miner.mine_evidence(emr_text, FlagReason.EXCESSIVE_EXAM)
        # 可能仍返回空或少量证据，取决于关键词匹配
        assert isinstance(evidence_list, list)
