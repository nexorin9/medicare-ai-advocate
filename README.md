# 医保AI审计辩护人 (Medicare AI Advocate)

当医院医保审核系统对某笔医疗费用标注为可疑时，传统的人工申诉流程往往耗时耗力且效果不佳。本项目构建一个**AI辩护引擎**：从病历中自动提取反驳证据，生成结构化的申诉草稿（技术版/管理版/患者版），让人机协同申诉流程标准化、可复用。

## 核心功能

- **智能指控解析**：解析AI审计系统的5种典型指控类型（过度检查、分解住院、编码高套、用药异常、耗材虚报）
- **证据自动挖掘**：从病历文本中抽取与指控方向相反的证据片段（检查结果阴性、用药合理依据、入出院指征等）
- **LLM辩护生成**：调用大语言模型生成"指控-反驳"对偶结构，提供有力的反驳论据
- **三版本申诉稿**：自动生成技术版（医保局审核员）、管理版（科主任）、患者版（通俗易懂）三种格式
- **批量处理与统计**：支持批量处理科室或全院数据，输出指控分布统计报告

## 技术栈

- **Python 3.10+**
- **OpenAI GPT-4 / Anthropic Claude / 硅基流动** 等LLM API（统一封装）
- **pandas** - 数据处理
- **python-docx** - Word文档导出
- **Jinja2** - HTML报告模板
- **pytest** - 单元测试

## 目录结构

```
medicare-ai-advocate/
├── .gitignore
├── README.md
├── buymeacoffee.png
├── requirements.txt
├── .env.example
├── pyproject.toml
├── data/
│   ├── audit_flags.csv      # AI审计标注数据
│   ├── emr_texts.json       # 病历文本
│   └── generate_mock_data.py
├── templates/
│   └── report_template.html  # HTML报告模板
├── src/
│   ├── __init__.py
│   ├── cli.py                # 命令行入口
│   ├── logging_config.py    # 日志配置
│   ├── models/               # 数据模型
│   │   ├── audit_flag.py
│   │   ├── emr_loader.py
│   │   └── loader.py
│   ├── radar/                # 指控解析与证据挖掘
│   │   ├── audit_radar.py
│   │   └── evidence_miner.py
│   ├── llm/                  # LLM客户端封装
│   │   └── llm_client.py
│   ├── engine/               # 核心引擎
│   │   ├── advocate_engine.py
│   │   ├── appeal_drafter.py
│   │   └── pipeline.py
│   ├── exports/              # 导出模块
│   │   └── docx_exporter.py
│   └── reports/              # 报告模块
│       └── summary_report.py
└── tests/                    # 测试
    ├── test_models.py
    ├── test_radar.py
    ├── test_engine.py
    └── test_integration.py
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置API密钥

```bash
cp .env.example .env
# 编辑 .env，填入您的 API Key
```

### 3. 生成模拟数据

```bash
python data/generate_mock_data.py
```

### 4. 运行CLI

```bash
# 单病例模式
python -m src.cli --case-id A001

# 批量模式
python -m src.cli --batch --input data/audit_flags.csv

# 生成HTML报告
python -m src.cli --case-id A001 --report --output report.html
```

## 使用场景

- **信息科**：快速响应AI审计系统的可疑标注，生成标准化工单回复
- **医保办**：准备申诉材料时获取AI辅助的证据梳理与论点建议
- **科室**：科主任了解被审查病例的详细情况，准备管理版说明
- **病案室**：批量分析近期被标注病例，优化内部质控流程

## 项目类型

实用工具 + AI实验

## License

MIT

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
