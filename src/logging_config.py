"""日志配置模块 - 统一配置项目日志系统

配置说明：
- 文件日志：logs/advocate.log（按日期切割）
- 控制台日志：彩色格式输出
- 敏感信息（API key）不会被记录
"""

import logging
import logging.handlers
import os
import re
from pathlib import Path
from typing import Optional

# 敏感信息模式（不会被记录）
SENSITIVE_PATTERNS = [
    (re.compile(r'(api[_-]?key)', re.IGNORECASE), '[API_KEY]'),
    (re.compile(r'(secret[_-]?key)', re.IGNORECASE), '[SECRET]'),
    (re.compile(r'(password)', re.IGNORECASE), '[PASSWORD]'),
    (re.compile(r'(token)', re.IGNORECASE), '[TOKEN]'),
    (re.compile(r'OPENAI_API_KEY\s*=\s*["\']?[A-Za-z0-9_-]+'), 'OPENAI_API_KEY=[REDACTED]'),
    (re.compile(r'ANTHROPIC_API_KEY\s*=\s*["\']?[A-Za-z0-9_-]+'), 'ANTHROPIC_API_KEY=[REDACTED]'),
    (re.compile(r'SILICONFLOW_API_KEY\s*=\s*["\']?[A-Za-z0-9_-]+'), 'SILICONFLOW_API_KEY=[REDACTED]'),
]


class SensitiveDataFilter(logging.Filter):
    """日志过滤器：移除敏感信息"""

    def filter(self, record: logging.LogRecord) -> bool:
        """过滤敏感信息"""
        if record.msg:
            msg = str(record.msg)
            for pattern, replacement in SENSITIVE_PATTERNS:
                msg = pattern.sub(replacement, msg)
            record.msg = msg

        if record.args:
            new_args = []
            for arg in record.args:
                if isinstance(arg, str):
                    for pattern, replacement in SENSITIVE_PATTERNS:
                        arg = pattern.sub(replacement, arg)
                new_args.append(arg)
            record.args = tuple(new_args)

        return True


def get_log_dir() -> Path:
    """获取日志目录"""
    base_dir = Path(__file__).parent.parent.parent
    log_dir = base_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def setup_logging(
    verbose: bool = False,
    log_file: Optional[str] = None,
    log_level: Optional[int] = None,
) -> logging.Logger:
    """配置日志系统

    Args:
        verbose: 是否启用DEBUG级别详细输出
        log_file: 自定义日志文件路径（默认 logs/advocate.log）
        log_level: 自定义日志级别

    Returns:
        配置好的根logger
    """
    # 避免重复配置
    root_logger = logging.getLogger()
    if root_logger.handlers:
        return root_logger

    # 确定日志级别
    if log_level is None:
        log_level = logging.DEBUG if verbose else logging.INFO

    root_logger.setLevel(log_level)

    # 日志格式
    file_format = logging.Formatter(
        "%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_format = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # 敏感信息过滤器
    sensitive_filter = SensitiveDataFilter()

    # 1. 文件处理器（按日期切割）
    if log_file is None:
        log_file = str(get_log_dir() / "advocate.log")

    try:
        file_handler = logging.handlers.TimedRotatingFileHandler(
            filename=log_file,
            when="midnight",  # 每天切割
            interval=1,
            backupCount=30,  # 保留30天日志
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)  # 文件记录所有级别
        file_handler.setFormatter(file_format)
        file_handler.addFilter(sensitive_filter)
        root_logger.addHandler(file_handler)
    except (OSError, IOError) as e:
        # 无法创建日志文件时，继续运行但提示
        print(f"警告: 无法创建日志文件 {log_file}: {e}")

    # 2. 控制台处理器（彩色输出）
    try:
        import colorlog

        console_handler = colorlog.StreamHandler()
        console_handler.setLevel(log_level)

        # 彩色格式
        console_formatter = colorlog.ColoredFormatter(
            "%(log_color)s%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
            log_colors={
                "DEBUG": "cyan",
                "INFO": "green",
                "WARNING": "yellow",
                "ERROR": "red",
                "CRITICAL": "red,bg_white",
            },
        )
        console_handler.setFormatter(console_formatter)
        console_handler.addFilter(sensitive_filter)
        root_logger.addHandler(console_handler)
    except ImportError:
        # colorlog 未安装时使用普通格式
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_handler.setFormatter(console_format)
        console_handler.addFilter(sensitive_filter)
        root_logger.addHandler(console_handler)

    # 记录启动信息
    root_logger.info("=" * 50)
    root_logger.info("日志系统初始化完成")
    root_logger.info(f"日志级别: {logging.getLevelName(log_level)}")
    root_logger.info(f"日志文件: {log_file}")
    root_logger.info("敏感信息过滤器: 已启用")
    root_logger.info("=" * 50)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """获取指定名称的logger（便捷函数）

    Args:
        name: logger名称，通常使用 __name__

    Returns:
        配置好的logger
    """
    return logging.getLogger(name)