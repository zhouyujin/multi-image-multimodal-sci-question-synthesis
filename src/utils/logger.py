"""
日志模块（步骤 2 交付）

目标：
- 提供统一的日志初始化方法；
- 同时输出到控制台与文件；
- 支持通过 .env/CLI 控制日志级别与目录；
- 代码尽量轻量，不依赖第三方库。
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def setup_logging(
    *,
    log_dir: str = "logs",
    log_level: str = "INFO",
    log_file: Optional[str] = None,
) -> Path:
    """
    初始化日志（建议程序启动时调用一次）。

    参数：
    - log_dir: 日志目录
    - log_level: INFO/DEBUG/WARNING/ERROR
    - log_file: 自定义日志文件名（可选）；若不传则生成带时间戳的默认文件名

    返回：
    - 实际日志文件路径
    """

    level = getattr(logging, log_level.upper(), logging.INFO)

    # 避免重复初始化导致重复输出
    root = logging.getLogger()
    if root.handlers:
        # 已初始化：只返回一个“推测”的日志文件路径（尽量不打扰现有 handler）
        return Path(log_dir) / (log_file or "run.log")

    _ensure_dir(log_dir)
    if not log_file:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"run_{ts}.log"
    log_path = Path(log_dir) / log_file

    fmt = (
        "%(asctime)s | %(levelname)s | %(processName)s | %(threadName)s | "
        "%(name)s:%(lineno)d | %(message)s"
    )
    datefmt = "%Y-%m-%d %H:%M:%S"

    root.setLevel(level)

    # 控制台
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
    root.addHandler(ch)

    # 文件
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
    root.addHandler(fh)

    # 降低第三方库噪音（后续会用到 requests/httpx/datasets 等）
    for noisy in ["urllib3", "httpx", "datasets", "huggingface_hub"]:
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))

    # 在日志中打印关键上下文（便于排查）
    logging.getLogger(__name__).info("日志初始化完成：log_path=%s level=%s", log_path, log_level)
    logging.getLogger(__name__).debug("PWD=%s", os.getcwd())
    return log_path


def get_logger(name: str) -> logging.Logger:
    """获取命名 logger。"""

    return logging.getLogger(name)

