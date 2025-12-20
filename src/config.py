"""
配置模块（步骤 2 交付）

目标：
1) 读取根目录 .env（模板文件已提供），并写入进程环境变量；
2) 支持 CLI 参数覆盖；
3) 支持 JSON 配置文件覆盖（不引入额外依赖，避免 YAML 依赖问题）；
4) 对外提供统一 Settings 对象，供全项目使用。
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(RuntimeError):
    """配置错误（缺失/格式非法/值不合法）。"""


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if (value.startswith("'") and value.endswith("'")) or (
        value.startswith('"') and value.endswith('"')
    ):
        return value[1:-1]
    return value


def load_env_file(env_path: str | Path = ".env") -> None:
    """
    读取 .env 文件并写入 os.environ。

    说明：
    - 不依赖 python-dotenv，保证环境最小可运行；
    - 若同名环境变量已存在，则默认不覆盖（便于 CI/容器注入）。
    """

    path = Path(env_path)
    if not path.exists():
        # 按题目要求根目录必须有 .env；但为了更健壮，这里只在真正使用时再严格校验。
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = _strip_quotes(value)
        if not key:
            continue
        os.environ.setdefault(key, value)


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    try:
        return int(val)
    except ValueError as e:
        raise ConfigError(f"环境变量 {name} 必须是整数，实际为：{val!r}") from e


@dataclass(frozen=True)
class Settings:
    """全局配置（建议在程序启动时构建一次，后续只读使用）。"""

    # OpenAI 风格 API
    openai_api_key: str
    openai_base_url: str
    openai_model: str

    # 生成参数
    seed: int = 42
    questions_per_sample: int = 3
    concurrency: int = 8
    qps: int = 2
    max_retries: int = 6
    timeout_s: int = 120

    # 日志
    log_level: str = "INFO"
    log_dir: str = "logs"

    # 数据路径（后续步骤会用到；这里先预留默认值）
    data_dir: str = "data"


def load_json_config(config_path: str | Path) -> dict[str, Any]:
    """
    读取 JSON 配置文件。

    约束：
    - 只支持 JSON（避免引入 YAML 依赖）
    - 文件不存在/JSON 非法会抛 ConfigError
    """

    path = Path(config_path)
    if not path.exists():
        raise ConfigError(f"配置文件不存在：{path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ConfigError(f"配置文件 JSON 解析失败：{path}；{e}") from e


def apply_overrides_from_dict(overrides: dict[str, Any]) -> None:
    """
    将字典形式的覆盖项写入环境变量（以便统一通过 Settings 构建）。

    说明：
    - 该函数只处理本项目关心的键；未知键会被忽略（避免误配置）。
    """

    mapping: dict[str, str] = {
        # OpenAI
        "OPENAI_API_KEY": "openai_api_key",
        "OPENAI_BASE_URL": "openai_base_url",
        "OPENAI_MODEL": "openai_model",
        # Defaults
        "SEED": "seed",
        "QUESTIONS_PER_SAMPLE": "questions_per_sample",
        "GEN_CONCURRENCY": "concurrency",
        "GEN_QPS": "qps",
        "GEN_MAX_RETRIES": "max_retries",
        "GEN_TIMEOUT_S": "timeout_s",
        # Logging
        "LOG_LEVEL": "log_level",
        "LOG_DIR": "log_dir",
        # Data
        "DATA_DIR": "data_dir",
    }

    # 允许两种写法：使用 env 风格 KEY，或使用 settings 字段名
    reverse_mapping = {v: k for k, v in mapping.items()}

    for k, v in overrides.items():
        if v is None:
            continue
        if k in mapping:
            os.environ[k] = str(v)
        elif k in reverse_mapping:
            os.environ[reverse_mapping[k]] = str(v)
        else:
            # 忽略未知键
            continue


def build_settings() -> Settings:
    """
    构建 Settings（严格校验必要配置）。

    必要项：
    - OPENAI_API_KEY
    - OPENAI_BASE_URL
    - OPENAI_MODEL
    """

    api_key = _env("OPENAI_API_KEY")
    base_url = _env("OPENAI_BASE_URL")
    model = _env("OPENAI_MODEL")

    if not api_key or api_key == "your_api_key_here":
        raise ConfigError(
            "缺少 OPENAI_API_KEY（请在根目录 .env 中填写，或通过环境变量注入）。"
        )
    if not base_url:
        raise ConfigError("缺少 OPENAI_BASE_URL（请在根目录 .env 中填写）。")
    if not model:
        raise ConfigError("缺少 OPENAI_MODEL（请在根目录 .env 中填写）。")

    return Settings(
        openai_api_key=api_key,
        openai_base_url=base_url,
        openai_model=model,
        seed=_env_int("SEED", 42),
        questions_per_sample=_env_int("QUESTIONS_PER_SAMPLE", 3),
        concurrency=_env_int("GEN_CONCURRENCY", 8),
        qps=_env_int("GEN_QPS", 2),
        max_retries=_env_int("GEN_MAX_RETRIES", 6),
        timeout_s=_env_int("GEN_TIMEOUT_S", 120),
        log_level=_env("LOG_LEVEL", "INFO") or "INFO",
        log_dir=_env("LOG_DIR", "logs") or "logs",
        data_dir=_env("DATA_DIR", "data") or "data",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """
    构建通用 CLI 参数解析器（后续各脚本可复用/扩展）。
    """

    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="JSON 配置文件路径（可选），内容会覆盖 .env 默认值。",
    )
    parser.add_argument("--seed", type=int, default=None, help="随机种子（默认 42）")
    parser.add_argument(
        "--questions-per-sample",
        type=int,
        default=None,
        help="每条样本生成问题数（默认 3）",
    )
    parser.add_argument(
        "--concurrency", type=int, default=None, help="并发数（默认读取 .env）"
    )
    parser.add_argument("--qps", type=int, default=None, help="客户端 QPS 限流（默认读取 .env）")
    parser.add_argument(
        "--max-retries", type=int, default=None, help="API 最大重试次数（默认读取 .env）"
    )
    parser.add_argument(
        "--timeout-s", type=int, default=None, help="API 请求超时秒数（默认读取 .env）"
    )
    parser.add_argument("--log-level", type=str, default=None, help="日志级别（INFO/DEBUG/..）")
    parser.add_argument("--log-dir", type=str, default=None, help="日志目录（默认 logs/）")
    parser.add_argument("--data-dir", type=str, default=None, help="数据目录（默认 data/）")
    return parser


def init_settings_from_cli(argv: list[str] | None = None) -> Settings:
    """
    推荐用法：各入口脚本启动时调用一次。

    优先级（低 → 高）：
    1) .env
    2) --config (JSON)
    3) CLI flags
    """

    load_env_file(".env")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.config:
        cfg = load_json_config(args.config)
        apply_overrides_from_dict(cfg)

    cli_overrides: dict[str, Any] = {
        "seed": args.seed,
        "questions_per_sample": args.questions_per_sample,
        "concurrency": args.concurrency,
        "qps": args.qps,
        "max_retries": args.max_retries,
        "timeout_s": args.timeout_s,
        "log_level": args.log_level,
        "log_dir": args.log_dir,
        "data_dir": args.data_dir,
    }
    apply_overrides_from_dict(cli_overrides)
    return build_settings()

