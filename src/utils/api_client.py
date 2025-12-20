"""
OpenAI 风格 API 客户端（步骤 5 交付）

强制要求对齐：
- 读取根目录 .env（通过 src.config.load_env_file）；
- 指数退避重试、限流、失败回退；
- 一键替换平台：仅修改 .env（OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL 等）。

说明：
- 本客户端以 OpenAI Chat Completions 兼容接口为目标：POST {base_url}/chat/completions
- 兼容常见聚合平台（字段略有差异时，可在此文件集中调整）
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urljoin

import requests

from src.config import load_env_file


class APIError(RuntimeError):
    """API 调用错误（最终失败）。"""


class RateLimiter:
    """
    简单 QPS 限流器（线程安全）。

    实现：每次请求前 sleep 到满足最小间隔。
    """

    def __init__(self, qps: float) -> None:
        self._lock = threading.Lock()
        self._min_interval = 0.0 if qps <= 0 else 1.0 / float(qps)
        self._last_ts = 0.0

    def acquire(self) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.time()
            wait = (self._last_ts + self._min_interval) - now
            if wait > 0:
                time.sleep(wait)
            self._last_ts = time.time()


@dataclass(frozen=True)
class OpenAIClientConfig:
    api_key: str
    base_url: str
    model: str
    timeout_s: int = 120
    max_retries: int = 6
    qps: int = 2
    # 可选回退
    fallback_base_url: Optional[str] = None
    fallback_model: Optional[str] = None


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    import os

    return os.environ.get(name, default)


def load_client_config_from_env() -> OpenAIClientConfig:
    """
    从 .env + 环境变量构建客户端配置。

    说明：
    - 这里不强制要求 api_key 一定存在（便于离线模式/无 Key 验收）；
    - 真正在线调用前会再检查。
    """

    load_env_file(".env")
    api_key = _env("OPENAI_API_KEY", "") or ""
    base_url = _env("OPENAI_BASE_URL", "") or ""
    model = _env("OPENAI_MODEL", "") or ""
    timeout_s = int(_env("GEN_TIMEOUT_S", "120") or "120")
    max_retries = int(_env("GEN_MAX_RETRIES", "6") or "6")
    qps = int(_env("GEN_QPS", "2") or "2")

    fallback_base_url = _env("OPENAI_FALLBACK_BASE_URL")
    fallback_model = _env("OPENAI_FALLBACK_MODEL")

    return OpenAIClientConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout_s=timeout_s,
        max_retries=max_retries,
        qps=qps,
        fallback_base_url=fallback_base_url,
        fallback_model=fallback_model,
    )


class OpenAIStyleClient:
    """OpenAI 风格 Chat Completions 客户端（带重试/限流/回退）。"""

    def __init__(self, cfg: OpenAIClientConfig) -> None:
        self.cfg = cfg
        self._limiter = RateLimiter(cfg.qps)
        self._session = requests.Session()

    def _headers(self, api_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self, base_url: str) -> str:
        # 兼容 base_url 是否带 /v1
        base = base_url.rstrip("/") + "/"
        return urljoin(base, "chat/completions")

    def _post(self, *, base_url: str, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._limiter.acquire()
        url = self._endpoint(base_url)
        resp = self._session.post(
            url,
            headers=self._headers(api_key),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=self.cfg.timeout_s,
        )
        if resp.status_code >= 400:
            raise APIError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        return resp.json()

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1200,
        response_format_json: bool = False,
        extra: Optional[dict[str, Any]] = None,
    ) -> str:
        """
        发起一次 chat completion 请求，返回 assistant 文本内容。
        """

        if not self.cfg.api_key or self.cfg.api_key == "your_api_key_here":
            raise APIError("缺少 OPENAI_API_KEY，无法进行在线调用（可使用离线模式生成测试文件）。")
        if not self.cfg.base_url:
            raise APIError("缺少 OPENAI_BASE_URL，无法进行在线调用。")
        if not self.cfg.model:
            raise APIError("缺少 OPENAI_MODEL，无法进行在线调用。")

        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format_json:
            # OpenAI / 部分聚合平台支持
            payload["response_format"] = {"type": "json_object"}
        if extra:
            payload.update(extra)

        # 指数退避重试：对 429/5xx/网络超时等进行重试
        last_err: Optional[Exception] = None
        base_urls = [self.cfg.base_url]
        models = [self.cfg.model]
        if self.cfg.fallback_base_url:
            base_urls.append(self.cfg.fallback_base_url)
        if self.cfg.fallback_model:
            models.append(self.cfg.fallback_model)

        for attempt in range(self.cfg.max_retries + 1):
            for base_url in base_urls:
                for model in models:
                    payload["model"] = model
                    try:
                        data = self._post(base_url=base_url, api_key=self.cfg.api_key, payload=payload)
                        # 兼容 OpenAI 返回结构
                        return data["choices"][0]["message"]["content"]
                    except Exception as e:  # noqa: BLE001（这里统一走重试逻辑）
                        last_err = e
                        # 继续尝试其他 fallback
                        continue

            # 所有 fallback 都失败后再退避重试
            if attempt >= self.cfg.max_retries:
                break
            # 指数退避 + 抖动
            sleep_s = min(30.0, (2.0**attempt) + random.random())
            time.sleep(sleep_s)

        raise APIError(f"API 调用失败（重试耗尽）：{last_err}")


def safe_json_loads(text: str) -> dict[str, Any]:
    """
    尝试从文本中解析 JSON 对象（尽量容错）。
    - 优先整体 json.loads
    - 失败则截取首个 { ... } 进行解析
    """

    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1])
    raise

