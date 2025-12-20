"""
异常定义（步骤 2 交付）

目的：
- 为后续数据加载、图片归档、并发生成、格式校验提供统一异常类型；
- 明确哪些错误可重试、哪些应直接失败；
- 便于日志与失败回放。
"""

from __future__ import annotations


class WorkflowError(Exception):
    """工作流通用异常基类。"""


class ConfigurationError(WorkflowError):
    """配置错误（例如 .env 缺失/配置项非法）。"""


class DataAdapterError(WorkflowError):
    """数据集适配器错误（下载/解析/字段缺失等）。"""


class ImageArchiveError(WorkflowError):
    """图片归档错误（下载失败/写入失败/格式不支持等）。"""


class ValidationError(WorkflowError):
    """数据格式校验错误（schema 不合规、<image> 不对齐等）。"""


class APIClientError(WorkflowError):
    """API 客户端错误（非重试类）。"""


class RetryableAPIError(APIClientError):
    """可重试的 API 错误（429、5xx、网络超时等）。"""

