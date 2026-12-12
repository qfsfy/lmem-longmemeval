"""Model discovery independent of installed models or machine configuration."""

from __future__ import annotations

import json
import http.client
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from lmem.network import (LoopbackProxyHandler, normalize_base_url, protocol_headers,
                          redact_detail)

_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_PAGES = 10


def resolve_api_key(api_key: str | None) -> tuple[str, str]:
    """Resolve only the explicitly supplied value, never a provider heuristic."""
    value = (api_key or "").strip()
    if value.startswith("ENV:"):
        variable = value[4:].strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable):
            return "", "API Key 环境变量名无效，请使用 ENV:变量名"
        value = os.environ.get(variable, "").strip()
        if not value:
            return "", f"环境变量 {variable} 为空，请填写密钥或移除该引用"
    if any(ord(c) < 32 or ord(c) > 126 for c in value):
        return "", "API Key 含无效字符"
    return value, ""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a user's credentials to a redirect target.
        return None


def _request_json(url: str, headers: dict, timeout: float) -> dict | list:
    request = urllib.request.Request(url, headers=headers, method="GET")
    opener = urllib.request.build_opener(LoopbackProxyHandler(), _NoRedirect())
    with opener.open(request, timeout=timeout) as response:
        raw = response.read(_MAX_RESPONSE_BYTES + 1)
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise ValueError("模型列表响应过大")
    return json.loads(raw.decode("utf-8-sig"))


def _error_detail(exc: urllib.error.HTTPError, key: str) -> str:
    try:
        raw = exc.read(8192).decode("utf-8", "replace")
        try:
            payload = json.loads(raw)
            error = payload.get("error", payload) if isinstance(payload, dict) else payload
            if isinstance(error, dict):
                raw = error.get("message") or error.get("detail") or str(error)
        except ValueError:
            pass
        return redact_detail(raw, key)
    except Exception:
        return f"HTTP {exc.code}"


def _model_ids(payload, protocol: str) -> list[str]:
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        entries = payload.get("data", payload.get("models"))
    else:
        entries = None
    if not isinstance(entries, list):
        raise ValueError("响应中未找到 data 或 models 列表")
    result = []
    for item in entries:
        value = item if isinstance(item, str) else (
            item.get("id") or item.get("name") or item.get("model")
            if isinstance(item, dict) else None)
        if isinstance(value, str):
            value = value.strip()
            if protocol == "gemini":
                value = value.removeprefix("models/")
            if value:
                result.append(value)
    if entries and not result:
        raise ValueError("模型列表中没有有效的模型 ID")
    return result


def discover_models(protocol: str, base_url: str, api_key: str | None = None,
                    timeout: float = 12.0) -> dict:
    """Query a model catalog without requiring a known model name.

    Returns ``ok/models/status/message/detail/http_code/endpoint/partial``.
    ``partial`` identifies a usable but incomplete paginated list. Error states
    retain actionable diagnostics, and an unsupported catalog never blocks
    manually entering a model name. No text generation request is made.
    """
    result = {"ok": False, "models": [], "status": "invalid_config", "message": "",
              "detail": "", "http_code": None, "endpoint": "", "partial": False}
    protocol = (protocol or "openai").strip().lower()
    if protocol == "mock":
        return result | {"status": "unsupported", "message": "离线模式无需查询模型"}
    if protocol not in {"openai", "openai_responses", "anthropic", "gemini", "ollama"}:
        return result | {"message": "不支持的模型查询协议"}
    if not (base_url or "").strip():
        return result | {"message": "请先填写 Base URL，模型名可以留空"}
    try:
        base = normalize_base_url(protocol, base_url)
        budget = max(0.1, min(float(timeout), 30.0))
    except (ValueError, TypeError) as exc:
        return result | {"message": str(exc)}
    key, key_error = resolve_api_key(api_key)
    if key_error:
        return result | {"status": "not_configured", "message": key_error}
    headers = {"Accept": "application/json", **protocol_headers(protocol, key)}
    parsed = urllib.parse.urlsplit(base)
    if protocol == "anthropic":
        endpoints = [base + "/v1/models"]
    elif protocol == "ollama":
        endpoints = [base + "/tags"]
    else:
        endpoints = [base + "/models"]
        # Chat Completions and Responses share the same catalog on compatible
        # servers. Never strip a configured gateway prefix when trying alternatives.
        if protocol in {"openai", "openai_responses"} and parsed.path == "/v1":
            origin = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
            endpoints.extend([origin + "/models", origin + "/api/tags"])
    deadline = time.monotonic() + budget
    collected: set[str] = set()
    failure = result
    for endpoint in endpoints:
        url = endpoint
        cursors = set()
        for page in range(_MAX_PAGES):
            current = result | {"endpoint": endpoint}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                failure = current | {"status": "network_error", "message": "模型查询超时，请检查服务地址或稍后重试"}
                break
            try:
                payload = _request_json(url, headers, remaining)
                collected.update(_model_ids(payload, protocol))
                if protocol == "gemini" and isinstance(payload, dict):
                    cursor = payload.get("nextPageToken")
                    has_more = cursor is not None and cursor != ""
                    page_params = {"pageToken": cursor}
                else:
                    has_more = isinstance(payload, dict) and payload.get("has_more") is True
                    cursor = payload.get("last_id") if has_more else None
                    page_params = {"after_id": cursor, "limit": 100}
                if not has_more:
                    if not collected:
                        return current | {"status": "empty", "http_code": 200,
                                          "message": "服务返回了空模型列表；请检查账户权限或先在服务端加载模型，也可手动输入"}
                    return current | {"ok": True, "status": "ok", "http_code": 200,
                                      "models": sorted(collected),
                                      "message": f"查到 {len(collected)} 个模型，请选择或手动输入模型名"}
                if not isinstance(cursor, str) or not cursor or cursor in cursors:
                    failure = current | {"status": "invalid_response", "message": "分页响应缺少有效的下一页标识"}
                    break
                cursors.add(cursor)
                url = endpoint + "?" + urllib.parse.urlencode(page_params)
                if page == _MAX_PAGES - 1:
                    failure = current | {"status": "invalid_response", "message": "模型列表页数超过查询上限"}
            except urllib.error.HTTPError as exc:
                with exc:
                    detail = _error_detail(exc, key)
                status, message = {
                    401: ("auth_error", "密钥无效或未填写，请检查后重试"),
                    403: ("auth_error", "当前密钥无权查询模型，请检查账户权限"),
                    402: ("insufficient_balance", "账户余额不足，无法查询模型"),
                    429: ("rate_limited", "模型查询被限流，请稍后重试"),
                    404: ("unsupported", "该服务不提供此模型列表接口，可直接填写模型名"),
                    405: ("unsupported", "该服务不支持模型列表查询，可直接填写模型名"),
                    501: ("unsupported", "该服务未实现模型列表查询，可直接填写模型名"),
                    400: ("invalid_config", "服务拒绝模型查询，请检查 Base URL 与接口协议"),
                }.get(exc.code, ("server_error", "模型服务返回错误，请检查地址或稍后重试"))
                failure = current | {"status": status, "message": message, "detail": detail,
                                     "http_code": exc.code}
                if status != "unsupported" or collected:
                    break
                # Only a missing/unsupported endpoint warrants trying another
                # conventional catalog path; auth and network failures do not.
                break
            except (ValueError, UnicodeError) as exc:
                failure = current | {"status": "invalid_response", "message": "服务返回的模型列表格式无效",
                                     "detail": redact_detail(str(exc), key)}
                break
            except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
                failure = current | {"status": "network_error", "message": "无法连接模型列表接口，请检查地址、网络或服务状态",
                                     "detail": redact_detail(str(exc), key)}
                break
        if collected:
            return failure | {"ok": True, "status": "ok", "models": sorted(collected), "partial": True,
                              "message": f"查到 {len(collected)} 个模型，后续分页未完成：{failure['message']}"}
        if failure["status"] != "unsupported":
            return failure
    return failure
