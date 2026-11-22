"""HKGAI 或 DeepSeek 对话。测试可以换成假的 complete。"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_override: Callable[[list[dict[str, str]]], str] | None = None


class LLMError(Exception):
    pass


def set_complete(func: Callable[[list[dict[str, str]]], str] | None) -> None:
    global _override
    _override = func


def load_env() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_PROVIDERS = {
    "hkgai": {
        "key": "HKGAI_API_KEY",
        "base": "HKGAI_BASE_URL",
        "model": "HKGAI_MODEL",
        "default_base": "https://api1.hkgai.net/v1",
        "default_model": "t2_hkgai-v3_fp8_1m_e7",
        "label": "HKGAI",
    },
    "deepseek": {
        "key": "DEEPSEEK_API_KEY",
        "base": "DEEPSEEK_BASE_URL",
        "model": "DEEPSEEK_MODEL",
        "default_base": "https://api.deepseek.com",
        "default_model": "deepseek-chat",
        "label": "DeepSeek",
    },
}


def _active() -> tuple[str, str, str, str]:
    load_env()
    hkgai_key = os.environ.get("HKGAI_API_KEY", "").strip()
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if hkgai_key and deepseek_key:
        raise LLMError("Comment out one API. Leave either HKGAI_API_KEY or DEEPSEEK_API_KEY")
    if hkgai_key:
        provider = _PROVIDERS["hkgai"]
        api_key = hkgai_key
    elif deepseek_key:
        provider = _PROVIDERS["deepseek"]
        api_key = deepseek_key
    else:
        raise LLMError("HKGAI_API_KEY or DEEPSEEK_API_KEY is missing")
    base = os.environ.get(provider["base"], provider["default_base"]).strip().rstrip("/")
    model = os.environ.get(provider["model"], provider["default_model"]).strip()
    return provider["label"], api_key, base, model


def _piece(payload: dict) -> str:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    choice = choices[0]
    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    text = delta.get("content")
    if text is None:
        text = message.get("content")
    return text if isinstance(text, str) else ""


def _read_stream(response, stop: Callable[[], bool] | None) -> Iterator[str]:
    pending = bytearray()
    saw_data = False
    for raw in response:
        if stop is not None and stop():
            return
        pending.extend(raw)
        while b"\n" in pending:
            line, _, pending = pending.partition(b"\n")
            text = line.decode("utf-8", errors="replace").strip()
            if not text or text.startswith(":"):
                continue
            if not text.startswith("data:"):
                continue
            saw_data = True
            data = text[5:].strip()
            if data == "[DONE]":
                return
            try:
                piece = _piece(json.loads(data))
            except json.JSONDecodeError:
                continue
            if piece:
                yield piece
    if saw_data or not pending.strip():
        return
    try:
        piece = _piece(json.loads(pending.decode("utf-8")))
    except json.JSONDecodeError:
        return
    if piece:
        yield piece


def iter_content(
    messages: list[dict[str, str]],
    stop: Callable[[], bool] | None = None,
    *, json_response: bool = False,
) -> Iterator[str]:
    """按模型生成顺序交出文本。测试里的假 complete 一次交完整段。"""
    if _override is not None:
        text = _override(messages)
        if text:
            yield text
        return
    label, api_key, base, model = _active()
    params = {"model": model, "messages": messages, "temperature": 0.3, "stream": True}
    if json_response and label == "DeepSeek" and urllib.parse.urlsplit(base).hostname == "api.deepseek.com":
        params.update(response_format={"type": "json_object"}, max_tokens=12000)
    payload = json.dumps(params, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            yield from _read_stream(response, stop)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise LLMError(f"{label} request failed: {exc.code} {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Could not reach {label}: {exc.reason}") from exc


def complete(messages: list[dict[str, str]]) -> str:
    if _override is not None:
        return _override(messages)
    content = "".join(iter_content(messages))
    if not content:
        raise LLMError("The model returned empty content")
    return content
