"""Minimal stdlib OpenAI-compatible HTTP client for Munin Distiller & Decision nodes."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from munin.config import LLMEndpointConfig

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class LLMClientError(RuntimeError):
    """Raised when an LLM endpoint request fails or returns unparseable JSON."""


def _chat_completions_url(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def _systemone_url(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/systemone"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/systemone"
    return f"{clean}/v1/systemone"


def _extract_json_payload(raw_text: str) -> object:
    """Parse JSON from raw content, tolerating markdown ```json fences or surrounding prose."""
    text = raw_text.strip()
    if not text:
        raise LLMClientError("Empty LLM response content")

    # 1. Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Fenced code block
    fence_match = _FENCE_RE.search(text)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3. Outermost JSON array or object
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass

    raise LLMClientError(f"Could not parse JSON from LLM response: {text[:200]!r}")


def chat_json(
    endpoint: LLMEndpointConfig,
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int | None = None,
) -> object:
    """Call an OpenAI-compatible `/v1/chat/completions` endpoint and parse JSON output."""
    if not endpoint.enabled:
        raise LLMClientError("Attempted to call a disabled LLM endpoint")

    url = _chat_completions_url(endpoint.base_url)
    if not url.startswith(("http://", "https://")):
        raise LLMClientError(f"Unsupported LLM URL scheme: {url!r}")
    payload = {
        "model": endpoint.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": endpoint.temperature,
        "max_tokens": max_tokens if max_tokens is not None else endpoint.max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    api_key = endpoint.resolve_api_key()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(  # noqa: S310 - scheme verified http/https above
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=endpoint.timeout_seconds) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise LLMClientError(f"LLM request to {url} failed: {exc}") from exc

    try:
        content = str(body["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMClientError(f"Unexpected LLM response shape: {body!r}") from exc

    return _extract_json_payload(content)


def chat_text(
    endpoint: LLMEndpointConfig,
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int | None = None,
) -> str:
    """Call an OpenAI-compatible `/v1/chat/completions` endpoint and return raw text."""
    if not endpoint.enabled:
        raise LLMClientError("Attempted to call a disabled LLM endpoint")

    url = _chat_completions_url(endpoint.base_url)
    if not url.startswith(("http://", "https://")):
        raise LLMClientError(f"Unsupported LLM URL scheme: {url!r}")
    payload = {
        "model": endpoint.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": endpoint.temperature,
        "max_tokens": max_tokens if max_tokens is not None else endpoint.max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    api_key = endpoint.resolve_api_key()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(  # noqa: S310 - scheme verified http/https above
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=endpoint.timeout_seconds) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise LLMClientError(f"LLM request to {url} failed: {exc}") from exc

    try:
        return str(body["choices"][0]["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMClientError(f"Unexpected LLM response shape: {body!r}") from exc


def systemone_choice(
    endpoint: LLMEndpointConfig,
    *,
    state: str,
    criteria: dict[str, str],
    question_key: str = "op",
) -> tuple[str, float]:
    """Call a typed `/v1/systemone` decision model (e.g. decision-31b) with zero text gen."""
    if not endpoint.enabled:
        raise LLMClientError("Attempted to call a disabled systemone endpoint")

    url = _systemone_url(endpoint.base_url)
    if not url.startswith(("http://", "https://")):
        raise LLMClientError(f"Unsupported systemone URL scheme: {url!r}")
    payload = {
        "model": endpoint.model,
        "state": state,
        "questions": {
            question_key: {
                "type": "choice",
                "criteria": criteria,
            }
        },
    }
    headers = {"Content-Type": "application/json"}
    api_key = endpoint.resolve_api_key()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(  # noqa: S310 - scheme verified http/https above
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=endpoint.timeout_seconds) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise LLMClientError(f"SystemOne request to {url} failed: {exc}") from exc

    try:
        ans = body["answers"][question_key]
        choice = str(ans["choice"]).strip()
        confidence = float(ans.get("confidence", 1.0))
    except (KeyError, TypeError, ValueError) as exc:
        raise LLMClientError(f"Unexpected SystemOne response shape: {body!r}") from exc
    return choice, confidence
