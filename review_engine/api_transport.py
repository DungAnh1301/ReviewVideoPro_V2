"""HTTP for one explicit API Sheet row. Provider selection belongs to the router."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

import requests

from core import cancel_manager


_CHAT, _RESPONSES, _MESSAGES = "/chat/completions", "/responses", "/messages"
_ENDPOINTS = (_CHAT, _RESPONSES, _MESSAGES)
_Images = str | Path | Iterable[str | Path] | None


def _prefers_responses(provider: str, model: str) -> bool:
    low = model.lower()
    if provider == "xingchi":
        return True
    if provider == "agentrouter":
        return "deepseek" not in low
    # GPT-6 relays (a6api gpt-6.2-sol) support vision reliably on the Responses
    # streaming endpoint, while their chat/completions image route hangs/fails.
    return provider == "custom" and low.startswith("gpt-6")


def _endpoints(url: str, provider: str, model: str) -> list[tuple[str, str]]:
    base = url.strip().rstrip("/")
    parsed = urlsplit(base)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or "\\" in base or any(c.isspace() for c in base)):
        raise RuntimeError("Web URL cần dùng HTTPS và không chứa thông tin đăng nhập hoặc query.")
    for endpoint in _ENDPOINTS:
        if parsed.path.lower().endswith(endpoint):
            return [(base, endpoint)]  # The exact URL is authoritative, even on a known host.

    if not parsed.path or parsed.path.lower().endswith("/anthropic"):
        base += "/v1"
    if parsed.hostname == "api.anthropic.com" or base.lower().endswith("/anthropic/v1"):
        first = _MESSAGES
    elif _prefers_responses(provider, model):
        first = _RESPONSES
    else:
        first = _CHAT
    return [(base + first, first)] + [(base + ep, ep) for ep in _ENDPOINTS if ep != first]


def _unsupported_endpoint(response: requests.Response) -> bool:
    # Retry another protocol on this base URL only for a missing route. In particular,
    # an unknown model, bad key, rate limit or server failure must go back to the router.
    if response.status_code not in (400, 404, 405, 422):
        return False
    detail = response.text[:1024].lower()
    if any(token in detail for token in (
        "unsupported endpoint", "unknown endpoint", "unsupported_endpoint",
        "api_route_not_found", "invalid url",
    )):
        return True
    return response.status_code in (404, 405) and "model" not in detail


def _use_entry_headers(request: requests.PreparedRequest) -> requests.PreparedRequest:
    # An explicit auth hook prevents requests from replacing the selected key via netrc.
    return request


def fetch_api_models(url: str, key: str, timeout: float = 15) -> list[str]:
    """List models using the same host and credentials as inference, without a prompt."""
    from core.api_pool import normalize_api_pool_entry

    entry = normalize_api_pool_entry({"name": "Danh sách", "api": key, "url": url, "model": "_"})
    endpoint, suffix = _endpoints(entry["url"], entry["provider"], "")[0]
    base = endpoint[:-len(suffix)]
    target = base if base.lower().endswith("/models") else base + "/models"
    headers, _ = _request(suffix, entry["provider"], "", entry["api"], "", "", [], "low")
    try:
        with requests.get(target, headers=headers, auth=_use_entry_headers, timeout=(5, timeout),
                          allow_redirects=False) as response:
            if response.status_code != 200:
                raise RuntimeError(f"Không lấy được model (HTTP {response.status_code}). Có thể nhập tay.")
            data = response.json()
    except (requests.RequestException, ValueError):
        raise RuntimeError("Không đọc được danh sách model của web. Có thể nhập tay.") from None
    if isinstance(data, dict):
        data = data.get("data") or data.get("models")
    names = {}
    for item in data if isinstance(data, list) else []:
        name = item.get("id") or item.get("name") if isinstance(item, dict) else item
        if not isinstance(name, str) or not name.strip() or any(c in name for c in ",;\r\n"):
            continue
        try:
            name = normalize_api_pool_entry({**entry, "model": name})["model"]
        except ValueError:
            continue
        names[name] = None
    if not names:
        raise RuntimeError("Web không trả về danh sách model. Hãy nhập tên model bằng tay.")
    return list(names)


def _image_uri(image: str | Path, width: int) -> str:
    if str(image).startswith("data:image/") and ";base64," in str(image):
        return str(image)
    from PIL import Image

    with Image.open(image) as im:
        if im.width <= width or not width:
            mime = Image.MIME.get(im.format)
            if mime in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
                return f"data:{mime};base64," + base64.b64encode(Path(image).read_bytes()).decode("ascii")
        else:
            im = im.resize((width, max(1, round(im.height * width / im.width))), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=78)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _vision_input(images: _Images, provider: str, max_quality: bool) -> tuple[list[str], str]:
    if not images:
        return [], ""
    timeline = ""
    if isinstance(images, (str, Path)) and not str(images).startswith("data:") and Path(images).is_dir():
        directory = Path(images)
        files = sorted(directory.glob("shot_sheet_*.jpg"))
        timeline_file = directory / "shot_timeline.txt"
        if timeline_file.is_file():
            timeline = timeline_file.read_text(encoding="utf-8", errors="replace")[:24000]
    else:
        files = [images] if isinstance(images, (str, Path)) else list(images)
    # Preserve the existing relay limits and sample across the whole video.
    limit = 6 if provider == "xingchi" else 8
    if len(files) > limit:
        files = [files[round(i * (len(files) - 1) / (limit - 1))] for i in range(limit)]
    width = 960 if len(files) >= 4 else (0 if max_quality else 1280)
    return [_image_uri(f, width) for f in files], timeline


def _request(endpoint: str, provider: str, model: str, key: str, system: str,
             text: str, images: list[str], tier: str) -> tuple[dict, dict]:
    headers = {"Content-Type": "application/json"}
    payload: dict[str, Any] = {"model": model}
    if endpoint == _MESSAGES:
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        parts = []
        for uri in images:
            mime, data = uri[5:].split(";base64,", 1)
            parts.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
        parts.append({"type": "text", "text": text})
        payload.update(max_tokens=4096, messages=[{"role": "user", "content": parts}])
        if system:
            payload["system"] = system
        return headers, payload

    headers["Authorization"] = f"Bearer {key}"
    if provider in ("agentrouter", "xingchi"):
        headers["User-Agent"] = "codex_cli_rs/0.174.0"
    if endpoint == _RESPONSES:
        parts = [{"type": "input_image", "image_url": uri} for uri in images]
        parts.append({"type": "input_text", "text": text})
        payload["input"] = [{"role": "user", "content": parts}]
        if system:
            payload["instructions"] = system
        payload.setdefault("instructions", "Follow the user's instructions.")
        if provider in ("agentrouter", "xingchi") or (
            provider == "custom" and model.lower().startswith("gpt-6")
        ):
            effort = "medium" if tier in ("high", "max") else "low"
            payload["reasoning"] = {"effort": "high" if tier == "max" and provider == "agentrouter" else effort}
        if provider == "xingchi":
            payload.update(store=False, stream=True)
        elif provider == "custom":
            payload.setdefault("store", False)
            payload.setdefault("stream", True)
    else:
        messages = [{"role": "system", "content": system}] if system else []
        parts = [{"type": "image_url", "image_url": {"url": uri}} for uri in images]
        parts.append({"type": "text", "text": text})
        messages.append({"role": "user", "content": parts if images else text})
        payload["messages"] = messages
    return headers, payload


def _output(data: dict) -> str:
    if data.get("error") or data.get("status") in ("failed", "incomplete", "cancelled"):
        raise RuntimeError("API báo lỗi hoặc phản hồi chưa hoàn tất.")
    if data.get("choices"):
        content = data["choices"][0]["message"]["content"]
    elif data.get("output_text"):
        content = data["output_text"]
    elif data.get("output"):
        content = [part for item in data["output"] for part in item.get("content", [])]
    else:
        content = data.get("content") or []
    if isinstance(content, str):
        return content.strip()
    return "\n".join(p["text"] for p in content if p.get("type") in ("text", "output_text")).strip()


def _stream_output(response: requests.Response, *, probe: bool) -> str:
    chunks = []
    full = ""
    for line in response.iter_lines():
        if not probe:
            cancel_manager.check_cancelled()
        if not line.startswith(b"data:"):
            continue
        raw = line[5:].strip()
        if raw == b"[DONE]":
            break
        if not raw:
            continue
        event = json.loads(raw)
        kind = event.get("type")
        if event.get("error") or kind in ("error", "response.failed", "response.incomplete"):
            raise RuntimeError("API báo lỗi khi đang nhận dữ liệu.")
        if kind == "response.output_text.delta":
            chunks.append(event["delta"])
        elif kind == "response.output_text.done":
            full = event["text"]
        elif kind == "response.completed":
            full = _output(event.get("response") or {}) or full
            break
        elif event.get("choices"):
            chunks.append(event["choices"][0].get("delta", {}).get("content") or "")
    else:
        if not full:
            raise RuntimeError("API ngắt kết nối trước khi trả lời xong.")
    return (full or "".join(chunks)).strip()


def call_api_entry(entry: dict[str, Any], prompt: str, images: _Images = None, timeout: float = 120,
                   *, system_prompt: str = "", prefer_tier: str = "low", max_quality: bool = False,
                   _probe: bool = False) -> str:
    """Call exactly the selected URL/key/model. Never include server bodies or keys in errors."""
    url, key, model, provider = (str(entry.get(k) or "").strip() for k in ("url", "api", "model", "provider"))
    if not url or not key or not model:
        raise RuntimeError("Thiếu Web URL, API Key hoặc Model.")
    if any(c in model for c in ",;\r\n"):
        raise RuntimeError("Mỗi lần gọi API chỉ dùng một model.")
    try:
        endpoints = _endpoints(url, provider, model)
        image_uris, timeline = _vision_input(images, provider, max_quality)
        if timeline:
            prompt = f"SHOT TIMELINE & DIALOGUE:\n{timeline}\n\n{prompt}"
        for index, (target, endpoint) in enumerate(endpoints):
            if not _probe:
                cancel_manager.check_cancelled()
            headers, payload = _request(endpoint, provider, model, key, system_prompt, prompt, image_uris, prefer_tier)
            stream = payload.get("stream", False)
            with requests.post(target, headers=headers, auth=_use_entry_headers, json=payload,
                               timeout=(min(15, timeout), timeout), stream=stream, allow_redirects=False) as response:
                if not 200 <= response.status_code < 300:
                    if index + 1 < len(endpoints) and _unsupported_endpoint(response):
                        continue
                    raise RuntimeError(f"API trả về HTTP {response.status_code} ({endpoint}).")
                mime = response.headers.get("Content-Type", "").lower()
                if "event-stream" in mime or (stream and "json" not in mime):
                    text = _stream_output(response, probe=_probe)
                else:
                    text = _output(response.json())
                if text:
                    return text
                raise RuntimeError("API trả về nội dung rỗng.")
    except InterruptedError:
        raise
    except requests.Timeout:
        raise RuntimeError("Hết thời gian chờ API.") from None
    except requests.RequestException:
        raise RuntimeError("Không kết nối được API hoặc phản hồi không hợp lệ.") from None
    except OSError:
        raise RuntimeError("Không đọc được ảnh hoặc timeline.") from None
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        raise RuntimeError("Web URL hoặc định dạng phản hồi API không hợp lệ.") from None
    raise RuntimeError("Không có endpoint API phù hợp.")


def test_api_entry(entry: dict[str, Any]) -> str:
    """Manual GUI test is independent of a previous job's cancellation flag."""
    call_api_entry(entry, "Reply with only OK.", timeout=30, _probe=True)
    return "OK"
