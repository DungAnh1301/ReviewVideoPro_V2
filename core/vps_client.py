"""Authenticated client for the Convitcon video-watch VPS service."""

from __future__ import annotations

import json
import re
import threading
import time
from urllib.parse import urlparse
from typing import Any, Callable

import requests

DEFAULT_SERVER_URL = "https://convitcon.cv"

_VIDEO_ID_RE = re.compile(r"(?:youtube(?:-nocookie)?\.com/(?:watch\?.*?v=|embed/|v/|shorts/)|youtu\.be/)([A-Za-z0-9_-]{11})")


def extract_youtube_video_id(value: str) -> str:
    raw = str(value or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", raw):
        return raw
    match = _VIDEO_ID_RE.search(raw)
    return match.group(1) if match else ""


def merge_v2_nicknames_into_note(existing_note: str, nicknames: list[str]) -> str:
    """Keep the web note and replace the Nick section managed by ReviewVideo V2."""
    base, marker, _managed = str(existing_note or "").partition("V2 Nick:")
    if marker:
        base = base.rstrip()
        if base.endswith("|"):
            base = base[:-1].rstrip()
    else:
        base = base.strip()

    clean_names: list[str] = []
    seen: set[str] = set()
    for value in nicknames:
        name = str(value or "").strip()
        key = name.casefold()
        if name and key not in seen:
            seen.add(key)
            clean_names.append(name)

    if not clean_names:
        return base[:255]

    separator = " | " if base else ""
    prefix = "V2 Nick: "
    available = 255 - len(base) - len(separator)
    if available <= len(prefix):
        return base[:255]

    selected: list[str] = []
    for name in clean_names:
        candidate = prefix + ", ".join([*selected, name])
        if len(candidate) > available:
            break
        selected.append(name)

    if not selected:
        return base[:255]

    managed = prefix + ", ".join(selected)
    omitted = len(clean_names) - len(selected)
    if omitted:
        overflow = f", +{omitted}"
        if len(managed) + len(overflow) <= available:
            managed += overflow
    return f"{base}{separator}{managed}"


class ConvitconVPSClient:
    """Small requests/SSE client with callbacks that the Qt window can bridge to signals."""

    def __init__(self, request_session: requests.Session | None = None):
        self.session = request_session or requests.Session()
        self.session.headers.update({"User-Agent": "ReviewVideoProV2/1.0 (Windows)"})
        self.base_url = DEFAULT_SERVER_URL
        self.username = ""
        self._password = ""
        self.last_ping_ms = 0

        self.on_status_change: Callable[[bool, str], None] | None = None
        self.on_channels_updated: Callable[[list[dict[str, Any]]], None] | None = None
        self.on_new_video: Callable[[dict[str, Any]], None] | None = None
        self.on_auth_expired: Callable[[str], None] | None = None
        self.on_log: Callable[[str], None] | None = None

        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._stream_session: requests.Session | None = None
        self._stream_lock = threading.Lock()
        self._seen_lock = threading.Lock()
        self._seen_video_ids: set[str] = set()
        self._auth_lock = threading.RLock()
        self._last_channel_record: dict[str, Any] | None = None

    def _emit(self, callback: Callable[..., None] | None, *args: Any) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            pass

    def _log(self, message: str) -> None:
        self._emit(self.on_log, message)

    def resolve_working_url(self, _raw_url: str = "") -> tuple[bool, str]:
        last_error: Exception | None = None
        probe_session = requests.Session()
        probe_session.headers.update(self.session.headers)
        try:
            candidate = DEFAULT_SERVER_URL
            for endpoint in ("/api/system_health", "/login"):
                try:
                    started = time.perf_counter()
                    response = probe_session.get(f"{candidate}{endpoint}", timeout=(2, 5))
                    if response.status_code < 500:
                        self.last_ping_ms = int((time.perf_counter() - started) * 1000)
                        self.base_url = candidate
                        return True, candidate
                except requests.RequestException as exc:
                    last_error = exc
                    break
        finally:
            probe_session.close()
        return False, f"Không kết nối được máy chủ {DEFAULT_SERVER_URL}: {last_error or 'không có phản hồi'}"

    def login(self, server_url: str, username: str, password: str) -> tuple[bool, str]:
        clean_user = str(username or "").strip()
        clean_password = str(password or "").strip()
        if not clean_user or not clean_password:
            return False, "Vui lòng nhập tài khoản và mật khẩu VPS."

        with self._auth_lock:
            self.session.cookies.clear()
            self._emit(self.on_status_change, False, "Đang kiểm tra máy chủ...")
            ok, resolved = self.resolve_working_url(server_url)
            if not ok:
                return False, resolved
            try:
                response = self.session.post(
                    f"{self.base_url}/api/pc/login",
                    json={"username": clean_user, "password": clean_password},
                    timeout=10,
                )
                data = response.json() if response.content else {}
            except (requests.RequestException, ValueError) as exc:
                return False, f"Lỗi đăng nhập VPS: {exc}"

            if response.status_code != 200:
                message = str(data.get("message") or data.get("error") or "Sai tài khoản hoặc mật khẩu VPS.")
                return False, message

            self.username = str(data.get("username") or clean_user)
            self._password = clean_password
            self._emit(self.on_status_change, True, f"Đã đăng nhập {self.username}")
            return True, f"Kết nối thành công với {resolved}"

    def _try_relogin(self) -> bool:
        with self._auth_lock:
            username, password, base_url = self.username, self._password, self.base_url
        if not username or not password:
            return False
        ok, _message = self.login(base_url, username, password)
        return ok

    def _authenticated_get(self, endpoint: str, timeout: float = 8) -> requests.Response | None:
        for attempt in range(2):
            try:
                response = self.session.get(f"{self.base_url}{endpoint}", timeout=timeout)
            except requests.RequestException as exc:
                self._log(f"Không gọi được {endpoint}: {exc}")
                return None
            if response.status_code != 401:
                return response
            if attempt == 0 and self._try_relogin():
                continue
            self._expire_auth()
            return None
        return None

    def _expire_auth(self) -> None:
        self._stop_event.set()
        self._emit(self.on_status_change, False, "Phiên đăng nhập hết hạn")
        self._emit(self.on_auth_expired, "Phiên VPS hết hạn. Hãy đăng nhập lại.")

    def fetch_my_channels(self) -> list[dict[str, Any]]:
        ok, channels, _message = self.fetch_my_channels_checked()
        return channels if ok else []

    def fetch_my_channels_checked(self) -> tuple[bool, list[dict[str, Any]], str]:
        return self._read_my_channels()

    def _read_my_channels(self) -> tuple[bool, list[dict[str, Any]], str]:
        response = self._authenticated_get("/api/pc/my_channels")
        if response is None or response.status_code != 200:
            if response is not None:
                self._log(f"Đồng bộ kênh thất bại (HTTP {response.status_code}).")
            return False, [], "Không đọc được danh sách kênh VPS."
        try:
            data = response.json()
        except ValueError:
            self._log("Máy chủ trả danh sách kênh không đúng định dạng JSON.")
            return False, [], "Máy chủ trả danh sách kênh không đúng định dạng."
        channels = data.get("channels") or []
        if not isinstance(channels, list):
            channels = []
        channels = [item for item in channels if isinstance(item, dict)]
        self._emit(self.on_channels_updated, channels)
        return True, channels, ""

    @staticmethod
    def _channel_identity(value: str) -> str:
        raw = str(value or "").strip()
        if not raw:
            return ""
        if raw.upper().startswith("UC") and re.fullmatch(r"UC[A-Za-z0-9_-]{10,}", raw):
            return "id:" + raw.lower()
        if raw.startswith("@"):
            return "handle:" + raw[1:].split("/", 1)[0].lower()
        parsed = urlparse(raw if raw.startswith(("http://", "https://")) else "https://youtube.com/" + raw.lstrip("/@"))
        path = parsed.path.strip("/")
        if path.lower().startswith("channel/"):
            channel_id = path.split("/", 1)[1].split("/", 1)[0]
            if channel_id:
                return "id:" + channel_id.lower()
        if path.startswith("@"):
            return "handle:" + path[1:].split("/", 1)[0].lower()
        for prefix in ("user/", "c/"):
            if path.lower().startswith(prefix):
                return "slug:" + path[len(prefix):].split("/", 1)[0].lower()
        if parsed.hostname and "youtube.com" not in parsed.hostname.lower() and "youtu.be" not in parsed.hostname.lower():
            return ""
        return "slug:" + path.split("/", 1)[0].lower() if path else ""

    @classmethod
    def _find_channel_record(
        cls, channels: list[dict[str, Any]], identity: str, name_hint: str = ""
    ) -> dict[str, Any] | None:
        if not identity:
            return None
        normalized_name = " ".join(str(name_hint or "").casefold().split())
        for channel in channels:
            candidates = [
                str(channel.get("channel_id") or ""),
                str(channel.get("channel_url") or channel.get("url") or ""),
                str(channel.get("channel_name") or ""),
            ]
            for candidate in candidates:
                candidate_identity = cls._channel_identity(candidate)
                if candidate_identity == identity:
                    return dict(channel)
                if identity.startswith("slug:") and candidate.strip().lower() == identity[5:]:
                    return dict(channel)
        if normalized_name:
            for channel in channels:
                remote_name = " ".join(str(channel.get("channel_name") or "").casefold().split())
                if remote_name == normalized_name:
                    return dict(channel)
        return None

    @classmethod
    def find_matching_channel(
        cls,
        channels: list[dict[str, Any]],
        url_or_handle: str,
        name_hint: str = "",
        *,
        allow_name_fallback: bool = True,
    ) -> dict[str, Any] | None:
        identity = cls._channel_identity(url_or_handle)
        fallback_name = name_hint if allow_name_fallback else ""
        return cls._find_channel_record(channels, identity, fallback_name)

    def add_channel(self, url_or_handle: str, note: str = "DeviceNoName") -> tuple[bool, str]:
        channel_url = str(url_or_handle or "").strip()
        if not channel_url:
            return False, "Nhập link hoặc @handle kênh YouTube."
        clean_note = str(note or "DeviceNoName").strip() or "DeviceNoName"
        payload = {"url": channel_url, "note": clean_note}
        for attempt in range(2):
            try:
                response = self.session.post(
                    f"{self.base_url}/api/pc/add_channel", json=payload, timeout=20
                )
            except requests.RequestException as exc:
                return False, f"Lỗi thêm kênh lên VPS: {exc}"
            if response.status_code == 401 and attempt == 0 and self._try_relogin():
                continue
            try:
                data = response.json()
            except ValueError:
                data = {}
            if response.status_code in (200, 201) and data.get("status") in ("success", "exists"):
                remote_channel = data.get("channel")
                self._last_channel_record = dict(remote_channel) if isinstance(remote_channel, dict) else None
                self.fetch_my_channels()
                return True, str(data.get("message") or "Kênh đã có trên VPS.")
            if response.status_code == 401:
                self._expire_auth()
            return False, str(data.get("message") or f"Máy chủ từ chối thêm kênh (HTTP {response.status_code}).")
        return False, "Không thêm được kênh lên VPS."

    def update_channel_note(
        self, row_id: int, channel_id: str, note: str
    ) -> tuple[bool, str]:
        clean_channel_id = str(channel_id or "").strip()
        if not int(row_id or 0) and not clean_channel_id:
            return False, "Thiếu ID bản ghi hoặc Channel ID để cập nhật Note."
        payload = {
            "id": int(row_id or 0),
            "channel_id": clean_channel_id,
            "note": str(note or "").strip()[:255],
        }
        for attempt in range(2):
            try:
                response = self.session.post(
                    f"{self.base_url}/api/pc/update_note", json=payload, timeout=8
                )
            except requests.RequestException as exc:
                return False, f"Lỗi cập nhật Note VPS: {exc}"
            try:
                data = response.json() if response.content else {}
            except ValueError:
                data = {}
            if response.status_code == 200 and data.get("status") == "success":
                self.fetch_my_channels()
                return True, "Đã đồng bộ Note Nick lên VPS."
            if response.status_code == 401 and attempt == 0 and self._try_relogin():
                continue
            if response.status_code == 401:
                self._expire_auth()
            return False, str(
                data.get("message")
                or f"Máy chủ từ chối cập nhật Note (HTTP {response.status_code})."
            )
        return False, "Không cập nhật được Note VPS."

    def ensure_channel(
        self, url_or_handle: str, note: str = "DeviceNoName"
    ) -> tuple[bool, dict[str, Any] | None, str]:
        if not self._channel_identity(url_or_handle):
            return False, None, "Không nhận diện được kênh YouTube từ link đã nhập."

        ok, channels, message = self._read_my_channels()
        if not ok:
            return False, None, message
        existing = self.find_matching_channel(channels, url_or_handle, note)
        if existing is not None:
            return True, existing, "Kênh đã có trên VPS."

        self._last_channel_record = None
        added, add_message = self.add_channel(url_or_handle, note)
        if not added:
            return False, None, add_message
        if self._last_channel_record is not None:
            return True, dict(self._last_channel_record), add_message
        refreshed_ok, refreshed, refresh_message = self._read_my_channels()
        if refreshed_ok:
            existing = self.find_matching_channel(refreshed, url_or_handle, note)
            if existing is not None:
                return True, existing, add_message
        return False, None, refresh_message or "Kênh đã thêm nhưng chưa đọc lại được bản ghi VPS."

    def start_watching(self) -> None:
        self.stop_watching()
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._watch_loop, name="ReviewVideoV2-VPS-SSE", daemon=True
        )
        self._worker_thread.start()

    def stop_watching(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        with self._stream_lock:
            stream_session = self._stream_session
        if stream_session is not None:
            stream_session.close()
        worker = self._worker_thread
        if worker and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=max(0.0, timeout))
        if worker is None or not worker.is_alive():
            self._worker_thread = None

    def close(self) -> None:
        self.stop_watching()
        self.session.close()
        self._password = ""

    def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._stream_once()
            except requests.RequestException as exc:
                if not self._stop_event.is_set():
                    self._log(f"Mất kết nối SSE ({exc}), đang nối lại.")
            except Exception as exc:
                if not self._stop_event.is_set():
                    self._log(f"Lỗi luồng SSE ({exc}), đang nối lại.")
            if not self._stop_event.is_set():
                self._emit(self.on_status_change, False, "Đang nối lại VPS...")
                self._stop_event.wait(2.0)

    def _stream_once(self) -> None:
        stream_session = requests.Session()
        stream_session.headers.update(self.session.headers)
        stream_session.cookies.update(self.session.cookies)
        with self._stream_lock:
            self._stream_session = stream_session
        try:
            with stream_session.get(
                f"{self.base_url}/api/pc/stream", stream=True, timeout=(6, 40)
            ) as response:
                if response.status_code == 401:
                    if not self._try_relogin():
                        self._expire_auth()
                    return
                if response.status_code != 200:
                    raise requests.HTTPError(f"HTTP {response.status_code}")

                self._emit(self.on_status_change, True, f"Đang canh real-time ({self.last_ping_ms} ms)")
                event_name = "message"
                data_lines: list[str] = []
                for raw_line in response.iter_lines(chunk_size=256, decode_unicode=True):
                    if self._stop_event.is_set():
                        return
                    if raw_line is None:
                        continue
                    line = raw_line.strip("\r")
                    if not line:
                        if data_lines:
                            self._dispatch_event(event_name, "\n".join(data_lines))
                        event_name = "message"
                        data_lines.clear()
                    elif line.startswith("event:"):
                        event_name = line.partition(":")[2].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line.partition(":")[2].lstrip())
        finally:
            stream_session.close()
            with self._stream_lock:
                if self._stream_session is stream_session:
                    self._stream_session = None

    def _dispatch_event(self, event_name: str, raw_data: str) -> None:
        try:
            payload = json.loads(raw_data)
        except (TypeError, ValueError):
            self._log(f"Bỏ qua SSE {event_name}: JSON lỗi.")
            return
        if not isinstance(payload, dict):
            return

        if event_name == "connected":
            self.fetch_my_channels()
        elif event_name == "channels_updated":
            channels = payload.get("channels")
            if isinstance(channels, list):
                self._emit(self.on_channels_updated, [item for item in channels if isinstance(item, dict)])
            else:
                self.fetch_my_channels()
        elif event_name == "video_ready":
            video_id = extract_youtube_video_id(str(payload.get("url") or payload.get("video_id") or ""))
            if not video_id:
                return
            with self._seen_lock:
                if video_id in self._seen_video_ids:
                    return
                self._seen_video_ids.add(video_id)
            payload.setdefault("video_id", video_id)
            self._emit(self.on_new_video, dict(payload))
