"""Authenticated client for the Convitcon video-watch VPS service."""

from __future__ import annotations

import json
import re
import threading
import time
from itertools import count
from typing import Any, Callable
from urllib.parse import urlparse

import requests

DEFAULT_SERVER_URL = "https://convitcon.cv"
DEFAULT_CHANNEL_NOTE = "Dự bị"
_CHANNEL_RETRY_SECONDS = 30
_VIDEO_ID_RE = re.compile(r"(?:youtube(?:-nocookie)?\.com/(?:watch\?.*?v=|embed/|v/|shorts/)|youtu\.be/)([A-Za-z0-9_-]{11})")
_TRANSIENT_ERRORS = (
    requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError, ConnectionResetError,
)


def _network_error_text(exc: Exception) -> str:
    # requests can wrap a Windows reset in multiple nested urllib3 exceptions.
    message = str(exc)
    if "10054" in message:
        return "Kết nối bị ngắt (10054)"
    if isinstance(exc, requests.Timeout):
        return "Quá thời gian chờ máy chủ"
    return (message or type(exc).__name__)[:180]


def extract_youtube_video_id(value: str) -> str:
    raw = str(value or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", raw):
        return raw
    match = _VIDEO_ID_RE.search(raw)
    return match.group(1) if match else ""


def format_v2_nicknames(nicknames: list[str], limit: int = 255) -> str:
    """Fit complete, distinct nicknames in the web note, in assignment order."""
    clean_names: list[str] = []
    seen: set[str] = set()
    for value in nicknames:
        name = str(value or "").strip()
        key = name.casefold()
        if name and key not in seen:
            seen.add(key)
            clean_names.append(name)

    selected: list[str] = []
    for name in clean_names:
        if len(", ".join([*selected, name])) > limit:
            break
        selected.append(name)

    managed = ", ".join(selected)
    omitted = len(clean_names) - len(selected)
    if managed and omitted:
        overflow = f", +{omitted}"
        if len(managed) + len(overflow) <= limit:
            managed += overflow
    return managed


def merge_v2_nicknames_into_note(existing_note: str, nicknames: list[str], *, previous_nick_note: str = "") -> str:
    """Use plain nicknames for default notes, preserving any hand-written web label."""
    current = str(existing_note or "").strip()
    base = re.split(r"(?:^|\|\s*)V2 Nick:", current, maxsplit=1)[0].strip()
    if previous_nick_note and current == previous_nick_note:
        base = DEFAULT_CHANNEL_NOTE

    plain = format_v2_nicknames(nicknames)
    if not plain:
        return DEFAULT_CHANNEL_NOTE if base in ("", "DeviceNoName", DEFAULT_CHANNEL_NOTE) else base[:255]
    if base in ("", "DeviceNoName", DEFAULT_CHANNEL_NOTE, plain):
        return plain

    # A real label needs a delimiter so a future sync can retain it verbatim.
    prefix = f"{base} | V2 Nick: "
    suffix = format_v2_nicknames(nicknames, 255 - len(prefix))
    return prefix + suffix if suffix else base[:255]


class ConvitconVPSClient:
    """Small requests/SSE client with callbacks that the Qt window can bridge to signals."""

    def __init__(self, request_session: requests.Session | None = None):
        self.session = request_session or requests.Session()
        self.session.headers.update({"User-Agent": "ReviewVideoProV2/1.0 (Windows)"})
        self.base_url = DEFAULT_SERVER_URL
        self.username = ""
        self._password = ""
        self.login_rejected = False
        self.auth_expired = False
        self._auth_version = 0
        self._closed = False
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
        self.stream_since = 0
        self.stream_generation = 0
        self._reconnect_delay = 0
        self._channels_lock = threading.RLock()
        self._scan_event: threading.Event | None = None
        self._synced_event: threading.Event | None = None
        self._channel_requests = count(1)
        self._channels_revision = 0
        self._latest_channels: list[dict[str, Any]] = []
        self._seen_lock = threading.Lock()
        self._seen_video_ids: set[str] = set()
        self._auth_lock = threading.RLock()
        self._last_channel_record: dict[str, Any] | None = None

    def _emit(self, callback: Callable[..., None] | None, *args: Any) -> None:
        if self._closed or callback is None:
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
        reason = _network_error_text(last_error) if last_error else "không có phản hồi"
        return False, f"Không kết nối được máy chủ {DEFAULT_SERVER_URL}: {reason}"

    def login(self, server_url: str, username: str, password: str) -> tuple[bool, str]:
        clean_user = str(username or "").strip()
        clean_password = str(password or "").strip()
        with self._auth_lock:
            self.login_rejected = False
            if self._closed:
                return False, "Đã đóng kết nối VPS."
            if not clean_user or not clean_password:
                return False, "Vui lòng nhập tài khoản và mật khẩu VPS."
            self.session.cookies.clear()
            self._emit(self.on_status_change, False, "Đang kiểm tra máy chủ...")
            ok, resolved = self.resolve_working_url(server_url)
            if not ok:
                return False, resolved
            if self._closed:
                return False, "Đã đóng kết nối VPS."
            try:
                response = self.session.post(
                    f"{self.base_url}/api/pc/login",
                    json={"username": clean_user, "password": clean_password},
                    timeout=10,
                )
            except requests.RequestException as exc:
                return False, f"Lỗi đăng nhập VPS: {_network_error_text(exc)}"

            # Closing the GUI must not wait on a network call or let a late reply revive the login.
            with self._stream_lock:
                if self._closed:
                    self.session.cookies.clear()
                    return False, "Đã đóng kết nối VPS."
                if response.status_code == 401:
                    self.login_rejected = True
                    self._password = ""
                    return False, "Sai tài khoản hoặc mật khẩu VPS."
                if response.status_code != 200:
                    return False, f"Không đăng nhập được VPS (HTTP {response.status_code})."
                try:
                    data = response.json()
                except ValueError:
                    data = None
                if not isinstance(data, dict) or data.get("status") != "success":
                    return False, "Phản hồi đăng nhập VPS không hợp lệ."
                self.username = str(data.get("username") or clean_user)
                self._password = clean_password
                self.auth_expired = False
                self._auth_version += 1
            self._emit(self.on_status_change, True, f"Đã đăng nhập {self.username}")
            return True, f"Kết nối thành công với {resolved}"

    def _recover_auth(self, version: int, attempt: int, stop_event: threading.Event | None = None) -> bool:
        """Retry one request once, sharing a new session across simultaneous 401s."""
        with self._auth_lock:
            if self._closed or self.auth_expired or (stop_event and stop_event.is_set()):
                return False
            if version != self._auth_version:
                return attempt == 0
            if attempt == 0 and self.username and self._password and not self.login_rejected:
                ok, _ = self.login(self.base_url, self.username, self._password)
                if ok:
                    return True
            with self._stream_lock:
                if self._closed or (stop_event and stop_event.is_set()):
                    return False
                self.auth_expired = True
                self._stop_event.set()
            message = "Chưa thể khôi phục phiên VPS."
            if self.login_rejected:
                message = "Phiên VPS hết hạn. Hãy đăng nhập lại."
            self._emit(self.on_status_change, False, message)
            self._emit(self.on_auth_expired, message)
            return False

    def _authenticated_request(
        self, endpoint: str, *, payload: dict | None = None, timeout: float = 8,
        stop_event: threading.Event | None = None,
    ) -> requests.Response | None:
        url = f"{self.base_url}{endpoint}"
        # A lost POST response can mean the server has already added or updated a channel.
        retry_delays = (0.25, 0.5) if payload is None else ()
        network_retries = 0
        auth_attempt = 0
        while auth_attempt < 2:
            if self._closed or self.auth_expired or (stop_event and stop_event.is_set()):
                return None
            version = self._auth_version
            try:
                if payload is None:
                    response = self.session.get(url, timeout=timeout)
                else:
                    response = self.session.post(url, json=payload, timeout=timeout)
            except (requests.RequestException, ConnectionResetError) as exc:
                if self._closed or (stop_event and stop_event.is_set()):
                    return None
                transient = isinstance(exc, _TRANSIENT_ERRORS) and not isinstance(exc, requests.exceptions.SSLError)
                if not transient or network_retries >= len(retry_delays):
                    retry = f". Tự quét lại sau {_CHANNEL_RETRY_SECONDS} giây." if stop_event is not None else ""
                    self._log(f"Không gọi được {endpoint}: {_network_error_text(exc)}{retry}")
                    return None
                delay = retry_delays[network_retries]
                network_retries += 1
                if stop_event is None:
                    time.sleep(delay)
                elif stop_event.wait(delay):
                    return None
                continue
            if response.status_code != 401:
                return response
            if not self._recover_auth(version, auth_attempt, stop_event):
                return None
            auth_attempt += 1
        return None

    def fetch_my_channels(self) -> list[dict[str, Any]]:
        ok, channels, _message = self.fetch_my_channels_checked()
        return channels if ok else []

    def fetch_my_channels_checked(self) -> tuple[bool, list[dict[str, Any]], str]:
        return self._read_my_channels()

    def fetch_channel_schedules_checked(self) -> tuple[bool, dict[str, dict[str, Any]], str]:
        """Read upload forecasts using the current login and its normal recovery."""
        response = self._authenticated_request("/api/channel_schedules")
        if self._closed or self.auth_expired:
            return False, {}, "Đã dừng đọc giờ đăng dự kiến."
        if response is None:
            return False, {}, "Không đọc được giờ đăng dự kiến từ VPS."
        if response.status_code == 404:
            return False, {}, "Máy chủ chưa hỗ trợ giờ đăng dự kiến (HTTP 404)."
        if response.status_code != 200:
            return False, {}, f"Không đọc được giờ đăng dự kiến (HTTP {response.status_code})."
        if getattr(response, "history", None):
            return False, {}, "Máy chủ chuyển hướng yêu cầu giờ đăng dự kiến."
        try:
            data = response.json()
        except ValueError:
            return False, {}, "Máy chủ trả giờ đăng dự kiến không đúng định dạng JSON."
        if self._closed or self.auth_expired:
            return False, {}, "Đã dừng đọc giờ đăng dự kiến."
        if not isinstance(data, dict):
            return False, {}, "Máy chủ trả giờ đăng dự kiến không đúng định dạng."
        for channel_id, schedule in data.items():
            if (
                not isinstance(channel_id, str)
                or not re.fullmatch(r"UC[A-Za-z0-9_-]{10,}", channel_id)
                or not isinstance(schedule, dict)
                or not isinstance(schedule.get("slot_text"), str)
            ):
                return False, {}, "Máy chủ trả giờ đăng dự kiến không đúng định dạng."
        return True, data, ""

    def request_channel_sync(self, *, initial: bool = False) -> None:
        """Coalesce the login timer and SSE scans without blocking video delivery."""
        with self._channels_lock:
            stop_event = self._stop_event
            if self._closed or stop_event.is_set() or self._scan_event is stop_event:
                return
            if initial and self._synced_event is stop_event:
                return
            self._scan_event = stop_event
        threading.Thread(
            target=self._sync_channels, args=(stop_event,), name="ReviewVideoV2-VPS-Channels", daemon=True,
        ).start()

    def _sync_channels(self, stop_event: threading.Event) -> None:
        try:
            with self._channels_lock:
                revision = self._channels_revision
            while not stop_event.is_set():
                ok, _, _ = self._read_my_channels(stop_event)
                if ok or stop_event.wait(_CHANNEL_RETRY_SECONDS):
                    return
                # A push or a manual refresh may already have fixed the failed scan.
                with self._channels_lock:
                    if revision != self._channels_revision:
                        return
        finally:
            with self._channels_lock:
                if self._scan_event is stop_event:
                    self._scan_event = None

    def _publish_channels(self, channels: list, revision: int | None = None) -> list[dict[str, Any]]:
        with self._channels_lock:
            # Ignore late GETs overtaken by a newer read or a full channels_updated push.
            if revision is None:
                revision = next(self._channel_requests)
            if revision < self._channels_revision:
                return self._latest_channels
            self._latest_channels = [item for item in channels if isinstance(item, dict)]
            self._channels_revision = revision
            self._synced_event = self._stop_event
            self._emit(self.on_channels_updated, self._latest_channels)
            return self._latest_channels

    def _read_my_channels(self, stop_event: threading.Event | None = None) -> tuple[bool, list[dict[str, Any]], str]:
        revision = next(self._channel_requests)
        response = self._authenticated_request("/api/pc/my_channels", stop_event=stop_event)
        if self._closed or (stop_event and stop_event.is_set()):
            return False, [], "Đã dừng đồng bộ kênh VPS."
        if response is None or response.status_code != 200:
            if response is not None:
                self._log(f"Đồng bộ kênh thất bại (HTTP {response.status_code}).")
            return False, [], "Không đọc được danh sách kênh VPS."
        try:
            data = response.json()
        except ValueError:
            self._log("Máy chủ trả danh sách kênh không đúng định dạng JSON.")
            return False, [], "Máy chủ trả danh sách kênh không đúng định dạng."
        if not isinstance(data, dict) or not isinstance(data.get("channels"), list):
            return False, [], "Máy chủ trả danh sách kênh không đúng định dạng."
        return True, self._publish_channels(data["channels"], revision), ""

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
        resolved_ids: dict[str, str] | None = None,
    ) -> dict[str, Any] | None:
        identity = cls._channel_identity(url_or_handle)
        match = cls._find_channel_record(channels, identity)
        if match is not None:
            return match
        resolved_id = (resolved_ids or {}).get(identity, "")
        if resolved_id:
            match = cls._find_channel_record(channels, cls._channel_identity(resolved_id))
            if match is not None:
                return match
        fallback_name = name_hint if allow_name_fallback else ""
        return cls._find_channel_record(channels, identity, fallback_name)

    def add_channel(self, url_or_handle: str, note: str = DEFAULT_CHANNEL_NOTE) -> tuple[bool, str]:
        channel_url = str(url_or_handle or "").strip()
        if not channel_url:
            return False, "Nhập link hoặc @handle kênh YouTube."
        clean_note = str(note or DEFAULT_CHANNEL_NOTE).strip() or DEFAULT_CHANNEL_NOTE
        if clean_note == "DeviceNoName":
            clean_note = DEFAULT_CHANNEL_NOTE
        payload = {"url": channel_url, "note": clean_note}
        response = self._authenticated_request("/api/pc/add_channel", payload=payload, timeout=20)
        if response is None:
            return False, "Không thêm được kênh lên VPS."
        try:
            data = response.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            return False, "Máy chủ trả thông tin kênh không đúng định dạng."
        if response.status_code in (200, 201) and data.get("status") in ("success", "exists"):
            remote_channel = data.get("channel")
            self._last_channel_record = dict(remote_channel) if isinstance(remote_channel, dict) else None
            self.fetch_my_channels()
            return True, str(data.get("message") or "Kênh đã có trên VPS.")
        return False, str(data.get("message") or f"Máy chủ từ chối thêm kênh (HTTP {response.status_code}).")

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
        response = self._authenticated_request("/api/pc/update_note", payload=payload)
        if response is None:
            return False, "Không cập nhật được Note VPS."
        try:
            data = response.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            return False, "Máy chủ trả thông tin Note không đúng định dạng."
        if response.status_code == 200 and data.get("status") == "success":
            self.fetch_my_channels()
            return True, "Đã đồng bộ Note Nick lên VPS."
        return False, str(
            data.get("message")
            or f"Máy chủ từ chối cập nhật Note (HTTP {response.status_code})."
        )

    def ensure_channel(
        self, url_or_handle: str, note: str = DEFAULT_CHANNEL_NOTE
    ) -> tuple[bool, dict[str, Any] | None, str]:
        if not self._channel_identity(url_or_handle):
            return False, None, "Không nhận diện được kênh YouTube từ link đã nhập."

        ok, channels, message = self._read_my_channels()
        if not ok:
            return False, None, message
        existing = self.find_matching_channel(channels, url_or_handle, allow_name_fallback=False)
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
            existing = self.find_matching_channel(refreshed, url_or_handle, allow_name_fallback=False)
            if existing is not None:
                return True, existing, add_message
        return False, None, refresh_message or "Kênh đã thêm nhưng chưa đọc lại được bản ghi VPS."

    def start_watching(self) -> None:
        with self._stream_lock:
            if self._closed or self.auth_expired:
                return
            # Never clear an event held by a pending SSE read. The single worker
            # will pick up the new run when the previous read returns.
            if self._stop_event.is_set():
                self._stop_event = threading.Event()
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._worker_thread = threading.Thread(
                target=self._watch_loop, name="ReviewVideoV2-VPS-SSE", daemon=True
            )
            self._worker_thread.start()

    def stop_watching(self, timeout: float = 0.0) -> None:
        with self._stream_lock:
            self._stop_event.set()
            self.stream_generation += 1
            stream_session = self._stream_session
            worker = self._worker_thread
        if stream_session is not None:
            stream_session.close()
        if timeout > 0 and worker and worker is not threading.current_thread():
            worker.join(timeout=timeout)

    def close(self) -> None:
        with self._stream_lock:
            self._closed = True
            self._password = ""
        self.stop_watching()
        self.session.cookies.clear()
        self.session.close()

    def _watch_loop(self) -> None:
        previous_run = None
        while True:
            with self._stream_lock:
                stop_event = self._stop_event
                if stop_event.is_set() or self._closed:
                    self._worker_thread = None
                    return
            if stop_event is not previous_run:
                self._reconnect_delay = 0
                previous_run = stop_event
            reason = "Luồng canh đã đóng"
            try:
                for attempt in range(2):
                    if not self._stream_once(stop_event, attempt):
                        break
            except Exception as exc:
                reason = _network_error_text(exc)
            if not stop_event.is_set():
                self._reconnect_delay = min(30, self._reconnect_delay * 2 or 2)
                message = f"{reason}. Tự nối lại sau {self._reconnect_delay} giây."
                self._log(f"[Canh VPS] {message}")
                self._emit(self.on_status_change, False, message)
                stop_event.wait(self._reconnect_delay)

    def _stream_once(self, stop_event: threading.Event, attempt: int = 0) -> bool:
        """Return True only when a refreshed session is ready for immediate retry."""
        stream_session = requests.Session()
        stream_session.headers.update(self.session.headers)
        version = self._auth_version
        stream_session.cookies.update(self.session.cookies)
        with self._stream_lock:
            if stop_event.is_set():
                stream_session.close()
                return False
            self._stream_session = stream_session
        try:
            with stream_session.get(
                f"{self.base_url}/api/pc/stream",
                stream=True,
                timeout=(6, 40),
                headers={
                    "Accept": "text/event-stream",
                    "Accept-Encoding": "identity",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            ) as response:
                if stop_event.is_set():
                    return False
                if response.status_code == 401:
                    return self._recover_auth(version, attempt, stop_event)
                if response.status_code != 200:
                    raise requests.HTTPError(f"HTTP {response.status_code}")

                with self._stream_lock:
                    if stop_event.is_set():
                        return False
                    self.stream_since = int(time.time())
                    self.stream_generation += 1
                response.encoding = "utf-8"
                event_name = "message"
                data_lines: list[str] = []
                for raw_line in response.iter_lines(chunk_size=256, decode_unicode=True):
                    if stop_event.is_set():
                        return False
                    if raw_line is None:
                        continue
                    line = raw_line.strip("\r")
                    if not line:
                        if data_lines:
                            self._dispatch_event(event_name, "\n".join(data_lines), stop_event)
                            event_name = "message"
                            data_lines.clear()
                    elif line.startswith(": keepalive"):
                        # A server can accept a connection and reset it right away.
                        # Only reset the backoff once we see traffic beyond the greeting.
                        self._reconnect_delay = 0
                    elif line.startswith("event:"):
                        event_name = line.partition(":")[2].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line.partition(":")[2].lstrip())
                return False
        finally:
            stream_session.close()
            with self._stream_lock:
                if self._stream_session is stream_session:
                    self._stream_session = None

    def _dispatch_event(self, event_name: str, raw_data: str, stop_event: threading.Event | None = None) -> None:
        try:
            payload = json.loads(raw_data)
        except (TypeError, ValueError):
            self._log(f"Bỏ qua SSE {event_name}: JSON lỗi.")
            return
        if not isinstance(payload, dict) or self._closed or (stop_event and stop_event.is_set()):
            return

        if event_name == "connected":
            self._emit(self.on_status_change, True, f"Đang canh real-time ({self.last_ping_ms} ms)")
            if self._reconnect_delay:
                self._log("[Canh VPS] Đã nối lại, đang nhận video mới.")
            self.request_channel_sync(initial=not self._reconnect_delay)
        elif event_name == "channels_updated":
            self._reconnect_delay = 0
            channels = payload.get("channels")
            if isinstance(channels, list):
                self._publish_channels(channels)
            else:
                self.request_channel_sync()
        elif event_name == "video_ready":
            self._reconnect_delay = 0
            video_id = extract_youtube_video_id(str(payload.get("url") or payload.get("video_id") or ""))
            if not video_id:
                return
            with self._seen_lock:
                if video_id in self._seen_video_ids:
                    return
                self._seen_video_ids.add(video_id)
            payload.setdefault("video_id", video_id)
            if stop_event is not None:
                # Attach the local connection identity before crossing the queued Qt bridge.
                with self._stream_lock:
                    if stop_event.is_set():
                        return
                    payload["_stream_generation"] = self.stream_generation
            self._emit(self.on_new_video, dict(payload))
