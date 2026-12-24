# -*- coding: utf-8 -*-
"""Trạng thái đăng TikTok trong ngày (tính theo UTC+0) của từng Nick BKT.

Nguồn sự thật là `manifest.json` trong thư mục output của từng Job:
- `uploaded_parts`: danh sách Part đã đăng thành công lên TikTok Studio.
- `uploaded_parts_at`: {"1": "YYYY-MM-DD HH:MM:SS+00:00", ...} thời điểm đăng từng Part (UTC+0).
- `uploaded_at`: thời điểm đăng thành công gần nhất (UTC+0).
Manifest cũ (chưa có timestamp) sẽ fallback về mtime của chính file manifest.json (quy đổi UTC+0).
Manifest cũ ghi timestamp dạng naive (giờ local) được tự quy đổi sang UTC+0.

Module thuần đọc dữ liệu (không ghi DB / không gọi mạng) để dùng chung cho UI Nick BKT
và các hộp thoại xác nhận trước khi thêm / chạy video mới.
"""

from __future__ import annotations

import json
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

_MANIFEST_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}
_MANIFEST_LOCK = threading.Lock()


def now_utc() -> datetime:
    """Thời điểm hiện tại theo UTC+0 (timezone-aware)."""
    return datetime.now(timezone.utc)


def _parse_dt(raw: Any) -> datetime | None:
    """Parse mốc thời gian bất kỳ về datetime UTC (timezone-aware)."""
    s = str(raw or "").strip()
    if not s:
        return None
    s_iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    try:
        dt = datetime.fromisoformat(s_iso)
    except Exception:
        dt = None
    if dt is None:
        try:
            dt = datetime.strptime(s[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S")
        except Exception:
            return None
    if dt.tzinfo is None:
        # Manifest cũ ghi giờ local dạng naive → tự quy đổi sang UTC+0.
        dt = dt.astimezone()
    return dt.astimezone(timezone.utc)


def clear_manifest_cache() -> None:
    """Xóa cache đọc manifest (dùng cho test hoặc khi cần đọc tươi)."""
    with _MANIFEST_LOCK:
        _MANIFEST_CACHE.clear()


def read_manifest_upload_info(output_dir: Any) -> dict[str, Any]:
    """Đọc thông tin đăng TikTok từ `manifest.json` trong thư mục output của 1 Job.

    Trả về dict gồm:
    - uploaded_parts: list[int] — các Part đã đăng thành công (rỗng nếu chưa đăng gì).
    - total_parts: int
    - part_times: dict[int, datetime] — thời điểm đăng từng Part (nếu manifest có lưu).
    - last_post_at: datetime | None — lần đăng thành công gần nhất.
    - manifest_path, job_id.
    """
    out_dir = str(output_dir or "").strip()
    empty: dict[str, Any] = {
        "uploaded_parts": [],
        "total_parts": 0,
        "part_times": {},
        "last_post_at": None,
        "manifest_path": "",
        "job_id": 0,
    }
    if not out_dir:
        return dict(empty)
    mp = Path(out_dir) / "manifest.json"
    try:
        st = mp.stat()
    except OSError:
        return dict(empty)

    cache_key = str(mp)
    sig = (int(st.st_mtime_ns), int(st.st_size))
    with _MANIFEST_LOCK:
        cached = _MANIFEST_CACHE.get(cache_key)
        if cached and cached[0] == sig[0] and cached[1] == sig[1]:
            return dict(cached[2])

    info = dict(empty)
    info["manifest_path"] = str(mp)
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        data = None
    if isinstance(data, dict):
        parts: list[int] = []
        for x in data.get("uploaded_parts") or []:
            try:
                parts.append(int(x))
            except (TypeError, ValueError):
                pass
        parts = sorted(set(parts))
        info["uploaded_parts"] = parts
        try:
            info["total_parts"] = int(data.get("total_parts") or 0)
        except (TypeError, ValueError):
            info["total_parts"] = 0
        try:
            info["job_id"] = int(data.get("job_id") or 0)
        except (TypeError, ValueError):
            info["job_id"] = 0

        part_times: dict[int, datetime] = {}
        times_map = data.get("uploaded_parts_at")
        if isinstance(times_map, dict) and parts:
            for k, v in times_map.items():
                try:
                    pk = int(k)
                except (TypeError, ValueError):
                    continue
                if pk not in parts:
                    continue
                dt = _parse_dt(v)
                if dt is not None:
                    part_times[pk] = dt
        info["part_times"] = part_times

        if parts:
            times: list[datetime] = list(part_times.values())
            for key in ("uploaded_at", "last_uploaded_at"):
                dt = _parse_dt(data.get(key))
                if dt is not None:
                    times.append(dt)
            if not times:
                # Manifest cũ chưa lưu timestamp → dùng mtime lúc ghi uploaded_parts (quy đổi ra UTC+0).
                times.append(datetime.fromtimestamp(st.st_mtime, tz=timezone.utc))
            info["last_post_at"] = max(times).astimezone(timezone.utc)

    with _MANIFEST_LOCK:
        _MANIFEST_CACHE[cache_key] = (sig[0], sig[1], dict(info))
    return dict(info)


def _empty_status(account_id: int) -> dict[str, Any]:
    return {
        "account_id": int(account_id),
        "posted_today": False,
        "last_post_at": None,       # lần đăng gần nhất TRONG HÔM NAY
        "last_post_at_any": None,   # lần đăng gần nhất mọi ngày
        "parts_today": 0,
        "job_ids_today": [],
    }


def _merge_job_into_status(st: dict[str, Any], job: dict[str, Any], today: date) -> None:
    info = read_manifest_upload_info(job.get("output_dir"))
    parts = info.get("uploaded_parts") or []
    if not parts:
        return
    lp: datetime | None = info.get("last_post_at")
    if lp is None:
        return
    if st["last_post_at_any"] is None or lp > st["last_post_at_any"]:
        st["last_post_at_any"] = lp
    if lp.date() != today:
        return
    st["posted_today"] = True
    part_times: dict[int, datetime] = info.get("part_times") or {}
    if part_times:
        n_today = sum(1 for p in parts if p in part_times and part_times[p].date() == today)
        if n_today <= 0:
            n_today = 1
    else:
        n_today = len(parts)
    st["parts_today"] += n_today
    try:
        jid = int(info.get("job_id") or job.get("id") or 0)
    except (TypeError, ValueError):
        jid = 0
    if jid and jid not in st["job_ids_today"]:
        st["job_ids_today"].append(jid)
    if st["last_post_at"] is None or lp > st["last_post_at"]:
        st["last_post_at"] = lp


def get_accounts_today_status(
    db: Any,
    account_ids: list[int] | None = None,
    today: date | None = None,
    jobs: list[dict[str, Any]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Tính trạng thái đăng hôm nay cho nhiều Nick BKT trong 1 lượt đọc jobs + manifest.

    - `account_ids=None`: tính cho tất cả account có trong danh sách jobs.
    - `jobs`: truyền sẵn `db.list_jobs(...)` nếu nơi gọi đã có để tránh query lặp.
    """
    today = today or now_utc().date()
    if jobs is None:
        try:
            jobs = db.list_jobs(limit=1000)
        except Exception:
            jobs = []
    out: dict[int, dict[str, Any]] = {}
    if account_ids is not None:
        for aid in account_ids:
            try:
                ia = int(aid or 0)
            except (TypeError, ValueError):
                continue
            if ia > 0:
                out[ia] = _empty_status(ia)
    for j in jobs or []:
        try:
            aid = int(j.get("account_id") or 0)
        except (TypeError, ValueError):
            aid = 0
        if aid <= 0:
            continue
        if account_ids is not None and aid not in out:
            continue
        if aid not in out:
            out[aid] = _empty_status(aid)
        try:
            _merge_job_into_status(out[aid], j, today)
        except Exception:
            continue
    return out


def get_account_today_status(db: Any, account_id: int, today: date | None = None) -> dict[str, Any]:
    """Trạng thái đăng hôm nay của 1 Nick BKT."""
    aid = int(account_id or 0)
    if aid <= 0:
        return _empty_status(0)
    return get_accounts_today_status(db, [aid], today=today).get(aid) or _empty_status(aid)


def format_today_status_short(st: dict[str, Any] | None) -> str:
    st = st or {}
    if st.get("posted_today"):
        lp = st.get("last_post_at")
        t_str = lp.strftime("%H:%M") if isinstance(lp, datetime) else ""
        parts = int(st.get("parts_today") or 0)
        txt = "✅ Đã đăng"
        if t_str:
            txt += f" · {t_str} UTC"
        if parts > 0:
            txt += f" ({parts} Part)"
        return txt
    return "⚪ Chưa đăng hôm nay"


def format_today_status_tooltip(st: dict[str, Any] | None, today: date | None = None) -> str:
    st = st or {}
    d = today or now_utc().date()
    d_str = d.strftime("%d/%m/%Y")
    if st.get("posted_today"):
        lp = st.get("last_post_at")
        t_str = lp.strftime("%H:%M:%S") if isinstance(lp, datetime) else "—"
        parts = int(st.get("parts_today") or 0)
        jids = st.get("job_ids_today") or []
        out = f"📤 Hôm nay {d_str} (UTC+0): ĐÃ ĐĂNG lúc {t_str} UTC — {parts} Part"
        if jids:
            out += " (Job " + ", ".join(f"#{x}" for x in jids) + ")"
        return out
    out = f"⚪ Hôm nay {d_str} (UTC+0): CHƯA ĐĂNG video nào lên TikTok."
    la = st.get("last_post_at_any")
    if isinstance(la, datetime):
        out += f"\nLần đăng gần nhất: {la.strftime('%d/%m/%Y %H:%M')} UTC"
    return out


def format_confirm_line(account_name: str, st: dict[str, Any] | None) -> str:
    st = st or {}
    lp = st.get("last_post_at")
    t_str = lp.strftime("%H:%M") if isinstance(lp, datetime) else "—"
    parts = int(st.get("parts_today") or 0)
    extra = f" ({parts} Part)" if parts > 0 else ""
    return f"• {account_name} — đã đăng hôm nay lúc {t_str} UTC{extra}"
