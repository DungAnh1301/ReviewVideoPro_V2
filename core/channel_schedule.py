"""Compact, read-only presentation of the VPS YouTube upload predictions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import re
from typing import Any

from core.vps_client import ConvitconVPSClient

VIETNAM_TZ = timezone(timedelta(hours=7))


@dataclass(frozen=True)
class ScheduleView:
    text: str
    tooltip: str
    daily_regular: bool = False
    next_at: datetime | None = None
    slot_text: str = ""
    estimate_line: str = ""
    week_count: int | None = None
    channel_id: str = ""


@dataclass(frozen=True)
class AccountForecast:
    text: str
    tooltip: str
    sort_at: datetime | None = None

    @property
    def wrapped_text(self) -> str:
        """Keep up to three complete time ranges together per line."""
        slots = self.text.split(" · ")
        return "\n".join(" · ".join(slots[i:i + 3]) for i in range(0, len(slots), 3))


_CLOCK = r"(?:[01]?[0-9]|2[0-3]):[0-5][0-9]"
_SLOT = re.compile(rf"(?<![\d:])({_CLOCK})(?:\s*[–—-]\s*({_CLOCK}))?(?![\d:])")


def _slot_labels(text: str) -> set[str]:
    """Normalize the VPS clocks so repeated group slots appear only once."""
    return {
        match[1].zfill(5) + ("–" + match[2].zfill(5) if match[2] else "")
        for match in _SLOT.finditer(text)
    }


def _usual_windows(slot: str, now: datetime):
    """Order habitual VN slots by proximity, without claiming a date for them."""
    def clock(value: str) -> datetime:
        hour, minute = map(int, value.split(":"))
        return now.replace(hour=hour, minute=minute, second=0, microsecond=0)

    for match in _SLOT.finditer(slot):
        start = clock(match[1])
        end = clock(match[2] or match[1])
        if end < start:
            if now <= end:
                start -= timedelta(days=1)
            else:
                end += timedelta(days=1)
        if end < now:
            start += timedelta(days=1)
        yield max(now, start), match[0]


def _next_label(when: datetime, now_vn: datetime) -> str:
    """Format a VPS timestamp relative to the current day in Vietnam."""
    local = when.astimezone(VIETNAM_TZ)
    days = (local.date() - now_vn.date()).days
    prefix = {0: "", 1: "mai "}.get(days, local.strftime("%d/%m "))
    return f"{prefix}{local:%H:%M}"


def account_video_forecast(members: list[tuple[str, ScheduleView]], now: datetime) -> AccountForecast:
    """One TikTok account can receive videos from several YouTube channels."""
    if not members:
        return AccountForecast("Chưa gán kênh", "Gán kênh YouTube để xem giờ có video.")
    now = now.astimezone(VIETNAM_TZ).replace(second=0, microsecond=0)
    details = "\n\n".join(f"{name}\n{view.tooltip}" for name, view in members)
    upcoming = []
    slots = set()
    for name, view in members:
        # estimate_line often describes only the next of several daily slots.
        # Retain its more precise range when there is only one daily slot.
        usual = _slot_labels(view.slot_text)
        estimates = _slot_labels(view.estimate_line)
        if len(usual) > 1 and len(usual) >= len(estimates):
            slots.update(usual)
        elif estimates or usual:
            slots.update(estimates or usual)
        elif view.next_at is not None and view.next_at >= now:
            slots.add(view.next_at.astimezone(VIETNAM_TZ).strftime("%H:%M"))
        when = view.next_at
        if when is None and view.estimate_line:
            # The VPS also sends undated windows. Use their times only for
            # ordering, never turn them into a dated forecast on the PC.
            when = min((t for t, _ in _usual_windows(view.estimate_line, now)), default=None)
        if when is not None and when >= now:
            upcoming.append((when.astimezone(VIETNAM_TZ), name, view.estimate_line))
    text = " · ".join(sorted(slots)) + " (UTC+7)"
    if upcoming:
        when, name, line = min(upcoming)
        if line:
            return AccountForecast(text, f"{name} · {line}\n\n{details}", when)
        return AccountForecast(
            text,
            f"{name} dự kiến có video lúc {when:%H:%M ngày %d/%m} (giờ Việt Nam).\n\n{details}", when,
        )
    # An older server may provide only habitual windows. Don't turn a past
    # estimate into a promise for the same time tomorrow.
    windows = [(when, name) for name, view in members
               for when, _ in _usual_windows(view.slot_text, now)]
    if windows:
        when, name = min(windows)
        return AccountForecast(text, f"Khung giờ thường đăng của {name}.\n\n{details}", when)
    return AccountForecast("Chưa có dự báo", details)


def _utc_datetime(value: Any) -> datetime | None:
    try:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return result if result.tzinfo is not None else None


def _week_count(schedule: dict[str, Any]) -> int | None:
    """Only use a seven-day total from the VPS, never a rounded daily average."""
    if schedule.get("week_complete", schedule.get("history_complete")) is False:
        return None
    value = str(schedule.get("week_count", "")).strip()
    if re.fullmatch(r"[0-9]{1,9}", value):
        return int(value)
    for field in ("week_text", "rate_badge_text", "rate_short_text"):
        match = re.search(r"(?<![\d.,-])([0-9]{1,9})\s+video\s*/\s*7\s+ngày\b", str(schedule.get(field) or ""))
        if match:
            return int(match[1])
    return None


def source_week_text(views: list[ScheduleView]) -> str:
    """Count a YouTube channel once even if a group has both its URL and its handle."""
    seen = set()
    total = 0
    missing = False
    for view in views:
        if view.channel_id and view.channel_id in seen:
            continue
        seen.add(view.channel_id)
        if view.week_count is None:
            missing = True
        else:
            total += view.week_count
    if not views or (missing and not total):
        return "— video/7 ngày"
    return f"{'≥' if missing else ''}{total} video/7 ngày"


def _rate_text(schedule: dict[str, Any]) -> str:
    rate = str(schedule.get("rate_short_text") or schedule.get("rate_badge_text") or "").strip()
    average = re.search(r"TB\s+([\d.,]+)\s+video/ngày", rate)
    if average:
        return f"~{average[1]}/ngày"
    weekly = re.search(r"(\d+)\s+video/7 ngày", rate)
    if weekly:
        return f"{weekly[1]} video/tuần"
    return ""


def _web_estimate(schedule: dict[str, Any], now: datetime, next_at: datetime | None) -> str:
    """Use the server's own label, including the end of the publication window."""
    line = " ".join(str(schedule.get("estimate_line") or "").split())
    window = _SLOT.search(line)
    if not window:
        return ""
    # next_est_utc is the START of a window, which can be before midnight.
    if next_at is not None and next_at < now:
        if not window[2]:
            return ""
        start = next_at.astimezone(VIETNAM_TZ)
        hour, minute = map(int, window[2].split(":"))
        end = start.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if end < start.replace(second=0, microsecond=0):
            end += timedelta(days=1)
        if now > end:
            return ""
    generated = _utc_datetime(schedule.get("generated_at_utc"))
    if generated and generated.astimezone(VIETNAM_TZ).date() != now.date():
        if "Hôm nay" in line or "Ngày mai" in line:
            # The relative day changed, but a timestamped window can still be valid.
            return " · ".join(sorted(_slot_labels(line))) if next_at is not None else ""
    return line


def _prediction_view(schedule: dict[str, Any], now: datetime, channel_id: str) -> ScheduleView:
    slot = str(schedule.get("slot_text") or "").strip() or "Đang học giờ đăng"
    labels = schedule.get("slot_labels")
    if isinstance(labels, list):
        full_slots = _slot_labels(" · ".join(label for label in labels if isinstance(label, str)))
        if len(full_slots) > len(_slot_labels(slot)):
            slot = " · ".join(sorted(full_slots))
    dormant = schedule.get("is_dormant") is True
    next_at = _utc_datetime(schedule.get("next_est_utc"))
    now = now.replace(second=0, microsecond=0)
    estimate_line = "" if dormant else _web_estimate(schedule, now, next_at)
    if dormant or (next_at is not None and next_at < now):
        next_at = None
    rate = _rate_text(schedule)
    text = slot.replace(" · ", ", ")
    if next_at and not _SLOT.search(slot):
        text = f"Dự kiến {_next_label(next_at, now)}"
    if rate:
        text += f" · {rate}"
    daily = schedule.get("daily_regular") is True and not dormant
    if schedule.get("history_complete") is False:
        daily = False
    generated = _utc_datetime(schedule.get("generated_at_utc"))
    if "generated_at_utc" in schedule and (generated is None or generated.astimezone(VIETNAM_TZ).date() != now.date()):
        daily = False
    details = [f"Giờ Việt Nam (UTC+7) · {slot}"]
    if next_at and not schedule.get("next_est_text"):
        details.append(f"Dự kiến {_next_label(next_at, now)} VN")
    for key in ("rate_badge_text", "confidence_text", "next_est_text"):
        value = str(schedule.get(key) or "").strip()
        if value:
            details.append(value)
    if schedule.get("rate_short_text") and not schedule.get("rate_badge_text"):
        details.append(str(schedule["rate_short_text"]))
    if daily:
        details.append("Đăng đều hằng ngày trong 7 ngày trọn vẹn gần nhất, theo giờ Việt Nam.")
    return ScheduleView(text, "\n".join(details), daily, next_at, "" if dormant else slot, estimate_line,
                        week_count=_week_count(schedule), channel_id=channel_id)


def channel_schedule_view(
    channel: dict[str, Any],
    schedules: dict[str, dict[str, Any]],
    remote_channels: list[dict[str, Any]],
    *,
    connected: bool = False,
    fetched: bool = False,
    error: str = "",
    now: datetime | None = None,
    resolved_ids: dict[str, str] | None = None,
    resolving: set[str] | None = None,
) -> ScheduleView:
    """Resolve actual UC identities and summarize the earliest known group member."""
    if not connected:
        return ScheduleView("Đăng nhập VPS để xem", "Đăng nhập Convitcon trong Hệ Thống để tải giờ đăng dự kiến.")
    now_vn = (now or datetime.now(timezone.utc)).astimezone(VIETNAM_TZ)
    members = channel.get("members") or [channel]
    views: list[tuple[str, ScheduleView]] = []
    for member in members:
        source_url = str(member.get("youtube_url") or "")
        match = ConvitconVPSClient.find_matching_channel(
            remote_channels, source_url, allow_name_fallback=False,
            resolved_ids=resolved_ids,
        )
        identity = ConvitconVPSClient._channel_identity(source_url)
        resolved_id = (resolved_ids or {}).get(identity, "")
        remote_id = str((match or {}).get("channel_id") or "").strip()
        schedule = schedules.get(remote_id)
        if isinstance(schedule, dict):
            view = _prediction_view(schedule, now_vn, remote_id)
        elif error:
            view = ScheduleView("Chưa tải được giờ đăng", error)
        elif not match and identity in (resolving or set()):
            view = ScheduleView("Đang đối chiếu kênh", "Đang xác minh Channel ID từ link YouTube để đối chiếu với Convitcon.")
        elif not match and identity and not identity.startswith("id:") and not resolved_id:
            view = ScheduleView("Chưa xác minh kênh", "Chưa xác minh được Channel ID từ link YouTube. Bấm làm mới để thử lại.")
        elif not match:
            view = ScheduleView("Chưa liên kết VPS", "Kênh chưa có trong tài khoản Convitcon đang đăng nhập.")
        elif not fetched:
            view = ScheduleView("Đang tải giờ đăng", "Đang tải thống kê giờ đăng từ Convitcon.")
        else:
            view = ScheduleView("Đang học giờ đăng", "VPS chưa có thống kê giờ đăng cho kênh này.")
        views.append((str(member.get("name") or remote_id or "Kênh YouTube"), view))
    known = [(name, view) for name, view in views if view.next_at is not None]
    if len(views) == 1:
        result = views[0][1]
    elif known:
        name, view = min(known, key=lambda item: item[1].next_at)
        text = f"Sớm nhất {_next_label(view.next_at, now_vn).capitalize()} · {name}"
        result = ScheduleView(text, "", view.daily_regular, view.next_at)
    else:
        # Older VPS versions provide formatted times without a sortable timestamp.
        # Show those actual values in the tooltip until the server is upgraded.
        available = [(name, view) for name, view in views if view.text not in (
            "Chưa liên kết VPS", "Đang tải giờ đăng", "Chưa tải được giờ đăng", "Đang học giờ đăng",
            "Đang đối chiếu kênh", "Chưa xác minh kênh",
        )]
        if len(available) == 1:
            name, view = available[0]
            result = ScheduleView(f"{view.text} · {name}", "", view.daily_regular)
        else:
            result = ScheduleView(f"{len(views)} kênh · Xem giờ từng kênh", "")
    tooltip = result.tooltip if len(views) == 1 else "\n\n".join(f"{name}\n{view.tooltip}" for name, view in views)
    if error and schedules:
        tooltip += f"\n\nDữ liệu lần tải trước. Đang chờ cập nhật lại.\n{error}"
    return replace(result, tooltip=tooltip, daily_regular=result.daily_regular and not bool(error))
