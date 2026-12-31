"""SQLite WAL Database Manager for ReviewVideo Pro V2.

Keep the runtime implementation under core. Installed updaters preserve the
entire data directory, including old copies of data/bkt_db.py.

Channel settings history is stored in channel_config_history alongside the main tables:
1. `source_channels`: YouTube Source Channels Pool (e.g. 10 channels — 3 assigned to active BKT accounts, 7 backup).
   A source uses its own Motif or its group's shared Motif. Original configs remain available when leaving a group.
2. `accounts`: TikTok BKT accounts (`name`, `gpm_profile_id`, `country`, sticky `vpn_location`, `channel_id` -> assigned YouTube channel).
   Swapping a BKT account to a backup YouTube channel takes 1 click and inherits the new channel's full Motif!
3. `jobs`: Render & Streaming Auto-Up queue with PID-verified crash recovery and strict `job_id + account_id + output_dir` completion.
4. `channel_groups` and `group_daily_sources` store shared settings, assignments and daily source reservations per TikTok account.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core import post_status
from core.channel_groups import ChannelGroupsMixin
from core.watch_priority import WATCH_MAX_DELAY_SEC, WatchPriorityMixin
from core.vps_notes import VPSNotesMixin


DEFAULT_PART_DELAY_SEC = 0  # Kept for older imports. Auto-Up no longer pauses between parts.


def _youtube_published_ts(value: Any) -> int | None:
    """Convitcon sends the YouTube publication time in Unix seconds, or null."""
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None
    # Reject invalid dates and millisecond timestamps before binding to SQLite.
    return seconds if 0 < seconds <= int(post_status.now_utc().timestamp()) else None


DEFAULT_FRAME_SUB_CONFIG: dict[str, Any] = {
    "aspect_ratio": "9:16",          # 9:16 | 3:4 | 4:3 | 4:5 | 1:1 | 16:9
    "canvas_width": 1080,
    "canvas_height": 1920,
    "bg_mode": "blur",               # blur | color | style | image | black
    "bg_color": "#0B0F17",
    "bg_blur_strength": 24,          # 4..80
    "bg_style": "neon_purple",
    "bg_style_zoom_pct": 100,
    "bg_style_dim_pct": 0,
    "bg_image_path": "",
    "frame_overlay": "",            # Transparent frame in data/canvas_library
    "video_zoom_pct": 100,
    "video_scale_x_pct": 100,        # 40..300 (AutoTT/CapCut center-locked X/Y stretch)
    "video_scale_y_pct": 100,        # 40..300
    "video_offset_x_pct": 0,         # -150..150
    "video_offset_y_pct": 0,         # -150..150
    "crop_left_pct": 0,              # 0..45
    "crop_right_pct": 0,             # 0..45
    "crop_top_pct": 0,               # 0..45
    "crop_bottom_pct": 0,            # 0..45
    "video_corner_radius": 0,
    "show_part_header": True,
    "part_header_y_pct": 12,
    "part_header_font_size": 56,
    "part_header_style": "white_pill",  # sharp_sync | rounded_custom | white_pill | dark_pill | shadow_text
    "part_header_bg_color": "#056ED9",
    "part_header_text_color": "#FFFFFF",
    # AutoTT-style Draggable Part Badge (`Part 1`, `Part 2`...)
    "show_part_badge": True,
    "part_layout_mode": "combined",  # combined (Title - Part N chung hộp) | separate (Title trên - Part dưới)
    "part_badge_fmt": "Part",
    "part_badge_y_pct": 85,
    "part_badge_font_size": 64,
    "part_badge_bg_color": "#056ED9",
    "part_badge_text_color": "#FFFFFF",
    "sub_enabled": True,
    "sub_capcut_style": "",
    "sub_capcut_animation": "",
    "sub_uppercase": False,
    "sub_font": "Arial Black",
    "sub_font_size": 88,
    "sub_words_per_line": 2,
    "sub_text_color": "#FFFFFF",
    "sub_active_color": "#FFE600",
    "sub_outline_color": "#000000",
    "sub_outline_width": 4,
    "sub_shadow": True,
    "sub_y_pct": 76,
    "sub_pop_scale_pct": 118,
    # CapCut Smart HDR & 8-Color HSL
    "color_enabled": True,
    "color_preset": "none",
    "hdr_strength": 0,
    "cg_brightness": 0,
    "cg_contrast": 0,
    "cg_highlights": 0,
    "cg_shadows": 0,
    "cg_saturation": 0,
    "cg_vibrance": 0,
    "cg_temp": 0,
    "cg_tint": 0,
    "cg_sharpen": 0,
    "cg_vignette": 0,
    "capcut_filter": "",             # Bộ lọc CapCut PC gốc (effect_id — xem core/capcut_lut_filters.py)
    "capcut_filter_intensity": 100,  # 0..100
    "hsl": {
        "red":     {"h": 0, "s": 0, "l": 0},
        "orange":  {"h": 0, "s": 0, "l": 0},
        "yellow":  {"h": 0, "s": 0, "l": 0},
        "green":   {"h": 0, "s": 0, "l": 0},
        "cyan":    {"h": 0, "s": 0, "l": 0},
        "blue":    {"h": 0, "s": 0, "l": 0},
        "purple":  {"h": 0, "s": 0, "l": 0},
        "magenta": {"h": 0, "s": 0, "l": 0},
    },
}

DEFAULT_ACCOUNT_CONFIG: dict[str, Any] = {
    "work_mode": "review",           # review | condense | documentary | fast_chop | action_story
    "country_locale": "en-US",
    "voice_provider": "capcut",      # capcut | gptsovits
    "voice_id": "DiT_en_female_jessie",
    "auto_voice_by_ai": True,
    "duration_percent": 30,
    "auto_channel_extra_count": 0,   # Review V1: Gom ngẫu nhiên +N video cùng kênh (0 = Tắt)
    "split_parts": 2,                # Action Story: 1..10 stories, each >90s after speed. Legacy: 0 = no split.
    "final_speed": 1.20,
    "final_volume_pct": 1000,
    "keep_original_audio": False,    # OFF by default
    "original_audio_volume_pct": 15,
    "hook_placement": "middle_only", # none | start_only | middle_only | start_and_middle (4 chuẩn Review V1)
    "title_style": "",               # legacy field, always use the original title
    "title_custom_prompt": "",
    "subtitle_mode": "original",     # original | off (legacy translate maps to original)
    "part_delay_sec": DEFAULT_PART_DELAY_SEC,  # Legacy key, ignored by the uploader.
    "trim_start_sec": 5,             # Fast Chop mode: trim intro seconds
    "trim_end_sec": 10,              # Fast Chop mode: trim outro seconds
    "random_mirror": True,
    "max_quality_ai": True,
    "export_mode": "mp4_auto_up",    # mp4_auto_up | mp4_only | capcut_draft
    "frame_sub": copy.deepcopy(DEFAULT_FRAME_SUB_CONFIG),
}

ASPECT_RATIO_MAP: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "3:4": (1440, 1920),  # Chuẩn 100% CapCut PC 3:4 (1440x1920 Full HD dọc)
    "4:3": (1440, 1080),  # Ngang cổ điển 4:3 (1440x1080 Full HD)
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
}


def clear_fast_chop_subtitles(cfg: dict[str, Any]) -> bool:
    """Remove saved caption options from a Fast Chop Motif, preserving its frame and grading."""
    if str(cfg.get("work_mode") or "").strip().lower() != "fast_chop":
        return False
    frame = cfg.setdefault("frame_sub", {})
    if not isinstance(frame, dict):
        return False
    obsolete = [key for key in frame if key.startswith("sub_") and key != "sub_enabled"]
    if (not obsolete and frame.get("sub_enabled") is False and cfg.get("subtitle_mode") == "off"
            and "subtitles_before_fast_chop" not in cfg):
        return False
    for key in obsolete:
        del frame[key]
    frame["sub_enabled"] = False
    cfg["subtitle_mode"] = "off"
    cfg.pop("subtitles_before_fast_chop", None)
    return True


def merge_account_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Deep-merge partial channel/account config with defaults cleanly."""
    cfg = copy.deepcopy(DEFAULT_ACCOUNT_CONFIG)
    if isinstance(raw, dict):
        for k, v in copy.deepcopy(raw).items():
            if k == "frame_sub" and isinstance(v, dict):
                fs = cfg["frame_sub"]
                for fk, fv in v.items():
                    if fk == "hsl" and isinstance(fv, dict):
                        for ck, cv in fv.items():
                            if ck in fs["hsl"] and isinstance(cv, dict):
                                fs["hsl"][ck].update(cv)
                    else:
                        fs[fk] = fv
            else:
                cfg[k] = v
    ar = str(cfg["frame_sub"].get("aspect_ratio") or "9:16")
    w, h = ASPECT_RATIO_MAP.get(ar, (1080, 1920))
    cfg["frame_sub"]["canvas_width"] = w
    cfg["frame_sub"]["canvas_height"] = h
    clear_fast_chop_subtitles(cfg)
    return cfg


def _pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        if os.name == "nt":
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            ctypes.windll.kernel32.CloseHandle(handle)
            return bool(ok and code.value == 259)
        os.kill(pid, 0)
        return True
    except Exception:
        return False


class DuplicateActionStoryJob(ValueError):
    """A manual job created before video IDs were stored already covers this video."""


class BKTDatabase(ChannelGroupsMixin, WatchPriorityMixin, VPSNotesMixin):
    """Thread-safe SQLite WAL database for YouTube Source Channels (Motifs), BKT Accounts & Streaming Jobs."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(str(self.db_path), timeout=20.0, check_same_thread=False)) as con:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA journal_mode=WAL;")
            con.execute("PRAGMA synchronous=NORMAL;")
            con.execute("PRAGMA foreign_keys=ON;")
            with con:
                yield con

    def _init_schema(self) -> None:
        with self._lock, self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS source_channels (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    youtube_url TEXT DEFAULT '',
                    vps_channel_id TEXT DEFAULT '',
                    watch_enabled INTEGER NOT NULL DEFAULT 0,
                    last_post_utc_day TEXT NOT NULL DEFAULT '',
                    last_post_video_id TEXT NOT NULL DEFAULT '',
                    notes TEXT DEFAULT '',
                    config_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vps_nick_notes (
                    username TEXT NOT NULL,
                    vps_channel_id TEXT NOT NULL,
                    web_row_id INTEGER NOT NULL,
                    note TEXT NOT NULL,
                    PRIMARY KEY (username, vps_channel_id)
                );

                CREATE TABLE IF NOT EXISTS channel_config_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel_id INTEGER NOT NULL REFERENCES source_channels(id) ON DELETE CASCADE,
                    config_json TEXT NOT NULL,
                    saved_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS accounts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    gpm_profile_id TEXT DEFAULT '',
                    country TEXT DEFAULT 'US',
                    vpn_location TEXT DEFAULT '',
                    channel_id INTEGER DEFAULT NULL,
                    source_channels TEXT DEFAULT '',
                    proxy_or_vpn TEXT DEFAULT '',
                    status TEXT DEFAULT 'active',
                    schedule_days INTEGER DEFAULT 0,
                    notes TEXT DEFAULT '',
                    config_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (channel_id) REFERENCES source_channels(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER NOT NULL,
                    channel_id INTEGER DEFAULT NULL,
                    source_url TEXT NOT NULL,
                    video_id TEXT DEFAULT '',
                    source_kind TEXT NOT NULL DEFAULT 'manual',
                    queue_priority INTEGER NOT NULL DEFAULT 0,
                    title TEXT DEFAULT '',
                    hashtags TEXT DEFAULT '',
                    work_mode TEXT DEFAULT 'review',
                    status TEXT DEFAULT 'pending',
                    owner_pid INTEGER DEFAULT 0,
                    output_dir TEXT DEFAULT '',
                    mp4_parts_json TEXT DEFAULT '[]',
                    error_msg TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (account_id) REFERENCES accounts(id) ON DELETE CASCADE,
                    FOREIGN KEY (channel_id) REFERENCES source_channels(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS watched_video_inbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel_id INTEGER NOT NULL REFERENCES source_channels(id) ON DELETE CASCADE,
                    video_id TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    title TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(channel_id, video_id)
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_account_status ON jobs(account_id, status);
                """
            )
            acc_cols = {r[1] for r in con.execute("PRAGMA table_info(accounts)").fetchall()}
            if "vpn_location" not in acc_cols:
                con.execute("ALTER TABLE accounts ADD COLUMN vpn_location TEXT DEFAULT ''")
            if "source_channels" not in acc_cols:
                con.execute("ALTER TABLE accounts ADD COLUMN source_channels TEXT DEFAULT ''")
            if "channel_id" not in acc_cols:
                con.execute("ALTER TABLE accounts ADD COLUMN channel_id INTEGER DEFAULT NULL")
            if "watch_assigned_ts" not in acc_cols:
                # Existing accounts have no reliable assignment time. updated_at also changes on VPN/Note edits.
                con.execute("ALTER TABLE accounts ADD COLUMN watch_assigned_ts INTEGER NOT NULL DEFAULT 0")

            job_cols = {r[1] for r in con.execute("PRAGMA table_info(jobs)").fetchall()}
            if "channel_id" not in job_cols:
                con.execute("ALTER TABLE jobs ADD COLUMN channel_id INTEGER DEFAULT NULL")
            channel_cols = {r[1] for r in con.execute("PRAGMA table_info(source_channels)").fetchall()}
            for name, declaration in (
                ("vps_channel_id", "TEXT DEFAULT ''"),
                ("watch_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("watch_enabled_ts", "INTEGER NOT NULL DEFAULT 0"),
                ("last_post_utc_day", "TEXT NOT NULL DEFAULT ''"),
                ("last_post_video_id", "TEXT NOT NULL DEFAULT ''"),
            ):
                if name not in channel_cols:
                    con.execute(f"ALTER TABLE source_channels ADD COLUMN {name} {declaration}")
            for name, declaration in (
                ("video_id", "TEXT DEFAULT ''"),
                ("source_kind", "TEXT NOT NULL DEFAULT 'manual'"),
                ("watch_session", "TEXT NOT NULL DEFAULT ''"),
                ("queue_priority", "INTEGER NOT NULL DEFAULT 0"),
                ("capcut_exported_at", "TEXT NOT NULL DEFAULT ''"),
                ("published_ts", "INTEGER"),
                ("completed_ts", "INTEGER"),
            ):
                if name not in job_cols:
                    con.execute(f"ALTER TABLE jobs ADD COLUMN {name} {declaration}")
            inbox_cols = {r[1] for r in con.execute("PRAGMA table_info(watched_video_inbox)")}
            if "published_ts" not in inbox_cols:
                con.execute("ALTER TABLE watched_video_inbox ADD COLUMN published_ts INTEGER")
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_watched_inbox_status "
                "ON watched_video_inbox(status, channel_id, id)"
            )
            # A skipped watch entry is history. It must not prevent a manual submission.
            con.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_active_account_video "
                "ON jobs(account_id, video_id) WHERE video_id <> '' AND status <> 'skipped'"
            )
            con.execute("DROP INDEX IF EXISTS idx_jobs_account_video_id")
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_channel_output "
                "ON jobs(channel_id, id DESC) WHERE output_dir <> ''"
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_pending_priority "
                "ON jobs(status, queue_priority DESC, id ASC)"
            )
            self._init_group_schema(con)
            self._init_vps_note_schema(con)
            self._migrate_fast_chop_subtitles(con)
            self._install_watch_inbox_guard(con)

    @staticmethod
    def _install_watch_inbox_guard(con: sqlite3.Connection) -> None:
        """Discard legacy inbox holds, including writes from an older running window."""
        con.execute("""
            CREATE TRIGGER IF NOT EXISTS watch_skip_unassigned_video
            AFTER INSERT ON watched_video_inbox
            WHEN NEW.status='pending' AND NOT EXISTS (
                SELECT 1 FROM accounts a JOIN source_channels c ON c.id=NEW.channel_id
                WHERE a.status='active' AND (a.channel_id=c.id OR a.group_id=c.group_id)
            )
            BEGIN
                UPDATE watched_video_inbox SET status='skipped' WHERE id=NEW.id;
            END
        """)
        con.execute(
            "UPDATE watched_video_inbox SET status='skipped', updated_at=? WHERE status='pending'",
            (BKTDatabase._now(),),
        )
        # An older window can still be running after a source update. It writes the
        # inbox first, then inserts a watch job or promotes a manually pasted URL.
        # Guard only those legacy writes. New admissions already have a session ID.
        for action, event in (("insert", "INSERT"), ("promote", "UPDATE OF source_kind")):
            con.execute(f"""
                CREATE TRIGGER IF NOT EXISTS watch_reject_old_{action}
                BEFORE {event} ON jobs
                WHEN NEW.source_kind='watch' AND NEW.watch_session='' AND NOT EXISTS (
                    SELECT 1 FROM watched_video_inbox i
                    WHERE i.channel_id=NEW.channel_id AND i.video_id=NEW.video_id
                    AND i.status='queued'
                    AND i.published_ts BETWEEN unixepoch() - {WATCH_MAX_DELAY_SEC} AND unixepoch()
                )
                BEGIN
                    UPDATE watched_video_inbox SET status='skipped'
                    WHERE channel_id=NEW.channel_id AND video_id=NEW.video_id;
                    SELECT RAISE(IGNORE);
                END
            """)

    @staticmethod
    def _migrate_fast_chop_subtitles(con: sqlite3.Connection) -> None:
        # Work on raw Motifs to preserve partial configs and the last-edited channel order.
        tables = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('source_channels','channel_groups')"
        ).fetchall()
        for (table,) in tables:
            rows = con.execute(
                f"SELECT id, config_json FROM {table} WHERE config_json LIKE '%fast_chop%'"
            ).fetchall()
            for row_id, original in rows:
                try:
                    cfg = json.loads(original)
                except (ValueError, TypeError):
                    continue
                if isinstance(cfg, dict) and clear_fast_chop_subtitles(cfg):
                    con.execute(
                        f"UPDATE {table} SET config_json=? WHERE id=? AND config_json=?",
                        (json.dumps(cfg, ensure_ascii=False), row_id, original),
                    )

    @staticmethod
    def _now() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _normalize_channel_tokens(raw_text: str) -> set[str]:
        tokens: set[str] = set()
        for line in (raw_text or "").replace(",", "\n").splitlines():
            s = line.strip().strip("/")
            if not s:
                continue
            low = s.lower()
            tokens.add(low)
            m_at = re.search(r"@([a-z0-9._-]+)", low)
            if m_at:
                tokens.add("@" + m_at.group(1))
                tokens.add(m_at.group(1))
            m_uc = re.search(r"/channel/(uc[a-z0-9_-]{10,})", low)
            if m_uc:
                tokens.add(m_uc.group(1))
            m_cu = re.search(r"/(?:c|user)/([^/?#]+)", low)
            if m_cu:
                tokens.add(m_cu.group(1))
        return tokens

    # ------------------------------------------------------------------ YOUTUBE SOURCE CHANNELS (MOTIFS)
    def list_channels(self, search: str = "") -> list[dict[str, Any]]:
        """List all YouTube Source Channels with live assignment info (active on which BKT nick vs backup)."""
        with self._lock, self._connect() as con:
            sql = (
                "SELECT c.*, "
                "GROUP_CONCAT(a.name, ', ') AS assigned_accounts, "
                "COUNT(a.id) AS assigned_count "
                "FROM source_channels c "
                "LEFT JOIN accounts a ON (a.channel_id = c.id OR a.group_id = c.group_id) AND a.status != 'paused' "
                "WHERE 1=1"
            )
            params: list[Any] = []
            if search.strip():
                q = f"%{search.strip()}%"
                sql += " AND (c.name LIKE ? OR c.youtube_url LIKE ? OR c.notes LIKE ? OR c.group_id IN (SELECT id FROM channel_groups WHERE name LIKE ?))"
                params.extend([q, q, q, q])
            sql += " GROUP BY c.id ORDER BY c.id ASC"
            rows = con.execute(sql, params).fetchall()
            return [self._channel_view(con, r) for r in rows]

    def get_channel(self, channel_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as con:
            r = con.execute("SELECT * FROM source_channels WHERE id = ?", (int(channel_id),)).fetchone()
            if not r:
                return None
            return self._channel_view(con, r)

    def set_channel_watch(self, channel_id: int, enabled: bool) -> bool:
        """Persist whether this local YouTube channel is watched by V2."""
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            return self._set_watch_enabled(con, int(channel_id), enabled)

    def set_vps_channel_id(self, channel_id: int, vps_channel_id: str) -> bool:
        with self._lock, self._connect() as con:
            cur = con.execute(
                "UPDATE source_channels SET vps_channel_id=?, updated_at=? WHERE id=?",
                (str(vps_channel_id or "").strip(), self._now(), int(channel_id)),
            )
            return cur.rowcount == 1

    def get_vps_nick_note(self, username: str, vps_channel_id: str, web_row_id: int) -> str:
        """Return the last plain nickname list for this account and exact web record."""
        with self._lock, self._connect() as con:
            row = con.execute(
                "SELECT note FROM vps_nick_notes WHERE username=? AND vps_channel_id=? AND web_row_id=?",
                (username, vps_channel_id, web_row_id),
            ).fetchone()
            return row[0] if row else ""

    def set_vps_nick_note(self, username: str, vps_channel_id: str, web_row_id: int, note: str) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO vps_nick_notes(username, vps_channel_id, web_row_id, note) VALUES (?,?,?,?)",
                (username, vps_channel_id, web_row_id, note),
            )

    def find_channel_by_vps_id(self, vps_channel_id: str) -> dict[str, Any] | None:
        clean_id = str(vps_channel_id or "").strip()
        if not clean_id:
            return None
        with self._lock, self._connect() as con:
            row = con.execute(
                "SELECT * FROM source_channels WHERE vps_channel_id=? LIMIT 1", (clean_id,)
            ).fetchone()
            if not row:
                return None
            return self._channel_view(con, row)

    def list_watched_channels(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as con:
            rows = con.execute(
                "SELECT * FROM source_channels WHERE watch_enabled=1 ORDER BY id ASC"
            ).fetchall()
            return [self._channel_view(con, row) for row in rows]

    def upsert_channel(
        self,
        name: str,
        youtube_url: str = "",
        notes: str = "",
        config: dict[str, Any] | None = None,
        channel_id: int | None = None,
    ) -> int:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Tên kênh YouTube nguồn không được để trống.")
        merged_cfg = merge_account_config(config)
        cfg_str = json.dumps(merged_cfg, ensure_ascii=False)
        now = self._now()
        with self._lock, self._connect() as con:
            if channel_id:
                group = con.execute("SELECT group_id FROM source_channels WHERE id=?", (int(channel_id),)).fetchone()
                if config is not None and group and group[0]:
                    con.execute("UPDATE channel_groups SET config_json=?,updated_at=? WHERE id=?", (cfg_str, now, group[0]))
                    con.execute("UPDATE jobs SET work_mode=?,updated_at=? WHERE status='pending' AND channel_id IN (SELECT id FROM source_channels WHERE group_id=?)", (merged_cfg["work_mode"], now, group[0]))
                    # Keep this member's original Motip available when it leaves.
                    config = None
                if config is None:
                    con.execute(
                        "UPDATE source_channels SET name=?, youtube_url=?, notes=?, updated_at=? WHERE id=?",
                        (clean_name, youtube_url.strip(), notes.strip(), now, int(channel_id)),
                    )
                    return int(channel_id)
                # Archive and update in the same transaction, scoped to this channel.
                con.execute(
                    "INSERT INTO channel_config_history(channel_id, config_json, saved_at) "
                    "SELECT id, config_json, updated_at FROM source_channels WHERE id=? AND config_json<>?",
                    (int(channel_id), cfg_str),
                )
                con.execute(
                    """
                    UPDATE source_channels
                    SET name=?, youtube_url=?, notes=?, config_json=?, updated_at=?
                    WHERE id=?
                    """,
                    (clean_name, youtube_url.strip(), notes.strip(), cfg_str, now, int(channel_id)),
                )
                return int(channel_id)
            cur = con.execute(
                """
                INSERT INTO source_channels (name, youtube_url, notes, config_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (clean_name, youtube_url.strip(), notes.strip(), cfg_str, now, now),
            )
            return int(cur.lastrowid)

    def delete_channel(self, channel_id: int) -> None:
        with self._lock, self._connect() as con:
            con.execute("DELETE FROM source_channels WHERE id=?", (int(channel_id),))

    def get_latest_channel_config(self) -> dict[str, Any] | None:
        """Return the most recently edited channel's full Motif config so newly added channels inherit it."""
        with self._lock, self._connect() as con:
            r = con.execute(
                "SELECT COALESCE(g.config_json,c.config_json) AS config_json FROM source_channels c LEFT JOIN channel_groups g ON g.id=c.group_id ORDER BY c.updated_at DESC, c.id DESC LIMIT 1"
            ).fetchone()
            if not r:
                return None
            try:
                return merge_account_config(json.loads(r["config_json"] or "{}"))
            except Exception:
                return None

    def sync_pending_jobs_mode_for_channel(self, channel_id: int, work_mode: str) -> int:
        """Update `work_mode` on all pending jobs of `channel_id` immediately when the channel's Motif is edited."""
        with self._lock, self._connect() as con:
            cur = con.execute(
                "UPDATE jobs SET work_mode=?, updated_at=? WHERE status='pending' AND (channel_id=? OR channel_id IN (SELECT id FROM source_channels WHERE group_id=(SELECT group_id FROM source_channels WHERE id=?)))",
                (str(work_mode or "review").strip(), self._now(), int(channel_id), int(channel_id)),
            )
            return cur.rowcount

    def find_channel_by_hints(self, hints: list[str]) -> dict[str, Any] | None:
        """Match a YouTube video's oEmbed hints (author_url, author_name, @handle, UC...) against `source_channels`."""
        q_tokens: set[str] = set()
        for h in hints:
            if h:
                q_tokens |= self._normalize_channel_tokens(str(h))
        if not q_tokens:
            return None
        for ch in self.list_channels():
            c_tokens = self._normalize_channel_tokens(f"{ch.get('name','')}\n{ch.get('youtube_url','')}")
            if c_tokens and (q_tokens & c_tokens):
                return ch
        return None

    def find_accounts_for_channel(self, channel_id: int) -> list[dict[str, Any]]:
        """Return active BKT accounts currently assigned to `channel_id`."""
        with self._lock, self._connect() as con:
            return [self._account_view(con, r) for r in self._accounts_for_source(con, channel_id)]

    def find_active_accounts_for_channel(self, channel_id: int) -> list[dict[str, Any]]:
        """Return only currently active TikTok accounts assigned to a source channel."""
        with self._lock, self._connect() as con:
            return [self._account_view(con, r) for r in self._accounts_for_source(con, channel_id, active_only=True)]

    def find_channel_and_accounts_for_youtube(
        self, hints: list[str]
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Match a YouTube video's hints against `source_channels` and return `(channel, assigned_active_accounts)`."""
        ch = self.find_channel_by_hints(hints)
        if not ch:
            return None, []
        return ch, self.find_accounts_for_channel(int(ch["id"]))

    # ------------------------------------------------------------------ TIKTOK BKT ACCOUNTS
    def list_accounts(self, status_filter: str = "", search: str = "") -> list[dict[str, Any]]:
        with self._lock, self._connect() as con:
            sql = (
                "SELECT a.*, c.name AS channel_name, c.youtube_url AS channel_youtube_url "
                "FROM accounts a LEFT JOIN source_channels c ON c.id = a.channel_id WHERE 1=1"
            )
            params: list[Any] = []
            if status_filter and status_filter != "all":
                sql += " AND a.status = ?"
                params.append(status_filter)
            if search.strip():
                q = f"%{search.strip()}%"
                sql += " AND (a.name LIKE ? OR a.gpm_profile_id LIKE ? OR a.country LIKE ? OR a.vpn_location LIKE ? OR COALESCE(c.name,'') LIKE ? OR a.group_id IN (SELECT id FROM channel_groups WHERE name LIKE ?))"
                params.extend([q, q, q, q, q, q])
            sql += " ORDER BY a.id ASC"
            rows = con.execute(sql, params).fetchall()
            return [self._account_view(con, r) for r in rows]

    def get_account(self, account_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as con:
            r = con.execute(
                "SELECT a.*, c.name AS channel_name, c.youtube_url AS channel_youtube_url "
                "FROM accounts a LEFT JOIN source_channels c ON c.id = a.channel_id WHERE a.id = ?",
                (int(account_id),),
            ).fetchone()
            if not r:
                return None
            return self._account_view(con, r)

    def _watch_assignment_time(self, con, account_id, channel_id, group_id, status):
        if account_id:
            previous = con.execute(
                "SELECT watch_assigned_ts FROM accounts WHERE id=? AND status=? "
                "AND channel_id IS ? AND group_id IS ?",
                (account_id, status, channel_id, group_id),
            ).fetchone()
            if previous:
                return previous[0]
            self._retire_watch_pending(con, account_id=account_id)
        if status != "active" or not (channel_id or group_id):
            return 0
        return int(post_status.now_utc().timestamp())

    def upsert_account(
        self,
        name: str,
        gpm_profile_id: str = "",
        country: str = "US",
        vpn_location: str = "",
        channel_id: int | None = None,
        source_channels: str = "",
        proxy_or_vpn: str = "",
        status: str = "active",
        schedule_days: int = 0,
        notes: str = "",
        config: dict[str, Any] | None = None,
        account_id: int | None = None,
        group_id: int | None = None,
    ) -> int:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Tên nick TikTok BKT không được để trống.")
        merged_cfg = merge_account_config(config)
        cfg_str = json.dumps(merged_cfg, ensure_ascii=False)
        now = self._now()
        clean_vpn = vpn_location.strip()
        if clean_vpn.startswith("🤖"):
            clean_vpn = ""
        ch_id_val = int(channel_id) if (channel_id is not None and int(channel_id) > 0) else None
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            ch_id_val, group_id = self._validate_group_assignment(con, ch_id_val, group_id, account_id=account_id)
            status = status.strip() or "active"
            assigned_ts = self._watch_assignment_time(con, account_id, ch_id_val, group_id, status)
            if account_id:
                con.execute(
                    """
                    UPDATE accounts
                    SET name=?, gpm_profile_id=?, country=?, vpn_location=?, channel_id=?, group_id=?, source_channels=?,
                        proxy_or_vpn=?, status=?, schedule_days=0, notes=?, config_json=?, updated_at=?, watch_assigned_ts=?
                    WHERE id=?
                    """,
                    (
                        clean_name, gpm_profile_id.strip(), country.strip() or "US",
                        clean_vpn, ch_id_val, group_id, source_channels.strip(),
                        proxy_or_vpn.strip(), status, notes.strip(), cfg_str, now, assigned_ts, int(account_id),
                    ),
                )
                return int(account_id)
            cur = con.execute(
                """
                INSERT INTO accounts
                (name, gpm_profile_id, country, vpn_location, channel_id, group_id, source_channels, proxy_or_vpn, status, schedule_days, notes, config_json, created_at, updated_at, watch_assigned_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
                """,
                (
                    clean_name, gpm_profile_id.strip(), country.strip() or "US",
                    clean_vpn, ch_id_val, group_id, source_channels.strip(),
                    proxy_or_vpn.strip(), status, notes.strip(), cfg_str, now, now, assigned_ts,
                ),
            )
            return int(cur.lastrowid)

    def assign_channel_to_account(self, account_id: int, channel_id: int | None) -> None:
        """1-click swap/assign a YouTube Source Channel Motif to a BKT TikTok account."""
        ch_val = int(channel_id) if (channel_id is not None and int(channel_id) > 0) else None
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            ch_val, group_id = self._validate_group_assignment(con, ch_val, None, account_id=account_id)
            account = con.execute("SELECT status FROM accounts WHERE id=?", (account_id,)).fetchone()
            if not account:
                return
            assigned_ts = self._watch_assignment_time(con, account_id, ch_val, group_id, account[0])
            con.execute(
                "UPDATE accounts SET channel_id=?, group_id=?, updated_at=?, watch_assigned_ts=? WHERE id=?",
                (ch_val, group_id, self._now(), assigned_ts, int(account_id)),
            )

    def pin_account_vpn(self, account_id: int, vpn_location: str) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                "UPDATE accounts SET vpn_location=?, updated_at=? WHERE id=?",
                (vpn_location.strip(), self._now(), int(account_id)),
            )

    def update_account_config(self, account_id: int, config: dict[str, Any]) -> None:
        merged_cfg = merge_account_config(config)
        with self._lock, self._connect() as con:
            con.execute(
                "UPDATE accounts SET config_json=?, updated_at=? WHERE id=?",
                (json.dumps(merged_cfg, ensure_ascii=False), self._now(), int(account_id)),
            )

    def delete_account(self, account_id: int) -> None:
        with self._lock, self._connect() as con:
            con.execute("DELETE FROM accounts WHERE id=?", (int(account_id),))

    # ------------------------------------------------------------------ JOBS
    @staticmethod
    def _legacy_manual_job_id(con: sqlite3.Connection, account_id: int, video_id: str) -> int | None:
        """Match older URL-only jobs without modifying their history or guessing by substring."""
        from core.vps_client import extract_youtube_video_id

        rows = con.execute(
            "SELECT id, source_url FROM jobs WHERE account_id=? AND source_kind='manual' "
            "AND status<>'skipped' AND (video_id IS NULL OR video_id='') AND instr(source_url, ?) > 0",
            (account_id, video_id),
        )
        return next((int(row["id"]) for row in rows
                     if extract_youtube_video_id(row["source_url"]) == video_id), None)

    def add_job(
        self,
        account_id: int,
        source_url: str,
        work_mode: str = "review",
        channel_id: int | None = None,
        *,
        video_id: str = "",
        source_kind: str = "manual",
        queue_priority: int = 0,
        title: str = "",
    ) -> int:
        if source_kind == "watch":
            raise ValueError("Bài Canh cần thông báo trực tiếp có giờ phát hành YouTube.")
        now = self._now()
        ch_val = int(channel_id) if (channel_id is not None and int(channel_id) > 0) else None
        with self._lock, self._connect() as con:
            if work_mode == "action_story":
                from core.vps_client import extract_youtube_video_id

                video_id = str(video_id or "").strip() or extract_youtube_video_id(source_url)
                if video_id:
                    con.execute("BEGIN IMMEDIATE")
                    existing = self._legacy_manual_job_id(con, int(account_id), video_id)
                    if existing is not None:
                        raise DuplicateActionStoryJob(f"Nick đã có video {video_id} trong Job #{existing}.")
                    # An explicit paste can replace a failed, never-posted watch. A series
                    # with uploaded parts must keep its original identity for continuation.
                    failed = con.execute(
                        "SELECT * FROM jobs WHERE account_id=? AND video_id=? "
                        "AND status='failed' AND source_kind='watch'", (account_id, video_id),
                    ).fetchone()
                    if failed and not self._watch_job_has_posted_parts(con, dict(failed)):
                        con.execute("UPDATE jobs SET status='skipped',updated_at=? WHERE id=?", (now, failed['id']))
            cur = con.execute(
                """
                INSERT INTO jobs (account_id, channel_id, source_url, video_id, source_kind, queue_priority, work_mode, title, status, owner_pid, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)
                """,
                (int(account_id), ch_val, source_url.strip(), str(video_id or "").strip(), str(source_kind or "manual"), int(queue_priority), work_mode, str(title or ""), now, now),
            )
            self._stamp_group_job(con, cur.lastrowid)
            return int(cur.lastrowid)

    def _skip_other_watch_videos(self, con: sqlite3.Connection, channel_id: int, video_id: str) -> None:
        """Keep the current clip's assigned Nicks, but discard all other watch backlog."""
        now = self._now()
        con.execute(
            "UPDATE watched_video_inbox SET status='skipped', updated_at=? "
            "WHERE channel_id=? AND status='pending'",
            (now, channel_id),
        )
        con.execute(
            """
            UPDATE jobs SET status='skipped', owner_pid=0, updated_at=?,
                error_msg='Kênh đã đăng hôm nay. Canh nhận video mới từ 00:00 UTC.'
            WHERE channel_id=? AND source_kind='watch' AND status='pending'
              AND (video_id IS NULL OR video_id='' OR video_id<>?)
            """,
            (now, channel_id, video_id),
        )
        con.execute(
            "UPDATE watched_video_inbox SET status='skipped', updated_at=? "
            "WHERE channel_id=? AND status='queued' AND video_id IN "
            "(SELECT video_id FROM jobs WHERE channel_id=? AND source_kind='watch' AND status='skipped')",
            (now, channel_id, channel_id),
        )

    def _record_channel_post(
        self, con: sqlite3.Connection, channel_id: int, day: str, video_id: str
    ) -> bool:
        # Keep the first posted clip of each UTC day, even if its job is deleted later.
        changed = con.execute(
            "UPDATE source_channels SET last_post_utc_day=?, last_post_video_id=? "
            "WHERE id=? AND last_post_utc_day<?",
            (day, video_id, channel_id, day),
        ).rowcount
        if changed:
            self._skip_other_watch_videos(con, channel_id, video_id)
        return bool(changed)

    def record_job_upload(self, job_id: int, posted_at: datetime) -> bool:
        """Called on a confirmed TikTok part, including partial and manual uploads."""
        day = posted_at.astimezone(timezone.utc).date().isoformat()
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            job = con.execute(
                "SELECT j.*, COALESCE(j.channel_id, a.channel_id) AS effective_channel_id "
                "FROM jobs j JOIN accounts a ON a.id=j.account_id WHERE j.id=?", (int(job_id),)
            ).fetchone()
            if not job:
                return False
            group_id = self._group_for_job(con, dict(job))
            if group_id:
                return self._save_group_post(con, group_id, dict(job), day)
            if not job["effective_channel_id"]:
                return False
            return self._record_channel_post(con, job["effective_channel_id"], day, job["video_id"] or "")

    def _enforce_watch_day(self, con: sqlite3.Connection, channel_id: int, today: str) -> bool:
        """Skip other queued watch clips if this channel already posted today."""
        if self._channel_has_group(con, channel_id):
            return False  # Groups enforce a separate turn for each TikTok account.
        channel = con.execute(
            "SELECT last_post_utc_day, last_post_video_id FROM source_channels WHERE id=?",
            (channel_id,),
        ).fetchone()
        if not channel:
            return False
        if channel["last_post_utc_day"] == today:
            # A retry or crash recovery may have returned another clip to pending.
            self._skip_other_watch_videos(con, channel_id, channel["last_post_video_id"])
            return True

        # Existing installations and interrupted uploads may only have a manifest.
        jobs = con.execute(
            "SELECT id, video_id, output_dir FROM jobs WHERE channel_id=? AND output_dir<>'' ORDER BY id DESC",
            (channel_id,),
        )
        for job in jobs:
            info = post_status.read_manifest_upload_info(job["output_dir"])
            if info["job_id"] and info["job_id"] != job["id"]:
                continue
            posted_at = info["last_post_at"]
            if posted_at and posted_at.date().isoformat() == today:
                return self._record_channel_post(con, channel_id, today, job["video_id"] or "")
        return False

    def skip_posted_watch_jobs(self, *, enforce_group_daily: bool = True, resume_job_id: int | None = None) -> bool:
        """Recheck queued clips before showing confirmation prompts or starting a worker."""
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            self._retire_watch_pending(con, stale_only=True, except_id=resume_job_id)
            today = post_status.now_utc().date().isoformat()
            pending = con.execute(
                "SELECT DISTINCT channel_id FROM jobs WHERE source_kind='watch' "
                "AND status='pending' AND channel_id IS NOT NULL"
            ).fetchall()
            for row in pending:
                self._enforce_watch_day(con, row["channel_id"], today)
            if enforce_group_daily:
                self._prune_group_pending(con, today)
            return con.total_changes > 0

    def _watch_skip_reason(self, con: sqlite3.Connection, channel_id: int, video_id: str) -> str:
        today = post_status.now_utc().date().isoformat()
        if self._enforce_watch_day(con, channel_id, today):
            self._remember_skipped_video(con, channel_id, video_id, self._now())
            return "posted_today"
        skipped = con.execute(
            "SELECT 1 FROM watched_video_inbox WHERE channel_id=? AND video_id=? AND status='skipped' "
            "UNION ALL SELECT 1 FROM jobs WHERE channel_id=? AND video_id=? "
            "AND source_kind='watch' AND status='skipped' LIMIT 1",
            (channel_id, video_id, channel_id, video_id),
        ).fetchone()
        return "previously_skipped" if skipped else ""

    def _watch_recipients(self, con, channel, published_ts, *, stream_since=0, historical=False):
        accounts = self._accounts_for_source(con, channel["id"], active_only=True)
        if not accounts:
            return [], "no_active_account"
        if historical:
            return [], "history"
        if published_ts is None:
            return [], "unknown_publish_time"
        if published_ts < max(self._watch_since, stream_since, channel["watch_enabled_ts"]):
            return [], "before_watch"
        if int(post_status.now_utc().timestamp()) - published_ts > WATCH_MAX_DELAY_SEC:
            return [], "old_notification"
        accounts = [a for a in accounts if published_ts >= max(a["watch_assigned_ts"], channel["watch_joined_ts"])]
        if not accounts:
            return [], "before_assignment"
        return accounts, ""

    @staticmethod
    def _remember_skipped_video(con, channel_id, video_id, now):
        # The identity alone prevents a retry after reconnect, reassignment or restart.
        con.execute(
            "INSERT OR IGNORE INTO watched_video_inbox (channel_id,video_id,source_url,status,created_at,updated_at) "
            "VALUES (?,?,'','skipped',?,?)", (channel_id, video_id, now, now),
        )

    def add_watched_job(
        self,
        account_id: int,
        source_url: str,
        video_id: str,
        work_mode: str = "review",
        channel_id: int | None = None,
        title: str = "",
        *,
        published_ts: int | float | None = None,
    ) -> tuple[int | None, bool]:
        """Atomically queue one watched video per account and return `(job_id, created)`."""
        clean_video_id = str(video_id or "").strip()
        if not clean_video_id:
            raise ValueError("Video ID không được để trống cho job Canh.")
        now = self._now()
        ch_val = int(channel_id) if (channel_id is not None and int(channel_id) > 0) else None
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            if ch_val is None:
                account = con.execute("SELECT channel_id FROM accounts WHERE id=?", (account_id,)).fetchone()
                ch_val = account["channel_id"] if account else None
            channel = con.execute("SELECT * FROM source_channels WHERE id=?", (ch_val,)).fetchone()
            if not channel or self._watch_skip_reason(con, ch_val, clean_video_id):
                return None, False
            published_ts = _youtube_published_ts(published_ts)
            accounts, reason = self._watch_recipients(con, channel, published_ts)
            if reason:
                self._remember_skipped_video(con, ch_val, clean_video_id, now)
                return None, False
            if not any(a["id"] == int(account_id) for a in accounts):
                return None, False
            if con.execute("SELECT 1 FROM watched_video_inbox WHERE channel_id=? AND video_id=?",
                           (ch_val, clean_video_id)).fetchone():
                existing = con.execute("SELECT id FROM jobs WHERE account_id=? AND channel_id=? AND video_id=? "
                                       "AND source_kind='watch' AND status<>'skipped' LIMIT 1",
                                       (account_id, ch_val, clean_video_id)).fetchone()
                return (existing[0] if existing else None), False
            if not channel["watch_enabled"]:
                return None, False
            return self._insert_watched_job(
                con, int(account_id), source_url.strip(), clean_video_id, work_mode, ch_val, title, now,
                published_ts=published_ts,
            )

    def _insert_watched_job(
        self,
        con: sqlite3.Connection,
        account_id: int,
        source_url: str,
        video_id: str,
        work_mode: str,
        channel_id: int | None,
        title: str,
        now: str,
        superseded_ids: list[int] | None = None,
        *,
        published_ts: int | None = None,
    ) -> tuple[int | None, bool]:
        if channel_id and not self._group_watch_allowed(con, account_id, channel_id, video_id):
            return None, False
        existing, promoted = self._existing_job_for_watch(
            con, account_id, channel_id, video_id, work_mode, title, now
        )
        if existing is not None:
            if published_ts is not None and not existing.get("_outside_watch_scope"):
                con.execute(
                    "UPDATE jobs SET published_ts=? WHERE id=? AND source_kind='watch' AND published_ts IS NULL",
                    (published_ts, existing["id"]),
                )
            self._supersede_manual_pending_for_watch(con, existing, superseded_ids)
            return int(existing["id"]), promoted
        cur = con.execute(
            """
            INSERT OR IGNORE INTO jobs
                (account_id, channel_id, source_url, video_id, source_kind, queue_priority, work_mode, title,
                 status, owner_pid, created_at, updated_at, published_ts, watch_session)
            VALUES (?, ?, ?, ?, 'watch', 100, ?, ?, 'pending', 0, ?, ?, ?, ?)
            """,
            (account_id, channel_id, source_url, video_id, work_mode, str(title or ""), now, now, published_ts, self._watch_session),
        )
        if cur.rowcount == 1:
            inbox = con.execute("SELECT received_utc_day FROM watched_video_inbox WHERE channel_id=? AND video_id=?", (channel_id, video_id)).fetchone()
            self._stamp_group_job(con, cur.lastrowid, inbox[0] if inbox else None)
            watch_job = dict(con.execute("SELECT * FROM jobs WHERE id=?", (cur.lastrowid,)).fetchone())
            self._supersede_manual_pending_for_watch(con, watch_job, superseded_ids)
            return int(cur.lastrowid), True
        existing = con.execute(
            "SELECT id FROM jobs WHERE account_id=? AND video_id=? AND status<>'skipped'", (account_id, video_id)
        ).fetchone()
        return (int(existing["id"]) if existing else None), False

    def queue_watched_video(
        self, channel_id: int, video_id: str, source_url: str, title: str = "", *,
        published_ts: int | float | None = None, stream_since: int = 0, historical: bool = False,
    ) -> dict[str, Any]:
        """Decide once at receipt. Replays can fill missing timestamps but never create more jobs."""
        channel_id = int(channel_id)
        video_id = str(video_id or "").strip()
        source_url = str(source_url or "").strip()
        if not video_id or not source_url:
            raise ValueError("Video ID và link video là bắt buộc cho job Canh.")
        result = {"stored": False, "created": False, "waiting_for_account": False,
                  "jobs": [], "superseded_job_ids": [], "skip_reason": ""}
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            channel = con.execute("SELECT * FROM source_channels WHERE id=?", (channel_id,)).fetchone()
            if not channel or not channel["watch_enabled"]:
                return result
            reason = self._watch_skip_reason(con, channel_id, video_id)
            if reason:
                return dict(result, skip_reason=reason)

            published_ts = _youtube_published_ts(published_ts)
            inbox = con.execute(
                "SELECT id, status, published_ts FROM watched_video_inbox WHERE channel_id=? AND video_id=?",
                (channel_id, video_id),
            ).fetchone()
            now = self._now()
            if inbox:
                if inbox["status"] == "pending":
                    # An older window may have saved this notification before the upgrade.
                    con.execute("UPDATE watched_video_inbox SET status='skipped', updated_at=? WHERE id=?",
                                (now, inbox["id"]))
                    return dict(result, skip_reason="previously_skipped")
                if published_ts is not None and inbox["published_ts"] is None:
                    con.execute("UPDATE watched_video_inbox SET published_ts=? WHERE id=?",
                                (published_ts, inbox["id"]))
                    con.execute(
                        "UPDATE jobs SET published_ts=? WHERE channel_id=? AND video_id=? "
                        "AND source_kind='watch' AND published_ts IS NULL",
                        (published_ts, channel_id, video_id),
                    )
                return dict(result, stored=True, inbox_id=inbox["id"])

            accounts, reason = self._watch_recipients(
                con, channel, published_ts, stream_since=stream_since, historical=historical,
            )
            if reason:
                self._remember_skipped_video(con, channel_id, video_id, now)
                return dict(result, skip_reason=reason)

            cur = con.execute(
                "INSERT INTO watched_video_inbox "
                "(channel_id,video_id,source_url,title,status,created_at,updated_at,received_utc_day,published_ts) "
                "VALUES (?,?,?,?,'queued',?,?,?,?)",
                (channel_id, video_id, source_url, str(title or ""), now, now,
                 post_status.now_utc().date().isoformat(), published_ts),
            )
            result.update(stored=True, created=True, inbox_id=cur.lastrowid)
            work_mode = self._channel_view(con, channel)["config"]["work_mode"]
            blocked = 0
            for account in accounts:
                aid = int(account["id"])
                jid, created = self._insert_watched_job(
                    con, aid, source_url, video_id, work_mode, channel_id, str(title or ""), now,
                    result["superseded_job_ids"], published_ts=published_ts,
                )
                if created and jid is not None:
                    result["jobs"].append({"job_id": jid, "account_id": aid})
                elif jid is None:
                    blocked += 1
            if blocked == len(accounts):
                result["skip_reason"] = "group_posted_today"
            return result

    def release_watched_videos(self, channel_id: int | None = None) -> list[dict[str, Any]]:
        """Compatibility for callers of the old inbox API. Never turn a hold into a job."""
        with self._lock, self._connect() as con:
            con.execute(
                "UPDATE watched_video_inbox SET status='skipped', updated_at=? "
                "WHERE status='pending' AND (? IS NULL OR channel_id=?)",
                (self._now(), channel_id, channel_id),
            )
        return []

    def list_watched_video_inbox(
        self, channel_id: int | None = None, pending_only: bool = True
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as con:
            sql = "SELECT * FROM watched_video_inbox WHERE 1=1"
            params: list[Any] = []
            if pending_only:
                sql += " AND status='pending'"
            if channel_id is not None:
                sql += " AND channel_id=?"
                params.append(int(channel_id))
            sql += " ORDER BY id ASC"
            return [dict(row) for row in con.execute(sql, params).fetchall()]

    enqueue_job = add_job

    def list_jobs(
        self,
        account_id: int | None = None,
        limit: int = 200,
        queue_order: bool = False,
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as con:
            sql = (
                "SELECT j.*, a.name AS account_name, a.country AS account_country, "
                "CASE WHEN j.work_mode='action_story' THEN COALESCE(g.config_json,c.config_json) END AS channel_config_json, "
                "COALESCE(c.name, '') AS channel_name, COALESCE(c.youtube_url, '') AS channel_youtube_url "
                "FROM jobs j "
                "LEFT JOIN accounts a ON a.id = j.account_id "
                "LEFT JOIN source_channels c ON c.id = j.channel_id "
                "LEFT JOIN channel_groups g ON g.id = c.group_id "
                "WHERE 1=1"
            )
            params: list[Any] = []
            if account_id:
                sql += " AND j.account_id = ?"
                params.append(int(account_id))
            if queue_order:
                sql += (
                    " ORDER BY CASE "
                    "WHEN j.status IN ('rendering', 'uploading', 'rendering_uploading') THEN 0 "
                    "WHEN j.status='pending' THEN 1 ELSE 2 END ASC, "
                    "CASE WHEN j.status='pending' THEN j.queue_priority ELSE 0 END DESC, "
                    "CASE WHEN j.status='pending' THEN j.id ELSE 0 END ASC, j.id DESC LIMIT ?"
                )
            else:
                sql += " ORDER BY j.id DESC LIMIT ?"
            params.append(int(limit))
            return [dict(r) for r in con.execute(sql, params).fetchall()]

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as con:
            r = con.execute(
                "SELECT j.*, a.name AS account_name, COALESCE(c.name, '') AS channel_name "
                "FROM jobs j LEFT JOIN accounts a ON a.id = j.account_id "
                "LEFT JOIN source_channels c ON c.id = j.channel_id WHERE j.id = ?",
                (int(job_id),),
            ).fetchone()
            return dict(r) if r else None

    def delete_job(self, job_id: int) -> None:
        with self._lock, self._connect() as con:
            con.execute("DELETE FROM jobs WHERE id = ?", (int(job_id),))

    def recover_orphaned_jobs(self) -> int:
        recovered = 0
        with self._lock, self._connect() as con:
            rows = con.execute(
                "SELECT id, owner_pid FROM jobs WHERE status IN ('rendering', 'uploading', 'rendering_uploading')"
            ).fetchall()
            for r in rows:
                pid = int(r["owner_pid"] or 0)
                if not _pid_alive(pid):
                    con.execute(
                        "UPDATE jobs SET status='pending', owner_pid=0, updated_at=? WHERE id=?",
                        (self._now(), int(r["id"])),
                    )
                    recovered += 1
        return recovered

    def mark_capcut_completed(self, job_id: int, account_id: int, output_dir: str, *,
                              title: str | None = None, hashtags: str | None = None) -> bool:
        """Save a verified draft and its UTC completion together, without recording an upload."""
        if not post_status.is_capcut_draft(output_dir):
            raise ValueError("Chưa xuất đủ tệp dự án CapCut. Hãy kiểm tra thư mục xuất.")
        with self._lock, self._connect() as con:
            completed = post_status.now_utc()
            cur = con.execute(
                "UPDATE jobs SET status='completed', owner_pid=0, error_msg='', output_dir=?, "
                "title=COALESCE(?,title), hashtags=COALESCE(?,hashtags), "
                "mp4_parts_json='[]', capcut_exported_at=?, completed_ts=?, updated_at=? "
                "WHERE id=? AND account_id=? AND status='rendering' AND owner_pid=?",
                (str(output_dir), title, hashtags, completed.isoformat(), int(completed.timestamp()), self._now(),
                 int(job_id), int(account_id), os.getpid()),
            )
            return cur.rowcount == 1

    def mark_job_completed_strict(self, job_id: int, account_id: int, output_dir: str) -> bool:
        with self._lock, self._connect() as con:
            cur = con.execute(
                """
                UPDATE jobs SET status='completed', owner_pid=0, error_msg='', updated_at=?,
                    completed_ts=CASE WHEN status='completed' AND completed_ts IS NOT NULL THEN completed_ts ELSE ? END
                WHERE id=? AND account_id=? AND output_dir=?
                """,
                (self._now(), int(post_status.now_utc().timestamp()), int(job_id), int(account_id), str(output_dir)),
            )
            return cur.rowcount == 1

    def claim_next_pending_job(
        self, owner_pid: int, source_kind: str | None = None, deferred_accounts: set[int] | None = None,
        *, allowed_job_ids: set[int] | None = None, deferred_job_ids: set[int] | None = None,
        enforce_group_daily: bool = True, preview_only: bool = False,
    ) -> dict[str, Any] | None:
        """Preview uses the same queue rules, rolling back skips and group reservations too."""
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            sql = "SELECT * FROM jobs WHERE status='pending'"
            params: list[Any] = []
            if allowed_job_ids is not None:
                if not allowed_job_ids:
                    return None
                placeholders = ",".join("?" for _ in allowed_job_ids)
                sql += f" AND id IN ({placeholders})"
                params.extend(sorted(allowed_job_ids))
            if deferred_job_ids:
                placeholders = ",".join("?" for _ in deferred_job_ids)
                sql += f" AND id NOT IN ({placeholders})"
                params.extend(sorted(deferred_job_ids))
            if source_kind:
                sql += " AND source_kind=?"
                params.append(str(source_kind))
            if deferred_accounts:
                placeholders = ",".join("?" for _ in deferred_accounts)
                sql += f" AND account_id NOT IN ({placeholders})"
                params.extend(deferred_accounts)
            sql += " ORDER BY queue_priority DESC, id ASC"
            today = post_status.now_utc().date().isoformat()
            result = None
            for row in con.execute(sql, params).fetchall():
                resume = False
                if row["source_kind"] == "watch":
                    # Only a deliberate single-job resume may reuse a consumed session.
                    # Prefetch and the regular mixed worker apply the same checks as Auto-Up.
                    resume = source_kind is None and allowed_job_ids == {row["id"]} and (
                        row["output_dir"] or self._watch_job_has_posted_parts(con, dict(row))
                    )
                    if not resume:
                        if row["watch_session"] != self._watch_session or not con.execute(
                            "SELECT 1 FROM accounts a JOIN source_channels c ON c.id=? "
                            "WHERE a.id=? AND a.status='active' AND c.watch_enabled=1 "
                            "AND (a.channel_id=c.id OR a.group_id=c.group_id)",
                            (row["channel_id"], row["account_id"]),
                        ).fetchone():
                            self._retire_watch_job(con, dict(row))
                            continue
                        self._enforce_watch_day(con, row["channel_id"], today)
                        self._supersede_manual_pending_for_watch(con, dict(row))
                if enforce_group_daily and not self._claim_group_turn(con, dict(row), today):
                    continue
                # Only claim a clip if it survived the day check. Otherwise try the next channel.
                claimed = con.execute(
                    "UPDATE jobs SET status='rendering', owner_pid=?, error_msg='', updated_at=?, watch_session='' "
                    "WHERE id=? AND status='pending'",
                    (int(owner_pid), self._now(), row["id"]),
                )
                if claimed.rowcount:
                    result = dict(row)
                    if resume:
                        result["_watch_upload_only"] = True
                    break
            if preview_only:
                con.rollback()
            elif result:
                result.update(status="rendering", owner_pid=int(owner_pid))
            return result

    def update_job_stage(
        self,
        job_id: int,
        status: str,
        output_dir: str | None = None,
        title: str | None = None,
        hashtags: str | None = None,
        mp4_parts: list[str] | None = None,
        error_msg: str | None = None,
        owner_pid: int | None = None,
    ) -> None:
        fields = ["status=?", "updated_at=?", "watch_session=''"]
        params: list[Any] = [status, self._now()]
        if status == "completed":
            # Restoring a cancelled resume must preserve the original completion time.
            fields.append("completed_ts=COALESCE(completed_ts, ?)")
            params.append(int(post_status.now_utc().timestamp()))
        if output_dir is not None:
            fields.append("output_dir=?")
            params.append(str(output_dir))
        if title is not None:
            fields.append("title=?")
            params.append(str(title))
        if hashtags is not None:
            fields.append("hashtags=?")
            params.append(str(hashtags))
        if mp4_parts is not None:
            fields.append("mp4_parts_json=?")
            params.append(json.dumps(mp4_parts, ensure_ascii=False))
        if error_msg is not None:
            fields.append("error_msg=?")
            params.append(str(error_msg)[:1000])
        if owner_pid is not None:
            fields.append("owner_pid=?")
            params.append(int(owner_pid))
        params.append(int(job_id))
        with self._lock, self._connect() as con:
            con.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id=?", params)

    def retry_failed_jobs(self) -> int:
        with self._lock, self._connect() as con:
            cur = con.execute(
                "UPDATE jobs SET status='pending', owner_pid=0, error_msg='', updated_at=? "
                "WHERE status='failed' AND source_kind<>'watch'",
                (self._now(),),
            )
            return cur.rowcount
