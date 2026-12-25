"""SQLite WAL Database Manager for ReviewVideo Pro V2.

Keep the runtime implementation under core. Installed updaters preserve the
entire data directory, including old copies of data/bkt_db.py.

Channel settings history is stored in channel_config_history alongside the main tables:
1. `source_channels`: YouTube Source Channels Pool (e.g. 10 channels — 3 assigned to active BKT accounts, 7 backup).
   Each YouTube channel owns ONE complete reusable Motif (`config_json`: full ReviewVideo V1 modes + CapCut Frame/HDR/Sub).
2. `accounts`: TikTok BKT accounts (`name`, `gpm_profile_id`, `country`, sticky `vpn_location`, `channel_id` -> assigned YouTube channel).
   Swapping a BKT account to a backup YouTube channel takes 1 click and inherits the new channel's full Motif!
3. `jobs`: Render & Streaming Auto-Up queue with PID-verified crash recovery and strict `job_id + account_id + output_dir` completion.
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


DEFAULT_PART_DELAY_SEC = 5      # Giãn cách mặc định giữa các Part khi Auto-Up TikTok


DEFAULT_FRAME_SUB_CONFIG: dict[str, Any] = {
    "aspect_ratio": "9:16",          # 9:16 | 3:4 | 4:3 | 4:5 | 1:1 | 16:9
    "canvas_width": 1080,
    "canvas_height": 1920,
    "bg_mode": "blur",               # blur | color | style | image | black
    "bg_color": "#0B0F17",
    "bg_blur_strength": 24,          # 4..80
    "bg_style": "neon_purple",       # 12 built-in CapCut-style canvas templates
    "bg_image_path": "",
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
    "work_mode": "review",           # review | condense | documentary
    "country_locale": "en-US",
    "voice_provider": "capcut",      # capcut | gptsovits
    "voice_id": "DiT_en_female_jessie",
    "auto_voice_by_ai": True,
    "duration_percent": 30,
    "auto_channel_extra_count": 0,   # Review V1: Gom ngẫu nhiên +N video cùng kênh (0 = Tắt)
    "split_parts": 2,                # 0 = no split, 2..6 parts (strictly >= 70s/part BKT safe)
    "final_speed": 1.20,
    "final_volume_pct": 1000,
    "keep_original_audio": False,    # OFF by default
    "original_audio_volume_pct": 15,
    "hook_placement": "middle_only", # none | start_only | middle_only | start_and_middle (4 chuẩn Review V1)
    "title_style": "",               # empty = auto | question | shock | story | custom
    "title_custom_prompt": "",
    "subtitle_mode": "original",     # original | translate | off (for condense mode)
    "part_delay_sec": DEFAULT_PART_DELAY_SEC,  # delay between consecutive Parts during Auto-Up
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
    # Giữ cả giá trị 8 giây đã lưu ở các phiên bản cũ.
    try:
        delay_v = int(cfg.get("part_delay_sec") or DEFAULT_PART_DELAY_SEC)
    except (TypeError, ValueError):
        delay_v = DEFAULT_PART_DELAY_SEC
    cfg["part_delay_sec"] = max(2, min(120, delay_v))
    ar = str(cfg["frame_sub"].get("aspect_ratio") or "9:16")
    w, h = ASPECT_RATIO_MAP.get(ar, (1080, 1920))
    cfg["frame_sub"]["canvas_width"] = w
    cfg["frame_sub"]["canvas_height"] = h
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


class BKTDatabase:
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

            job_cols = {r[1] for r in con.execute("PRAGMA table_info(jobs)").fetchall()}
            if "channel_id" not in job_cols:
                con.execute("ALTER TABLE jobs ADD COLUMN channel_id INTEGER DEFAULT NULL")
            channel_cols = {r[1] for r in con.execute("PRAGMA table_info(source_channels)").fetchall()}
            for name, declaration in (
                ("vps_channel_id", "TEXT DEFAULT ''"),
                ("watch_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("last_post_utc_day", "TEXT NOT NULL DEFAULT ''"),
                ("last_post_video_id", "TEXT NOT NULL DEFAULT ''"),
            ):
                if name not in channel_cols:
                    con.execute(f"ALTER TABLE source_channels ADD COLUMN {name} {declaration}")
            for name, declaration in (
                ("video_id", "TEXT DEFAULT ''"),
                ("source_kind", "TEXT NOT NULL DEFAULT 'manual'"),
                ("queue_priority", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if name not in job_cols:
                    con.execute(f"ALTER TABLE jobs ADD COLUMN {name} {declaration}")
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
                "LEFT JOIN accounts a ON a.channel_id = c.id AND a.status != 'paused' "
                "WHERE 1=1"
            )
            params: list[Any] = []
            if search.strip():
                q = f"%{search.strip()}%"
                sql += " AND (c.name LIKE ? OR c.youtube_url LIKE ? OR c.notes LIKE ?)"
                params.extend([q, q, q])
            sql += " GROUP BY c.id ORDER BY c.id ASC"
            rows = con.execute(sql, params).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                try:
                    d["config"] = merge_account_config(json.loads(d.get("config_json") or "{}"))
                except Exception:
                    d["config"] = merge_account_config({})
                out.append(d)
            return out

    def get_channel(self, channel_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as con:
            r = con.execute("SELECT * FROM source_channels WHERE id = ?", (int(channel_id),)).fetchone()
            if not r:
                return None
            d = dict(r)
            try:
                d["config"] = merge_account_config(json.loads(d.get("config_json") or "{}"))
            except Exception:
                d["config"] = merge_account_config({})
            return d

    def set_channel_watch(self, channel_id: int, enabled: bool) -> bool:
        """Persist whether this local YouTube channel is watched by V2."""
        with self._lock, self._connect() as con:
            cur = con.execute(
                "UPDATE source_channels SET watch_enabled=?, updated_at=? WHERE id=?",
                (1 if enabled else 0, self._now(), int(channel_id)),
            )
            return cur.rowcount == 1

    def set_vps_channel_id(self, channel_id: int, vps_channel_id: str) -> bool:
        with self._lock, self._connect() as con:
            cur = con.execute(
                "UPDATE source_channels SET vps_channel_id=?, updated_at=? WHERE id=?",
                (str(vps_channel_id or "").strip(), self._now(), int(channel_id)),
            )
            return cur.rowcount == 1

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
            item = dict(row)
            try:
                item["config"] = merge_account_config(json.loads(item.get("config_json") or "{}"))
            except Exception:
                item["config"] = merge_account_config({})
            return item

    def list_watched_channels(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as con:
            rows = con.execute(
                "SELECT * FROM source_channels WHERE watch_enabled=1 ORDER BY id ASC"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                try:
                    item["config"] = merge_account_config(json.loads(item.get("config_json") or "{}"))
                except Exception:
                    item["config"] = merge_account_config({})
                out.append(item)
            return out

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
                "SELECT config_json FROM source_channels ORDER BY updated_at DESC, id DESC LIMIT 1"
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
                "UPDATE jobs SET work_mode=?, updated_at=? WHERE channel_id=? AND status='pending'",
                (str(work_mode or "review").strip(), self._now(), int(channel_id)),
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
            rows = con.execute(
                "SELECT * FROM accounts WHERE channel_id = ? AND status != 'paused' ORDER BY id ASC",
                (int(channel_id),),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                try:
                    d["config"] = merge_account_config(json.loads(d.get("config_json") or "{}"))
                except Exception:
                    d["config"] = merge_account_config({})
                out.append(d)
            return out

    def find_active_accounts_for_channel(self, channel_id: int) -> list[dict[str, Any]]:
        """Return only currently active TikTok accounts assigned to a source channel."""
        with self._lock, self._connect() as con:
            rows = con.execute(
                "SELECT * FROM accounts WHERE channel_id=? AND status='active' ORDER BY id ASC",
                (int(channel_id),),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                try:
                    item["config"] = merge_account_config(json.loads(item.get("config_json") or "{}"))
                except Exception:
                    item["config"] = merge_account_config({})
                out.append(item)
            return out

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
                sql += " AND (a.name LIKE ? OR a.gpm_profile_id LIKE ? OR a.country LIKE ? OR a.vpn_location LIKE ? OR COALESCE(c.name,'') LIKE ?)"
                params.extend([q, q, q, q, q])
            sql += " ORDER BY a.id ASC"
            rows = con.execute(sql, params).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                try:
                    d["config"] = merge_account_config(json.loads(d.get("config_json") or "{}"))
                except Exception:
                    d["config"] = merge_account_config({})
                out.append(d)
            return out

    def get_account(self, account_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as con:
            r = con.execute(
                "SELECT a.*, c.name AS channel_name, c.youtube_url AS channel_youtube_url "
                "FROM accounts a LEFT JOIN source_channels c ON c.id = a.channel_id WHERE a.id = ?",
                (int(account_id),),
            ).fetchone()
            if not r:
                return None
            d = dict(r)
            # Effective config inherits from assigned YouTube Source Channel Motif if assigned!
            if d.get("channel_id"):
                ch = self.get_channel(int(d["channel_id"]))
                if ch:
                    d["config"] = ch["config"]
                    return d
            try:
                d["config"] = merge_account_config(json.loads(d.get("config_json") or "{}"))
            except Exception:
                d["config"] = merge_account_config({})
            return d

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
            if account_id:
                con.execute(
                    """
                    UPDATE accounts
                    SET name=?, gpm_profile_id=?, country=?, vpn_location=?, channel_id=?, source_channels=?,
                        proxy_or_vpn=?, status=?, schedule_days=0, notes=?, config_json=?, updated_at=?
                    WHERE id=?
                    """,
                    (
                        clean_name, gpm_profile_id.strip(), country.strip() or "US",
                        clean_vpn, ch_id_val, source_channels.strip(),
                        proxy_or_vpn.strip(), status.strip() or "active",
                        notes.strip(), cfg_str, now, int(account_id),
                    ),
                )
                return int(account_id)
            cur = con.execute(
                """
                INSERT INTO accounts
                (name, gpm_profile_id, country, vpn_location, channel_id, source_channels, proxy_or_vpn, status, schedule_days, notes, config_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    clean_name, gpm_profile_id.strip(), country.strip() or "US",
                    clean_vpn, ch_id_val, source_channels.strip(),
                    proxy_or_vpn.strip(), status.strip() or "active",
                    notes.strip(), cfg_str, now, now,
                ),
            )
            return int(cur.lastrowid)

    def assign_channel_to_account(self, account_id: int, channel_id: int | None) -> None:
        """1-click swap/assign a YouTube Source Channel Motif to a BKT TikTok account."""
        ch_val = int(channel_id) if (channel_id is not None and int(channel_id) > 0) else None
        with self._lock, self._connect() as con:
            con.execute(
                "UPDATE accounts SET channel_id=?, updated_at=? WHERE id=?",
                (ch_val, self._now(), int(account_id)),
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
        now = self._now()
        ch_val = int(channel_id) if (channel_id is not None and int(channel_id) > 0) else None
        with self._lock, self._connect() as con:
            cur = con.execute(
                """
                INSERT INTO jobs (account_id, channel_id, source_url, video_id, source_kind, queue_priority, work_mode, title, status, owner_pid, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)
                """,
                (int(account_id), ch_val, source_url.strip(), str(video_id or "").strip(), str(source_kind or "manual"), int(queue_priority), work_mode, str(title or ""), now, now),
            )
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
                "SELECT COALESCE(j.channel_id, a.channel_id) AS channel_id, j.video_id "
                "FROM jobs j JOIN accounts a ON a.id=j.account_id WHERE j.id=?", (int(job_id),)
            ).fetchone()
            if not job or not job["channel_id"]:
                return False
            return self._record_channel_post(con, job["channel_id"], day, job["video_id"] or "")

    def _enforce_watch_day(self, con: sqlite3.Connection, channel_id: int, today: str) -> bool:
        """Skip other queued watch clips if this channel already posted today."""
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

    def skip_posted_watch_jobs(self) -> bool:
        """Recheck queued clips before showing confirmation prompts or starting a worker."""
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            today = post_status.now_utc().date().isoformat()
            pending = con.execute(
                "SELECT DISTINCT channel_id FROM jobs WHERE source_kind='watch' "
                "AND status='pending' AND channel_id IS NOT NULL"
            ).fetchall()
            for row in pending:
                self._enforce_watch_day(con, row["channel_id"], today)
            return con.total_changes > 0

    def _watch_skip_reason(self, con: sqlite3.Connection, channel_id: int, video_id: str) -> str:
        today = post_status.now_utc().date().isoformat()
        if self._enforce_watch_day(con, channel_id, today):
            # Store only the ID so reconnecting tomorrow cannot replay a skipped notification.
            now = self._now()
            con.execute(
                "INSERT OR IGNORE INTO watched_video_inbox "
                "(channel_id, video_id, source_url, status, created_at, updated_at) "
                "VALUES (?, ?, '', 'skipped', ?, ?)",
                (channel_id, video_id, now, now),
            )
            return "posted_today"
        skipped = con.execute(
            "SELECT 1 FROM watched_video_inbox WHERE channel_id=? AND video_id=? AND status='skipped' "
            "UNION ALL SELECT 1 FROM jobs WHERE channel_id=? AND video_id=? "
            "AND source_kind='watch' AND status='skipped' LIMIT 1",
            (channel_id, video_id, channel_id, video_id),
        ).fetchone()
        return "previously_skipped" if skipped else ""

    def add_watched_job(
        self,
        account_id: int,
        source_url: str,
        video_id: str,
        work_mode: str = "review",
        channel_id: int | None = None,
        title: str = "",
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
            if ch_val and self._watch_skip_reason(con, ch_val, clean_video_id):
                return None, False
            return self._insert_watched_job(
                con, int(account_id), source_url.strip(), clean_video_id, work_mode, ch_val, title, now
            )

    @staticmethod
    def _insert_watched_job(
        con: sqlite3.Connection,
        account_id: int,
        source_url: str,
        video_id: str,
        work_mode: str,
        channel_id: int | None,
        title: str,
        now: str,
    ) -> tuple[int | None, bool]:
        cur = con.execute(
            """
            INSERT OR IGNORE INTO jobs
                (account_id, channel_id, source_url, video_id, source_kind, queue_priority, work_mode, title, status, owner_pid, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'watch', 100, ?, ?, 'pending', 0, ?, ?)
            """,
            (account_id, channel_id, source_url, video_id, work_mode, str(title or ""), now, now),
        )
        if cur.rowcount == 1:
            return int(cur.lastrowid), True
        existing = con.execute(
            "SELECT id FROM jobs WHERE account_id=? AND video_id=? AND status<>'skipped'", (account_id, video_id)
        ).fetchone()
        return (int(existing["id"]) if existing else None), False

    def queue_watched_video(
        self, channel_id: int, video_id: str, source_url: str, title: str = ""
    ) -> dict[str, Any]:
        """Store a watched video and queue it for active accounts, or retain it in the inbox."""
        clean_video_id = str(video_id or "").strip()
        clean_url = str(source_url or "").strip()
        if not clean_video_id or not clean_url:
            raise ValueError("Video ID và link video là bắt buộc cho job Canh.")
        now = self._now()
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            channel = con.execute(
                "SELECT id, watch_enabled, config_json FROM source_channels WHERE id=?",
                (int(channel_id),),
            ).fetchone()
            if not channel or not int(channel["watch_enabled"] or 0):
                return {"stored": False, "waiting_for_account": False, "jobs": []}
            reason = self._watch_skip_reason(con, int(channel_id), clean_video_id)
            if reason:
                return {"stored": False, "waiting_for_account": False, "jobs": [], "skip_reason": reason}

            cur = con.execute(
                """
                INSERT OR IGNORE INTO watched_video_inbox
                    (channel_id, video_id, source_url, title, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'pending', ?, ?)
                """,
                (int(channel_id), clean_video_id, clean_url, str(title or ""), now, now),
            )
            inbox = con.execute(
                "SELECT * FROM watched_video_inbox WHERE channel_id=? AND video_id=?",
                (int(channel_id), clean_video_id),
            ).fetchone()
            if not inbox:
                return {"stored": False, "waiting_for_account": False, "jobs": []}
            accounts = con.execute(
                "SELECT id FROM accounts WHERE channel_id=? AND status='active' ORDER BY id ASC",
                (int(channel_id),),
            ).fetchall()
            if not accounts:
                return {
                    "stored": True,
                    "created": cur.rowcount == 1,
                    "inbox_id": int(inbox["id"]),
                    "waiting_for_account": inbox["status"] == "pending",
                    "jobs": [],
                }

            try:
                work_mode = str(json.loads(channel["config_json"] or "{}").get("work_mode") or "review")
            except Exception:
                work_mode = "review"
            jobs: list[dict[str, Any]] = []
            for account in accounts:
                aid = int(account["id"])
                jid, created = self._insert_watched_job(
                    con, aid, str(inbox["source_url"]), clean_video_id, work_mode, int(channel_id),
                    str(inbox["title"] or ""), now,
                )
                if created and jid is not None:
                    jobs.append({"job_id": jid, "account_id": aid})
            con.execute(
                "UPDATE watched_video_inbox SET status='queued', updated_at=? WHERE id=?",
                (now, int(inbox["id"])),
            )
            return {
                "stored": True,
                "created": cur.rowcount == 1,
                "inbox_id": int(inbox["id"]),
                "waiting_for_account": False,
                "jobs": jobs,
            }

    def release_watched_videos(self, channel_id: int | None = None) -> list[dict[str, Any]]:
        """Release pending inbox videos to active Nick accounts in one DB transaction."""
        now = self._now()
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            sql = (
                "SELECT i.*, c.config_json FROM watched_video_inbox i "
                "JOIN source_channels c ON c.id=i.channel_id "
                "WHERE i.status='pending' AND c.watch_enabled=1"
            )
            params: list[Any] = []
            if channel_id is not None:
                sql += " AND i.channel_id=?"
                params.append(int(channel_id))
            sql += " ORDER BY i.id ASC"
            inbox_rows = con.execute(sql, params).fetchall()
            today = post_status.now_utc().date().isoformat()
            posted = {
                cid for cid in {row["channel_id"] for row in inbox_rows}
                if self._enforce_watch_day(con, cid, today)
            }
            released: list[dict[str, Any]] = []
            for inbox in inbox_rows:
                if inbox["channel_id"] in posted:
                    continue
                accounts = con.execute(
                    "SELECT id FROM accounts WHERE channel_id=? AND status='active' ORDER BY id ASC",
                    (int(inbox["channel_id"]),),
                ).fetchall()
                if not accounts:
                    continue
                try:
                    work_mode = str(json.loads(inbox["config_json"] or "{}").get("work_mode") or "review")
                except Exception:
                    work_mode = "review"
                for account in accounts:
                    aid = int(account["id"])
                    jid, created = self._insert_watched_job(
                        con, aid, str(inbox["source_url"]), str(inbox["video_id"]), work_mode,
                        int(inbox["channel_id"]), str(inbox["title"] or ""), now,
                    )
                    if created and jid is not None:
                        released.append({
                            "job_id": jid,
                            "account_id": aid,
                            "channel_id": int(inbox["channel_id"]),
                            "video_id": str(inbox["video_id"]),
                        })
                con.execute(
                    "UPDATE watched_video_inbox SET status='queued', updated_at=? WHERE id=?",
                    (now, int(inbox["id"])),
                )
            return released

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
                "COALESCE(c.name, '') AS channel_name, COALESCE(c.youtube_url, '') AS channel_youtube_url "
                "FROM jobs j "
                "LEFT JOIN accounts a ON a.id = j.account_id "
                "LEFT JOIN source_channels c ON c.id = j.channel_id "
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

    def mark_job_completed_strict(self, job_id: int, account_id: int, output_dir: str) -> bool:
        with self._lock, self._connect() as con:
            cur = con.execute(
                """
                UPDATE jobs SET status='completed', owner_pid=0, error_msg='', updated_at=?
                WHERE id=? AND account_id=? AND output_dir=?
                """,
                (self._now(), int(job_id), int(account_id), str(output_dir)),
            )
            return cur.rowcount == 1

    def claim_next_pending_job(
        self, owner_pid: int, source_kind: str | None = None, deferred_accounts: set[int] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            sql = "SELECT * FROM jobs WHERE status='pending'"
            params: list[Any] = []
            if source_kind:
                sql += " AND source_kind=?"
                params.append(str(source_kind))
            if deferred_accounts:
                placeholders = ",".join("?" for _ in deferred_accounts)
                sql += f" AND account_id NOT IN ({placeholders})"
                params.extend(deferred_accounts)
            sql += " ORDER BY queue_priority DESC, id ASC LIMIT 1"
            today = post_status.now_utc().date().isoformat()
            while True:
                row = con.execute(sql, params).fetchone()
                if not row:
                    return None
                if row["source_kind"] == "watch" and row["channel_id"]:
                    self._enforce_watch_day(con, row["channel_id"], today)
                # Only claim a clip if it survived the day check. Otherwise try the next channel.
                claimed = con.execute(
                    "UPDATE jobs SET status='rendering', owner_pid=?, error_msg='', updated_at=? "
                    "WHERE id=? AND status='pending'",
                    (int(owner_pid), self._now(), row["id"]),
                )
                if claimed.rowcount:
                    break
            d = dict(row)
            d["status"] = "rendering"
            d["owner_pid"] = int(owner_pid)
            return d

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
        fields = ["status=?", "updated_at=?"]
        params: list[Any] = [status, self._now()]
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
                "UPDATE jobs SET status='pending', owner_pid=0, error_msg='', updated_at=? WHERE status='failed'",
                (self._now(),),
            )
            return cur.rowcount
