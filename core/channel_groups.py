"""Multiple YouTube sources share one TikTok account and one Motif per group."""
from __future__ import annotations

import json
from contextlib import nullcontext

from core import post_status


class ChannelGroupsMixin:
    def _init_group_schema(self, con):
        con.executescript("""
            CREATE TABLE IF NOT EXISTS channel_groups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                config_json TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS group_daily_sources (
                group_id INTEGER NOT NULL REFERENCES channel_groups(id) ON DELETE CASCADE,
                account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
                utc_day TEXT NOT NULL, video_key TEXT NOT NULL, job_id INTEGER,
                state TEXT NOT NULL, updated_at TEXT NOT NULL,
                PRIMARY KEY(group_id, account_id, utc_day)
            );
        """)
        for table, name, declaration in (
            ("channel_groups", "display_channel_id", "INTEGER"),
            ("source_channels", "group_id", "INTEGER REFERENCES channel_groups(id) ON DELETE SET NULL"),
            ("source_channels", "watch_joined_ts", "INTEGER NOT NULL DEFAULT 0"),
            ("accounts", "group_id", "INTEGER REFERENCES channel_groups(id) ON DELETE SET NULL"),
            ("jobs", "group_id", "INTEGER REFERENCES channel_groups(id) ON DELETE SET NULL"),
            ("jobs", "received_utc_day", "TEXT NOT NULL DEFAULT ''"),
            ("watched_video_inbox", "received_utc_day", "TEXT NOT NULL DEFAULT ''"),
        ):
            if name not in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")
        con.execute("CREATE INDEX IF NOT EXISTS idx_channel_group ON source_channels(group_id)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_account_group ON accounts(group_id)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_job_group_account ON jobs(group_id, account_id)")
        # Existing invalid assignments stay untouched so the owner can resolve
        # them explicitly. Valid databases enforce the single-account rule in SQL.
        if not con.execute("SELECT group_id FROM accounts WHERE group_id IS NOT NULL GROUP BY group_id HAVING COUNT(*)>1 LIMIT 1").fetchone():
            con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_single_tiktok_per_youtube_group ON accounts(group_id) WHERE group_id IS NOT NULL")

    @staticmethod
    def _decode_config(raw):
        from core.bkt_db import merge_account_config
        try:
            return merge_account_config(json.loads(raw or "{}"))
        except (TypeError, ValueError):
            return merge_account_config({})

    def _channel_view(self, con, row):
        item = dict(row)
        group = con.execute("SELECT * FROM channel_groups WHERE id=?", (item.get("group_id"),)).fetchone()
        item["group_name"] = group["name"] if group else ""
        item["config"] = self._decode_config(group["config_json"] if group else item.get("config_json"))
        if group:
            item["config_json"] = group["config_json"]
        return item

    def _account_view(self, con, row):
        item = dict(row)
        group = con.execute("SELECT * FROM channel_groups WHERE id=?", (item.get("group_id"),)).fetchone()
        item["group_name"] = group["name"] if group else ""
        if group:
            members = con.execute("SELECT id, name FROM source_channels WHERE group_id=? ORDER BY id", (group["id"],)).fetchall()
            item["channel_name"] = f"{group['name']} ({len(members)} kênh)"
            item["channel_youtube_url"] = ""
            item["channel_ids"] = [r["id"] for r in members]
            item["config"] = self._decode_config(group["config_json"])
        elif item.get("channel_id"):
            channel = con.execute("SELECT * FROM source_channels WHERE id=?", (item["channel_id"],)).fetchone()
            item["config"] = self._channel_view(con, channel)["config"] if channel else self._decode_config(item.get("config_json"))
            item["channel_ids"] = [item["channel_id"]]
        else:
            item["config"] = self._decode_config(item.get("config_json"))
            item["channel_ids"] = []
        return item

    def list_channel_groups(self):
        with self._lock, self._connect() as con:
            return [self._group_view(con, r) for r in con.execute("SELECT * FROM channel_groups ORDER BY id")]

    def _group_view(self, con, row):
        item = dict(row)
        item["config"] = self._decode_config(item["config_json"])
        item["members"] = [dict(r) for r in con.execute("SELECT id, name, youtube_url FROM source_channels WHERE group_id=? ORDER BY id", (item["id"],))]
        item["accounts"] = [dict(r) for r in con.execute("SELECT id, name FROM accounts WHERE group_id=? ORDER BY id", (item["id"],))]
        return item

    def get_channel_group(self, group_id):
        with self._lock, self._connect() as con:
            row = con.execute("SELECT * FROM channel_groups WHERE id=?", (int(group_id),)).fetchone()
            return self._group_view(con, row) if row else None

    def save_channel_group(self, name, channel_ids, *, base_channel_id=None, group_id=None, move_assigned=False, new_urls=(), _connection=None):
        """Save atomically. Member configs stay intact for restoration on removal."""
        clean_name = str(name).strip()
        ids = set(int(i) for i in channel_ids)
        if not clean_name:
            raise ValueError("Hãy nhập tên nhóm.")
        with self._lock, (nullcontext(_connection) if _connection is not None else self._connect()) as con:
            if _connection is None:
                con.execute("BEGIN IMMEDIATE")
            old = con.execute("SELECT * FROM channel_groups WHERE id=?", (group_id,)).fetchone() if group_id else None
            if group_id and not old:
                raise ValueError("Nhóm không còn tồn tại.")
            base = con.execute("SELECT * FROM source_channels WHERE id=?", (base_channel_id,)).fetchone() if base_channel_id else None
            if not old and (not base or base["id"] not in ids):
                raise ValueError("Chọn kênh đã có Motip để tạo nhóm.")
            config_json = old["config_json"] if old else base["config_json"]
            # Validate every pasted URL before writing any member or assignment.
            from core.channel_avatar import normalize_youtube_channel_input
            urls = []
            for url in new_urls:
                url = str(url).strip()
                if not url:
                    continue
                normalized = normalize_youtube_channel_input(url)
                if not (normalized.get("handle") or normalized.get("channel_id")):
                    raise ValueError(f"Không nhận diện được kênh từ {url}.")
                urls.append(normalized)
            for normalized in urls:
                target = normalized["channel_url"]
                existing = next((r for r in con.execute("SELECT id,youtube_url FROM source_channels")
                                 if normalize_youtube_channel_input(r["youtube_url"])["channel_url"].rstrip('/').casefold() == target.rstrip('/').casefold()), None)
                if existing:
                    ids.add(existing["id"])
                    continue
                label = normalized.get("handle") or normalized.get("channel_id")
                unique, suffix = label, 1
                while con.execute("SELECT 1 FROM source_channels WHERE name=?", (unique,)).fetchone():
                    suffix += 1
                    unique = f"{label} ({suffix})"
                now = self._now()
                cur = con.execute("INSERT INTO source_channels(name,youtube_url,config_json,created_at,updated_at) VALUES (?,?,?,?,?)", (unique, target, config_json, now, now))
                ids.add(cur.lastrowid)
            if not ids:
                raise ValueError("Nhóm cần ít nhất một kênh.")
            placeholders = ','.join('?' for _ in ids)
            members = con.execute(f"SELECT * FROM source_channels WHERE id IN ({placeholders})", sorted(ids)).fetchall()
            if len(members) != len(ids):
                raise ValueError("Có kênh đã bị xóa. Hãy mở lại nhóm.")
            for member in members:
                if member["group_id"] and member["group_id"] != group_id:
                    raise ValueError(f"Kênh {member['name']} đang ở nhóm khác. Hãy bỏ kênh khỏi nhóm đó trước.")
            assignments = con.execute(f"SELECT id,name,channel_id FROM accounts WHERE channel_id IN ({placeholders})", sorted(ids)).fetchall()
            existing_accounts = con.execute("SELECT id,name FROM accounts WHERE group_id=?", (group_id,)).fetchall() if old else []
            all_accounts = {r["id"]: r["name"] for r in [*existing_accounts, *assignments]}
            if len(all_accounts) > 1:
                raise ValueError("Một nhóm YouTube chỉ gán một nick TikTok. Các kênh đang gán những nick khác nhau gồm "
                                 + ', '.join(all_accounts.values())
                                 + ". Chưa thay đổi liên kết hay cấu hình nào.")
            conflicts = [r["name"] for r in assignments if old or r["channel_id"] != base_channel_id]
            if conflicts and not move_assigned:
                raise ValueError("Nick đang gán trực tiếp vào kênh thành viên là " + ', '.join(conflicts) + ". Chọn chuyển nick này sang nhóm để giữ liên kết.")
            now = self._now()
            if old:
                con.execute("UPDATE channel_groups SET name=?,updated_at=? WHERE id=?", (clean_name, now, group_id))
            else:
                group_id = con.execute("INSERT INTO channel_groups(name,config_json,created_at,updated_at) VALUES (?,?,?,?)", (clean_name, config_json, now, now)).lastrowid
                con.execute("UPDATE channel_groups SET display_channel_id=? WHERE id=?", (base_channel_id, group_id))
            # Only sources gaining a new destination get a fresh cutoff. Editing the
            # group or folding the originally assigned source into it keeps its clock.
            if assignments:
                new_destinations = ids - {r["channel_id"] for r in assignments}
            elif existing_accounts:
                new_destinations = {r["id"] for r in members if r["group_id"] != group_id}
            else:
                new_destinations = set()
            if new_destinations:
                joined_ts = int(post_status.now_utc().timestamp())
                con.executemany("UPDATE source_channels SET watch_joined_ts=? WHERE id=?",
                                [(joined_ts, cid) for cid in new_destinations])
            for removed in con.execute(f"SELECT id FROM source_channels WHERE group_id=? AND id NOT IN ({placeholders})", [group_id, *sorted(ids)]).fetchall():
                self._retire_watch_pending(con, channel_id=removed[0])
            con.execute(f"UPDATE source_channels SET group_id=NULL,watch_joined_ts=0,updated_at=? WHERE group_id=? AND id NOT IN ({placeholders})", [now, group_id, *sorted(ids)])
            con.execute(f"UPDATE source_channels SET group_id=?,updated_at=? WHERE id IN ({placeholders})", [group_id, now, *sorted(ids)])
            con.execute(f"UPDATE accounts SET group_id=?,channel_id=NULL,updated_at=? WHERE channel_id IN ({placeholders})", [group_id, now, *sorted(ids)])
            con.execute(f"UPDATE jobs SET group_id=?,received_utc_day=CASE WHEN received_utc_day='' THEN COALESCE(date(created_at,'utc'),'') ELSE received_utc_day END WHERE group_id IS NULL AND channel_id IN ({placeholders})", [group_id, *sorted(ids)])
            con.execute(f"UPDATE watched_video_inbox SET received_utc_day=COALESCE(date(created_at,'utc'),'') WHERE received_utc_day='' AND channel_id IN ({placeholders})", sorted(ids))
            work_mode = self._decode_config(config_json)["work_mode"]
            con.execute(f"UPDATE jobs SET work_mode=?,updated_at=? WHERE status='pending' AND channel_id IN ({placeholders})", [work_mode, now, *sorted(ids)])
            # A single-channel daily marker can outlive its deleted job.
            # Carry it along with each migrated account's existing assignment.
            by_id = {m["id"]: m for m in members}
            for assignment in assignments:
                member = by_id[assignment["channel_id"]]
                if member["last_post_utc_day"]:
                    self._save_group_post(con, group_id, {
                        "id": None, "account_id": assignment["id"], "source_url": "",
                        "video_id": member["last_post_video_id"] or f"legacy-channel:{member['id']}",
                    }, member["last_post_utc_day"])
            return int(group_id)

    def list_channel_collections(self, search=""):
        """Each existing source is a ready collection. Show one row per collection."""
        channels = self.list_channels()
        groups = {g["id"]: g for g in self.list_channel_groups()}
        by_id = {c["id"]: c for c in channels}
        seen, result = set(), []
        for channel in channels:
            group = groups.get(channel.get("group_id"))
            if group:
                if group["id"] in seen:
                    continue
                seen.add(group["id"])
                members = [by_id[m["id"]] for m in group["members"]]
                display_id = group.get("display_channel_id")
                display = by_id.get(display_id) if display_id in {m["id"] for m in members} else members[0]
                item = dict(display)
            else:
                members, item = [channel], dict(channel)
            item["members"] = members
            item["member_count"] = len(members)
            item["member_ids"] = [m["id"] for m in members]
            item["youtube_urls"] = [m["youtube_url"] for m in members]
            haystack = '\n'.join(str(m.get(k) or "") for m in members for k in ("name", "youtube_url", "notes", "group_name"))
            if not search.strip() or search.strip().casefold() in haystack.casefold():
                result.append(item)
        return result

    def get_channel_collection(self, channel_id):
        return next((c for c in self.list_channel_collections() if int(channel_id) in c["member_ids"]), None)

    def save_channel_collection(self, channel_id, *, name, youtube_url, notes="", config=None, extra_urls=()):
        """Save the existing channel editor and its source links in one transaction."""
        name = str(name).strip()
        if not name:
            raise ValueError("Hãy nhập tên kênh.")
        extra_urls = [str(u).strip() for u in extra_urls if str(u).strip()]
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            source = con.execute("SELECT * FROM source_channels WHERE id=?", (int(channel_id),)).fetchone()
            if not source:
                raise ValueError("Kênh không còn tồn tại.")
            old_ids = {r[0] for r in con.execute("SELECT id FROM source_channels WHERE group_id=?", (source["group_id"],))} if source["group_id"] else {source["id"]}
            cfg = self._channel_view(con, source)["config"] if config is None else self._decode_config(json.dumps(config, ensure_ascii=False))
            cfg_str, now = json.dumps(cfg, ensure_ascii=False), self._now()
            con.execute("UPDATE source_channels SET name=?,youtube_url=?,notes=?,updated_at=? WHERE id=?",
                        (name, str(youtube_url).strip(), str(notes).strip(), now, source["id"]))
            group_id = source["group_id"]
            if group_id or extra_urls:
                group_id = self.save_channel_group(name, [source["id"]], base_channel_id=source["id"],
                    group_id=group_id, new_urls=extra_urls, move_assigned=True, _connection=con)
                con.execute("UPDATE channel_groups SET config_json=?,display_channel_id=?,updated_at=? WHERE id=?", (cfg_str, source["id"], now, group_id))
                con.execute("UPDATE jobs SET work_mode=?,updated_at=? WHERE status='pending' AND channel_id IN (SELECT id FROM source_channels WHERE group_id=?)", (cfg["work_mode"], now, group_id))
                new_ids = {r[0] for r in con.execute("SELECT id FROM source_channels WHERE group_id=?", (group_id,))}
                for cid in new_ids - old_ids:
                    self._set_watch_enabled(con, cid, source["watch_enabled"])
            else:
                if source["config_json"] != cfg_str:
                    con.execute("INSERT INTO channel_config_history(channel_id,config_json,saved_at) VALUES (?,?,?)", (source["id"], source["config_json"], source["updated_at"]))
                con.execute("UPDATE source_channels SET config_json=? WHERE id=?", (cfg_str, source["id"]))
                con.execute("UPDATE jobs SET work_mode=?,updated_at=? WHERE channel_id=? AND status='pending'", (cfg["work_mode"], now, source["id"]))
            return int(group_id) if group_id else None

    def set_collection_watch(self, channel_id, enabled):
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            source = con.execute("SELECT id,group_id FROM source_channels WHERE id=?", (int(channel_id),)).fetchone()
            if not source:
                return []
            ids = [r[0] for r in con.execute("SELECT id FROM source_channels WHERE group_id=? ORDER BY id", (source["group_id"],))] if source["group_id"] else [source["id"]]
            for cid in ids:
                self._set_watch_enabled(con, cid, enabled)
            return ids

    def delete_channel_group(self, group_id):
        with self._lock, self._connect() as con:
            if con.execute("SELECT 1 FROM accounts WHERE group_id=?", (int(group_id),)).fetchone():
                raise ValueError("Hãy đổi các nick sang kênh hoặc nhóm khác trước khi xóa nhóm.")
            con.execute("DELETE FROM channel_groups WHERE id=?", (int(group_id),))

    def _accounts_for_source(self, con, channel_id, *, active_only=False):
        group = con.execute("SELECT group_id FROM source_channels WHERE id=?", (int(channel_id),)).fetchone()
        if group and group[0]:
            owners = con.execute(
                "SELECT id,name FROM accounts WHERE group_id=? OR channel_id IN "
                "(SELECT id FROM source_channels WHERE group_id=?)", (group[0], group[0])).fetchall()
            if len(owners) > 1:
                raise ValueError("Nhóm YouTube đang gán nhiều nick TikTok. Chọn giữ một nick trước khi nhận video.")
        condition = "a.status='active'" if active_only else "a.status<>'paused'"
        return con.execute(
            "SELECT a.* FROM accounts a WHERE (a.channel_id=? OR a.group_id="
            "(SELECT group_id FROM source_channels WHERE id=?)) AND " + condition + " ORDER BY a.id",
            (int(channel_id), int(channel_id)),
        ).fetchall()

    def assignment_channel_ids(self, assignment):
        if assignment.get("group_id"):
            group = self.get_channel_group(assignment["group_id"])
            return [r["id"] for r in group["members"]] if group else []
        return [int(assignment["channel_id"])] if assignment.get("channel_id") else []

    def _validate_group_assignment(self, con, channel_id, group_id, *, account_id=None):
        if channel_id and group_id:
            raise ValueError("Chỉ chọn một kênh hoặc một nhóm cho nick.")
        if channel_id:
            channel = con.execute("SELECT group_id FROM source_channels WHERE id=?", (channel_id,)).fetchone()
            if not channel:
                raise ValueError("Kênh không còn tồn tại.")
            if channel[0]:
                group_id, channel_id = channel[0], None
        if group_id and not con.execute("SELECT 1 FROM channel_groups WHERE id=?", (int(group_id),)).fetchone():
            raise ValueError("Nhóm không còn tồn tại.")
        if group_id:
            owner = con.execute(
                "SELECT name FROM accounts WHERE (group_id=? OR channel_id IN "
                "(SELECT id FROM source_channels WHERE group_id=?)) AND id<>? LIMIT 1",
                (int(group_id), int(group_id), int(account_id or 0))).fetchone()
            if owner:
                raise ValueError(f"Nhóm YouTube đã gán nick {owner['name']}. Một nhóm chỉ gán một nick TikTok.")
        return channel_id, int(group_id) if group_id else None

    def _stamp_group_job(self, con, job_id, received_day=None):
        con.execute("UPDATE jobs SET group_id=CASE WHEN channel_id IS NOT NULL THEN (SELECT group_id FROM source_channels WHERE id=jobs.channel_id) ELSE (SELECT group_id FROM accounts WHERE id=jobs.account_id) END,received_utc_day=? WHERE id=?", (received_day or post_status.now_utc().date().isoformat(), job_id))

    def _channel_has_group(self, con, channel_id):
        row = con.execute("SELECT group_id FROM source_channels WHERE id=?", (channel_id,)).fetchone()
        return bool(row and row[0])

    def _group_watch_allowed(self, con, account_id, channel_id, video_id):
        row = con.execute("SELECT g.* FROM source_channels c JOIN channel_groups g ON g.id=c.group_id WHERE c.id=?", (channel_id,)).fetchone()
        if not row or self._decode_config(row["config_json"])["export_mode"] != "mp4_auto_up":
            return True
        state = self._reconcile_group_post(con, row["id"], account_id, post_status.now_utc().date().isoformat())
        return not state or state["state"] != "posted" or state["video_key"] == video_id

    @staticmethod
    def _group_manifest_info(job):
        from pathlib import Path
        info = post_status.read_manifest_upload_info(job.get("output_dir"))
        if info["uploaded_parts"]:
            try:
                manifest = json.loads((Path(job["output_dir"]) / "manifest.json").read_text(encoding="utf-8"))
                if (info["job_id"] and info["job_id"] != job["id"]) or (manifest.get("account_id") and int(manifest["account_id"]) != job["account_id"]):
                    raise ValueError("Manifest belongs to another job/account")
            except (OSError, ValueError, TypeError, AttributeError):
                return dict(info, uploaded_parts=[], last_post_at=None, part_times={})
        return info

    def _prune_group_pending(self, con, today):
        rows = con.execute("SELECT j.* FROM jobs j LEFT JOIN source_channels c ON c.id=j.channel_id WHERE j.status='pending' AND COALESCE(j.group_id,c.group_id) IS NOT NULL").fetchall()
        for row in rows:
            job = dict(row)
            group_id = self._group_for_job(con, job)
            group = con.execute("SELECT config_json FROM channel_groups WHERE id=?", (group_id,)).fetchone()
            if not group or self._decode_config(group[0])["export_mode"] != "mp4_auto_up":
                continue
            state = self._reconcile_group_post(con, group_id, job["account_id"], today)
            if state and state["state"] == "posted" and state["video_key"] != self._group_video_key(job):
                self._skip_group_job(con, job["id"], "Nhóm đã đăng video khác cho nick hôm nay.")
            elif job["source_kind"] == "watch" and job.get("received_utc_day") and job["received_utc_day"] < today and not self._group_manifest_info(job)["uploaded_parts"]:
                self._skip_group_job(con, job["id"], "Video Canh dư của ngày trước. Chờ video mới trong ngày UTC.")

    def _group_for_job(self, con, job):
        if job.get("group_id"):
            return job["group_id"]
        channel_id = job.get("channel_id")
        if channel_id:
            row = con.execute("SELECT group_id FROM source_channels WHERE id=?", (channel_id,)).fetchone()
            return row[0] if row else None
        row = con.execute("SELECT group_id FROM accounts WHERE id=?", (job["account_id"],)).fetchone()
        return row[0] if row else None

    @staticmethod
    def _group_video_key(job):
        from core.vps_client import extract_youtube_video_id
        return str(job.get("video_id") or extract_youtube_video_id(job.get("source_url") or "") or f"job:{job['id']}")

    def _save_group_post(self, con, group_id, job, day):
        existing = con.execute("SELECT * FROM group_daily_sources WHERE group_id=? AND account_id=? AND utc_day=?", (group_id, job["account_id"], day)).fetchone()
        if not existing or existing["state"] != "posted":
            con.execute("INSERT INTO group_daily_sources(group_id,account_id,utc_day,video_key,job_id,state,updated_at) VALUES (?,?,?,?,?,'posted',?) ON CONFLICT(group_id,account_id,utc_day) DO UPDATE SET video_key=excluded.video_key,job_id=excluded.job_id,state='posted',updated_at=excluded.updated_at", (group_id, job["account_id"], day, self._group_video_key(job), job["id"], self._now()))
        changed = not existing or existing["state"] != "posted"
        if day != post_status.now_utc().date().isoformat():
            return changed
        winner = existing["video_key"] if existing and existing["state"] == "posted" else self._group_video_key(job)
        candidates = con.execute("SELECT j.* FROM jobs j LEFT JOIN source_channels c ON c.id=j.channel_id WHERE j.account_id=? AND COALESCE(j.group_id,c.group_id)=? AND j.source_kind='watch' AND j.status='pending'", (job["account_id"], group_id)).fetchall()
        for candidate in candidates:
            if self._group_video_key(dict(candidate)) != winner:
                self._skip_group_job(con, candidate["id"], "Nhóm đã chọn video khác cho nick hôm nay. Canh nhận video mới từ 00:00 UTC.")
        return changed

    def _reconcile_group_post(self, con, group_id, account_id, today):
        state = con.execute("SELECT * FROM group_daily_sources WHERE group_id=? AND account_id=? AND utc_day=?", (group_id, account_id, today)).fetchone()
        if state and state["state"] == "posted":
            return state
        rows = con.execute("SELECT j.* FROM jobs j LEFT JOIN source_channels c ON c.id=j.channel_id WHERE j.account_id=? AND COALESCE(j.group_id,c.group_id)=? AND j.output_dir<>'' ORDER BY j.id", (account_id, group_id)).fetchall()
        for row in rows:
            info = self._group_manifest_info(dict(row))
            if info["job_id"] and info["job_id"] != row["id"]:
                continue
            times = list(info["part_times"].values()) or [info["last_post_at"]]
            if info["uploaded_parts"] and any(t and t.date().isoformat() == today for t in times):
                self._save_group_post(con, group_id, dict(row), today)
                return con.execute("SELECT * FROM group_daily_sources WHERE group_id=? AND account_id=? AND utc_day=?", (group_id, account_id, today)).fetchone()
        return state

    def _skip_group_job(self, con, job_id, reason):
        con.execute("UPDATE jobs SET status='skipped',owner_pid=0,error_msg=?,updated_at=? WHERE id=? AND status='pending'", (reason, self._now(), job_id))

    def _claim_group_turn(self, con, job, today):
        """Return False to skip/defer a candidate. Caller holds BEGIN IMMEDIATE."""
        group_id = self._group_for_job(con, job)
        if not group_id:
            return True
        group = con.execute("SELECT config_json FROM channel_groups WHERE id=?", (group_id,)).fetchone()
        if not group or self._decode_config(group[0])["export_mode"] != "mp4_auto_up":
            return True
        active = con.execute("SELECT 1 FROM jobs j LEFT JOIN source_channels c ON c.id=j.channel_id WHERE j.account_id=? AND COALESCE(j.group_id,c.group_id)=? AND j.id<>? AND j.status IN ('rendering','uploading','rendering_uploading') LIMIT 1", (job["account_id"], group_id, job["id"])).fetchone()
        if active:
            return False
        state = self._reconcile_group_post(con, group_id, job["account_id"], today)
        key = self._group_video_key(job)
        if state and state["state"] == "posted":
            if state["video_key"] == key:
                return True
            self._skip_group_job(con, job["id"], "Nhóm đã đăng video khác cho nick hôm nay.")
            return False
        # An incomplete upload remains resumable even when its notification is older.
        info = self._group_manifest_info(job)
        partial = bool(info["uploaded_parts"] and (not info["job_id"] or info["job_id"] == job["id"]))
        if job["source_kind"] == "watch" and job.get("received_utc_day") and job["received_utc_day"] < today and not partial:
            self._skip_group_job(con, job["id"], "Video Canh dư của ngày trước. Chờ video mới trong ngày UTC.")
            return False
        if state and state["job_id"] != job["id"]:
            owner = con.execute("SELECT status FROM jobs WHERE id=?", (state["job_id"],)).fetchone()
            if owner and owner[0] not in ("failed", "skipped", "completed"):
                return False
        con.execute("INSERT INTO group_daily_sources(group_id,account_id,utc_day,video_key,job_id,state,updated_at) VALUES (?,?,?,?,?,'reserved',?) ON CONFLICT(group_id,account_id,utc_day) DO UPDATE SET video_key=excluded.video_key,job_id=excluded.job_id,state='reserved',updated_at=excluded.updated_at", (group_id, job["account_id"], today, key, job["id"], self._now()))
        return True
