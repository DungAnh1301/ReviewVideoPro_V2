"""Let a watched video replace unstarted manual work for the same destination."""
from __future__ import annotations

from uuid import uuid4

from core import post_status


# Allow for YouTube notification/metadata latency, never for a history fetch.
WATCH_MAX_DELAY_SEC = 60


class WatchPriorityMixin:
    # Connections used together by a worker share a process by default. The GUI
    # explicitly starts a new session after recovery and when Canh is reset.
    _watch_session = uuid4().hex
    _watch_since = 0

    def reset_watch_session(self):
        """Retire only unstarted Canh work. Leave running work and manual links alone."""
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            self._watch_session = uuid4().hex
            self._watch_since = int(post_status.now_utc().timestamp())
            return self._retire_watch_pending(con)

    def _retire_watch_pending(self, con, *, channel_id=None, account_id=None, stale_only=False, except_id=None):
        sql = "SELECT * FROM jobs WHERE status='pending' AND source_kind='watch'"
        params = []
        if channel_id is not None:
            sql += " AND channel_id=?"
            params.append(channel_id)
        if account_id is not None:
            sql += " AND account_id=?"
            params.append(account_id)
        if stale_only:
            sql += " AND watch_session<>?"
            params.append(self._watch_session)
        if except_id is not None:
            sql += " AND id<>?"
            params.append(except_id)
        rows = con.execute(sql, params).fetchall()
        for row in rows:
            self._retire_watch_job(con, dict(row))
        return len(rows)

    def skip_blocked_watch_jobs(self, job_ids):
        """An automatic post declined today must not become tomorrow's pending work."""
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            for jid in job_ids:
                row = con.execute(
                    "SELECT * FROM jobs WHERE id=? AND status='pending' AND source_kind='watch'", (jid,)
                ).fetchone()
                if row:
                    self._retire_watch_job(con, dict(row), reason="Nick đã đăng hôm nay. Muốn chạy video này, hãy dán link thủ công.")

    def interrupt_watch_job(self, job_id):
        """A stopped automatic render should never appear in the pending queue again."""
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                "SELECT * FROM jobs WHERE id=? AND source_kind='watch' "
                "AND status IN ('rendering','rendering_uploading','rendered','uploading')", (job_id,)
            ).fetchone()
            if row:
                self._retire_watch_job(con, dict(row))

    def _retire_watch_job(self, con, job, *, reason=None):
        partial = self._watch_job_has_posted_parts(con, job)
        if partial:
            reason = "Bài Canh đã đăng một phần. Chọn Đăng Tiếp Bài Này để đăng các Part còn thiếu."
        elif not reason:
            reason = "Đã kết thúc lượt Canh. Muốn chạy lại video này, hãy dán link thủ công."
        con.execute(
            "UPDATE jobs SET status=?,owner_pid=0,watch_session='',error_msg=?,updated_at=? "
            "WHERE id=? AND source_kind='watch' AND status=?",
            ("failed" if partial else "skipped", reason, self._now(), job["id"], job["status"]),
        )
        con.execute("DELETE FROM group_daily_sources WHERE job_id=? AND state='reserved'", (job["id"],))

    def _set_watch_enabled(self, con, channel_id, enabled):
        enabled = int(bool(enabled))
        current = con.execute("SELECT watch_enabled FROM source_channels WHERE id=?", (channel_id,)).fetchone()
        if not current:
            return False
        if current[0] != enabled:
            self._retire_watch_pending(con, channel_id=channel_id)
            con.execute(
                "UPDATE source_channels SET watch_enabled=?,watch_enabled_ts=?,updated_at=? WHERE id=?",
                (enabled, int(post_status.now_utc().timestamp()) if enabled else 0, self._now(), channel_id),
            )
        return True

    def _watch_job_has_posted_parts(self, con, job):
        return bool(self._group_manifest_info(job)["uploaded_parts"] or con.execute(
            "SELECT 1 FROM group_daily_sources WHERE job_id=? AND state='posted' LIMIT 1",
            (job["id"],),
        ).fetchone())

    def _jobs_in_watch_scope(self, con, account_id, channel_id):
        if not channel_id:
            return []
        group_id = self._group_for_job(con, {"account_id": account_id, "channel_id": channel_id})
        sql = (
            "SELECT j.* FROM jobs j JOIN accounts a ON a.id=j.account_id "
            "LEFT JOIN source_channels c ON c.id=COALESCE(j.channel_id,a.channel_id) "
            "WHERE j.account_id=? AND j.status<>'skipped'"
        )
        if group_id:
            sql += " AND COALESCE(j.group_id,c.group_id,CASE WHEN j.channel_id IS NULL THEN a.group_id END)=?"
            scope = group_id
        else:
            sql += " AND COALESCE(j.channel_id,a.channel_id)=? AND COALESCE(j.group_id,c.group_id) IS NULL"
            scope = channel_id
        return [dict(r) for r in con.execute(sql + " ORDER BY j.id", (int(account_id), int(scope))).fetchall()]

    def _existing_job_for_watch(self, con, account_id, channel_id, video_id, work_mode, title, now):
        """Recognize URL-only legacy jobs and promote one matching pending job."""
        from core.vps_client import extract_youtube_video_id

        scope = self._jobs_in_watch_scope(con, account_id, channel_id)
        indexed = con.execute(
            "SELECT * FROM jobs WHERE account_id=? AND video_id=? AND status<>'skipped' LIMIT 1",
            (account_id, video_id),
        ).fetchone()
        if indexed and indexed["id"] not in {j["id"] for j in scope}:
            return dict(indexed, _outside_watch_scope=True), False
        matches = [j for j in scope
                   if (j.get("video_id") or extract_youtube_video_id(j["source_url"])) == video_id]
        if not matches:
            return None, False

        def rank(job):
            if job["status"] in ("rendering", "uploading", "rendering_uploading"):
                return 0
            if self._watch_job_has_posted_parts(con, job):
                return 1
            if job["status"] != "pending":
                return 2
            return 3 if job.get("video_id") else 4

        job = min(matches, key=lambda j: (rank(j), j["id"]))
        if job["status"] != "pending" or self._watch_job_has_posted_parts(con, job):
            return job, False
        if job["source_kind"] == "watch":
            return job, False
        con.execute(
            "UPDATE jobs SET source_kind='watch',video_id=?,channel_id=COALESCE(channel_id,?),"
            "queue_priority=MAX(queue_priority,100),work_mode=?,watch_session=?,"
            "title=CASE WHEN title='' THEN ? ELSE title END,updated_at=?,error_msg='',owner_pid=0 "
            "WHERE id=? AND status='pending'",
            (video_id, channel_id, work_mode, self._watch_session, str(title or ""), now, job["id"]),
        )
        self._stamp_group_job(con, job["id"])
        return dict(con.execute("SELECT * FROM jobs WHERE id=?", (job["id"],)).fetchone()), True

    def _supersede_manual_pending_for_watch(self, con, watch_job, superseded_ids=None):
        """Keep watch history, active renders and uploaded parts unchanged."""
        if watch_job.get("_outside_watch_scope") or watch_job["source_kind"] != "watch" or watch_job["status"] != "pending":
            return []
        current = con.execute("SELECT status,source_kind FROM jobs WHERE id=?", (watch_job["id"],)).fetchone()
        if not current or current["status"] != "pending" or current["source_kind"] != "watch":
            return []
        account = con.execute("SELECT channel_id FROM accounts WHERE id=?", (watch_job["account_id"],)).fetchone()
        channel_id = watch_job.get("channel_id") or (account[0] if account else None)
        if channel_id and not self._group_watch_allowed(con, watch_job["account_id"], channel_id, watch_job["video_id"]):
            return []
        skipped = []
        for job in self._jobs_in_watch_scope(con, watch_job["account_id"], channel_id):
            if job["id"] == watch_job["id"] or job["status"] != "pending" or job["source_kind"] == "watch":
                continue
            if self._watch_job_has_posted_parts(con, job):
                continue
            reason = f"Nhường lượt cho video Canh ở Job #{watch_job['id']}. Bỏ qua bài pending cũ của cùng kênh/nhóm và nick."
            changed = con.execute(
                "UPDATE jobs SET status='skipped',owner_pid=0,error_msg=?,updated_at=? "
                "WHERE id=? AND status='pending'", (reason, self._now(), job["id"]),
            ).rowcount
            if changed:
                skipped.append(job["id"])
                # A reservation from a stopped, unposted manual render must yield too.
                con.execute("DELETE FROM group_daily_sources WHERE job_id=? AND state='reserved'", (job["id"],))
        if superseded_ids is not None:
            superseded_ids.extend(skipped)
        return skipped
