"""Durable web Note reconciliation for current and removed YouTube sources."""
from __future__ import annotations

from core.vps_client import DEFAULT_CHANNEL_NOTE, ConvitconVPSClient, format_v2_nicknames, merge_v2_nicknames_into_note


BACKUP_NOTE = DEFAULT_CHANNEL_NOTE


class VPSNotesMixin:
    def _init_vps_note_schema(self, con):
        # These records deliberately survive deletion of their local source.
        con.executescript("""
            CREATE TABLE IF NOT EXISTS vps_note_sources (
                local_channel_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL, youtube_url TEXT NOT NULL DEFAULT '',
                vps_channel_id TEXT NOT NULL DEFAULT '',
                owner_username TEXT NOT NULL DEFAULT '', web_row_id INTEGER NOT NULL DEFAULT 0,
                deleted INTEGER NOT NULL DEFAULT 0,
                revision INTEGER NOT NULL DEFAULT 1, synced_revision INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS vps_note_nickname_history (
                local_channel_id INTEGER NOT NULL, nickname TEXT NOT NULL,
                PRIMARY KEY(local_channel_id, nickname)
            );
            INSERT OR IGNORE INTO vps_note_sources(local_channel_id,name,youtube_url,vps_channel_id)
                SELECT id,name,COALESCE(youtube_url,''),COALESCE(vps_channel_id,'') FROM source_channels;
            INSERT OR IGNORE INTO vps_note_nickname_history(local_channel_id,nickname)
                SELECT c.id,a.name FROM source_channels c JOIN accounts a
                ON a.channel_id=c.id OR a.group_id=c.group_id;
        """)
        for event, record, deleted in (("INSERT", "NEW", 0), ("UPDATE OF name,youtube_url,vps_channel_id,group_id", "NEW", 0), ("DELETE", "OLD", 1)):
            key = event.split()[0].lower()
            timing = "BEFORE" if deleted else "AFTER"
            con.executescript(f"""
                CREATE TRIGGER IF NOT EXISTS vps_note_source_{key} {timing} {event} ON source_channels
                BEGIN
                    INSERT INTO vps_note_sources(local_channel_id,name,youtube_url,vps_channel_id,deleted)
                    VALUES ({record}.id,{record}.name,COALESCE({record}.youtube_url,''),COALESCE({record}.vps_channel_id,''),{deleted})
                    ON CONFLICT(local_channel_id) DO UPDATE SET name=excluded.name,
                        youtube_url=excluded.youtube_url,vps_channel_id=excluded.vps_channel_id,
                        deleted=excluded.deleted,revision=revision+1;
                    INSERT OR IGNORE INTO vps_note_nickname_history(local_channel_id,nickname)
                        SELECT {record}.id,a.name FROM accounts a
                        WHERE a.channel_id={record}.id OR a.group_id={record}.group_id;
                END;
            """)
        # Capture the outgoing group's nickname before membership changes.
        con.executescript("""
            CREATE TRIGGER IF NOT EXISTS vps_note_source_old_group BEFORE UPDATE OF group_id ON source_channels
            BEGIN
                INSERT OR IGNORE INTO vps_note_nickname_history(local_channel_id,nickname)
                    SELECT OLD.id,a.name FROM accounts a
                    WHERE a.channel_id=OLD.id OR a.group_id=OLD.group_id;
            END;
        """)
        for event, records in (("INSERT", ("NEW",)), ("UPDATE OF name,channel_id,group_id,status", ("OLD", "NEW")), ("DELETE", ("OLD",))):
            key = event.split()[0].lower()
            statements = []
            for record in records:
                sources = f"SELECT c.id FROM source_channels c WHERE c.id={record}.channel_id OR c.group_id={record}.group_id"
                statements.extend((
                    f"INSERT OR IGNORE INTO vps_note_nickname_history(local_channel_id,nickname) SELECT c.id,{record}.name FROM source_channels c WHERE c.id={record}.channel_id OR c.group_id={record}.group_id;",
                    f"UPDATE vps_note_sources SET revision=revision+1 WHERE local_channel_id IN ({sources});",
                ))
            con.executescript(f"CREATE TRIGGER IF NOT EXISTS vps_note_account_{key} AFTER {event} ON accounts BEGIN {' '.join(statements)} END;")

    def list_vps_note_targets(self, channel_ids=None):
        with self._lock, self._connect() as con:
            rows = con.execute("SELECT * FROM vps_note_sources ORDER BY deleted,local_channel_id").fetchall()
            selected = None if channel_ids is None else set(map(int, channel_ids))
            return [dict(r) for r in rows if selected is None or r["local_channel_id"] in selected or r["deleted"]]

    def set_vps_note_owner(self, channel_id, username):
        if str(username or "").strip():
            with self._lock, self._connect() as con:
                clean_username = str(username).strip()
                con.execute(
                    "UPDATE vps_note_sources SET web_row_id=CASE WHEN owner_username<>? THEN 0 ELSE web_row_id END,"
                    "owner_username=? WHERE local_channel_id=?",
                    (clean_username, clean_username, int(channel_id)),
                )

    def prepare_vps_note_target(self, channel_id, username, remote_id, web_row_id):
        """Bind an exact owned remote record and read the latest assignment atomically."""
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT * FROM vps_note_sources WHERE local_channel_id=?", (int(channel_id),)).fetchone()
            if not row:
                return None
            if row["deleted"] and (row["owner_username"] != username or (row["web_row_id"] and row["web_row_id"] != web_row_id)):
                return None
            if not row["deleted"]:
                con.execute("UPDATE source_channels SET vps_channel_id=? WHERE id=? AND COALESCE(vps_channel_id,'')<>?", (remote_id, int(channel_id), remote_id))
            con.execute("UPDATE vps_note_sources SET owner_username=?,vps_channel_id=?,web_row_id=? WHERE local_channel_id=?", (username, remote_id, web_row_id, int(channel_id)))
            result = dict(con.execute("SELECT * FROM vps_note_sources WHERE local_channel_id=?", (int(channel_id),)).fetchone())
            result["nicknames"] = [r["name"] for r in self._accounts_for_source(con, channel_id)] if not result["deleted"] else []
            result["known_nicknames"] = [r[0] for r in con.execute("SELECT nickname FROM vps_note_nickname_history WHERE local_channel_id=? ORDER BY rowid", (int(channel_id),))]
            return result

    def acknowledge_vps_note(self, channel_id, revision):
        with self._lock, self._connect() as con:
            return con.execute("UPDATE vps_note_sources SET synced_revision=? WHERE local_channel_id=? AND revision=?", (revision, int(channel_id), revision)).rowcount == 1

    def list_managed_vps_notes(self, username):
        with self._lock, self._connect() as con:
            return [dict(r) for r in con.execute("SELECT * FROM vps_nick_notes WHERE username=?", (username,))]


def sync_vps_channel_notes(db, client, channel_ids=None, *, remote_channels=None, include_unassigned_web=False):
    """Sync local assignments and optionally all unassigned rows in the signed-in web account."""
    if getattr(client, "_closed", False) or getattr(client, "auth_expired", False):
        return {"results": [], "retry_needed": True}
    channels = remote_channels
    if channels is None:
        ok, channels, message = client.fetch_my_channels_checked()
        if not ok:
            raise RuntimeError(message)
    by_id = {str(c.get("channel_id") or "").strip(): c for c in channels if c.get("channel_id")}

    def match(source):
        remote_id = str(source.get("vps_channel_id") or "").strip()
        if remote_id:
            # Never fall back to a same-name channel after an exact ID was saved.
            return by_id.get(remote_id)
        return ConvitconVPSClient.find_matching_channel(channels, source["youtube_url"], allow_name_fallback=False)

    expected_revisions = {t["local_channel_id"]: t["revision"] for t in db.list_vps_note_targets()}
    live_by_remote = {}
    for source in db.list_channels():
        remote = match(source)
        if remote:
            live_by_remote.setdefault(str(remote["channel_id"]), []).append(int(source["id"]))
    targets_by_remote = {}
    for target in db.list_vps_note_targets(channel_ids):
        if target["deleted"] and target["owner_username"] != client.username:
            continue
        remote = match(target)
        if remote:
            targets_by_remote.setdefault(str(remote["channel_id"]), []).append(target)
    # Earlier versions retained managed Notes even when the source itself was removed.
    historical = {r["vps_channel_id"]: r for r in db.list_managed_vps_notes(client.username)}
    if channel_ids is None:
        for remote_id, record in historical.items():
            remote = by_id.get(remote_id)
            if remote and int(remote.get("id") or 0) == record["web_row_id"] and remote_id not in live_by_remote:
                targets_by_remote.setdefault(remote_id, [])

    if include_unassigned_web:
        for remote_id in by_id:
            targets_by_remote.setdefault(remote_id, [])

    results, retry_needed = [], False
    for remote_id, targets in targets_by_remote.items():
        if getattr(client, "_closed", False) or getattr(client, "auth_expired", False):
            retry_needed = True
            break
        remote = by_id[remote_id]
        web_row_id = int(remote.get("id") or 0)
        if not web_row_id:
            continue
        all_ids = list(dict.fromkeys([*live_by_remote.get(remote_id, []), *(t["local_channel_id"] for t in targets)]))
        prepared = [db.prepare_vps_note_target(cid, client.username, remote_id, web_row_id) for cid in all_ids]
        prepared = [p for p in prepared if p]
        expected_revisions.update((p["local_channel_id"], p["revision"]) for p in prepared)
        old_record = historical.get(remote_id)
        if not prepared and not include_unassigned_web and not (old_record and old_record["web_row_id"] == web_row_id):
            continue
        nicknames = [nick for p in prepared if not p["deleted"] for nick in p["nicknames"]]
        current = str(remote.get("note") or "").strip()
        previous = db.get_vps_nick_note(client.username, remote_id, web_row_id)
        known = {n.casefold() for p in prepared for n in p["known_nicknames"]}
        if current.casefold() in known:
            previous = current
        desired = (merge_v2_nicknames_into_note(current, nicknames, previous_nick_note=previous)
                   if nicknames else BACKUP_NOTE)
        name = ", ".join(dict.fromkeys(p["name"] for p in prepared)) or str(remote.get("channel_name") or remote_id)
        if desired != current:
            ok, message = client.update_channel_note(web_row_id, remote_id, desired)
            results.append((name, ok, message))
            if not ok:
                retry_needed = True
                continue
            remote["note"] = desired
        if getattr(client, "_closed", False):
            return {"results": results, "retry_needed": True}
        managed = desired if desired in (BACKUP_NOTE, format_v2_nicknames(nicknames)) else ""
        db.set_vps_nick_note(client.username, remote_id, web_row_id, managed)
        for p in prepared:
            if not db.acknowledge_vps_note(p["local_channel_id"], p["revision"]):
                retry_needed = True
    latest_revisions = {t["local_channel_id"]: t["revision"] for t in db.list_vps_note_targets()}
    if latest_revisions != expected_revisions:
        retry_needed = True
    return {"results": results, "retry_needed": retry_needed}
