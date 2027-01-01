"""SQLite WAL 统一持久化层。

统一存储：订阅、视频总结（含音字同步分段）、持久化任务队列、每日总览日报、
统一心智状态、共享记忆、桌面活动轨迹、免打扰待播报通知队列。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SUMMARY_GENERATION_ORDER: tuple[str, ...] = ("video", "danmaku", "comment", "highlight", "review")
SUMMARY_DISPLAY_ORDER: tuple[str, ...] = ("review", "video", "highlight", "danmaku", "comment")
SUMMARY_LABELS: dict[str, str] = {
    "review": "刻鱼鱼点评",
    "video": "视频内容",
    "highlight": "重点",
    "danmaku": "弹幕",
    "comment": "评论",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def local_today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS subscriptions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    kind            TEXT NOT NULL CHECK (kind IN ('zone', 'up')),
    target_id       TEXT NOT NULL,
    name            TEXT NOT NULL,
    enabled         INTEGER NOT NULL DEFAULT 1,
    max_per_run     INTEGER NOT NULL DEFAULT 2,
    min_duration_s  INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    UNIQUE(kind, target_id)
);

CREATE TABLE IF NOT EXISTS videos (
    bvid             TEXT PRIMARY KEY,
    aid              INTEGER DEFAULT 0,
    cid              INTEGER DEFAULT 0,
    title            TEXT NOT NULL,
    owner_mid        TEXT DEFAULT '',
    owner_name       TEXT DEFAULT '',
    zone_rid         INTEGER DEFAULT 0,
    zone_name        TEXT DEFAULT '',
    duration_s       INTEGER DEFAULT 0,
    desc_text        TEXT DEFAULT '',
    cover_url        TEXT DEFAULT '',
    pub_at           TEXT DEFAULT '',
    fetched_date     TEXT NOT NULL,
    fetched_at       TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'queued',
    transcript       TEXT DEFAULT '',
    danmaku_raw_cnt  INTEGER DEFAULT 0,
    danmaku_uniq_cnt INTEGER DEFAULT 0,
    comment_cnt      INTEGER DEFAULT 0,
    danmaku_sample_json TEXT DEFAULT '[]',
    comment_sample_json TEXT DEFAULT '[]',
    warnings_json    TEXT DEFAULT '[]',
    error_msg        TEXT DEFAULT '',
    updated_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_videos_fetched_date ON videos(fetched_date DESC, fetched_at DESC);

CREATE TABLE IF NOT EXISTS video_summaries (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    bvid             TEXT NOT NULL REFERENCES videos(bvid) ON DELETE CASCADE,
    kind             TEXT NOT NULL CHECK (kind IN ('review', 'video', 'highlight', 'danmaku', 'comment')),
    content          TEXT NOT NULL,
    audio_path       TEXT DEFAULT '',
    audio_duration_s REAL DEFAULT 0,
    segments_json    TEXT DEFAULT '[]',
    model_used       TEXT DEFAULT '',
    created_at       TEXT NOT NULL,
    UNIQUE(bvid, kind)
);

CREATE TABLE IF NOT EXISTS jobs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    job_type     TEXT NOT NULL CHECK (job_type IN ('fish_round', 'watch_video', 'daily_digest', 'tts_backfill')),
    dedup_key    TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status       TEXT NOT NULL DEFAULT 'pending',
    stage        TEXT DEFAULT '',
    attempts     INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    scheduled_at TEXT NOT NULL,
    started_at   TEXT,
    finished_at  TEXT,
    error_msg    TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, scheduled_at);

CREATE TABLE IF NOT EXISTS daily_digests (
    digest_date    TEXT PRIMARY KEY,
    video_count    INTEGER NOT NULL DEFAULT 0,
    bvid_list_json TEXT NOT NULL DEFAULT '[]',
    headline       TEXT NOT NULL DEFAULT '',
    content        TEXT NOT NULL DEFAULT '',
    audio_path     TEXT DEFAULT '',
    segments_json  TEXT DEFAULT '[]',
    announced_at   TEXT,
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mind_state (
    id            INTEGER PRIMARY KEY CHECK (id = 1),
    valence       REAL NOT NULL DEFAULT 0.2,
    energy        REAL NOT NULL DEFAULT 0.75,
    affection     REAL NOT NULL DEFAULT 20.0,
    current_mood  TEXT NOT NULL DEFAULT 'calm',
    last_spoke_at TEXT,
    last_seen_at  TEXT,
    updated_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    source     TEXT NOT NULL CHECK (source IN ('dsh_chat', 'pet_chat', 'activity', 'bilibili', 'system')),
    kind       TEXT NOT NULL DEFAULT 'episodic',
    summary    TEXT NOT NULL,
    importance INTEGER NOT NULL DEFAULT 5,
    tags_json  TEXT DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at DESC);

CREATE TABLE IF NOT EXISTS activity_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    category      TEXT NOT NULL,
    app_group     TEXT DEFAULT '',
    is_fullscreen INTEGER NOT NULL DEFAULT 0,
    mic_active    INTEGER NOT NULL DEFAULT 0,
    dnd_active    INTEGER NOT NULL DEFAULT 0,
    idle_sec      INTEGER NOT NULL DEFAULT 0,
    media_status  TEXT DEFAULT '',
    started_at    TEXT NOT NULL,
    ended_at      TEXT
);

CREATE INDEX IF NOT EXISTS idx_activity_started ON activity_logs(started_at DESC);

CREATE TABLE IF NOT EXISTS pending_notifications (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    kind         TEXT NOT NULL,
    priority     INTEGER NOT NULL DEFAULT 50,
    title        TEXT NOT NULL,
    body         TEXT NOT NULL,
    payload_json TEXT DEFAULT '{}',
    status       TEXT NOT NULL DEFAULT 'pending',
    created_at   TEXT NOT NULL,
    expires_at   TEXT,
    delivered_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_notifications_status ON pending_notifications(status, priority DESC, created_at ASC);

CREATE TABLE IF NOT EXISTS reminders (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    text        TEXT NOT NULL,
    fire_at     TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending',
    created_at  TEXT NOT NULL,
    fired_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders(status, fire_at ASC);

CREATE TABLE IF NOT EXISTS circadian_state (
    id                      INTEGER PRIMARY KEY CHECK (id = 1),
    session_awake_started_at TEXT,
    last_active_at          TEXT,
    last_sleep_gap_hours    REAL NOT NULL DEFAULT 0.0,
    last_wake_greet_session TEXT DEFAULT '',
    last_sleep_care_session TEXT DEFAULT '',
    updated_at              TEXT NOT NULL
);
"""


class Database:
    """线程安全的 SQLite WAL 数据仓库。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.tx() as conn:
            conn.executescript(SCHEMA_SQL)
            now = utc_now_iso()
            conn.execute(
                """
                INSERT OR IGNORE INTO mind_state (id, valence, energy, affection, current_mood, updated_at)
                VALUES (1, 0.2, 0.75, 20.0, 'calm', ?)
                """,
                (now,),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO circadian_state (
                    id, session_awake_started_at, last_active_at, last_sleep_gap_hours,
                    last_wake_greet_session, last_sleep_care_session, updated_at
                ) VALUES (1, ?, ?, 0.0, '', '', ?)
                """,
                (now, now, now),
            )

    # ---------------- Subscriptions ----------------

    def list_subscriptions(self, enabled_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM subscriptions"
        if enabled_only:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY kind ASC, id ASC"
        with self.tx() as conn:
            return [dict(r) for r in conn.execute(sql).fetchall()]

    def upsert_subscription(
        self,
        kind: str,
        target_id: str,
        name: str,
        *,
        enabled: bool = True,
        max_per_run: int = 2,
        min_duration_s: int = 0,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO subscriptions (kind, target_id, name, enabled, max_per_run, min_duration_s, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(kind, target_id) DO UPDATE SET
                    name = excluded.name,
                    enabled = excluded.enabled,
                    max_per_run = excluded.max_per_run,
                    min_duration_s = excluded.min_duration_s
                """,
                (kind, str(target_id), name, int(enabled), int(max_per_run), int(min_duration_s), now),
            )
            row = conn.execute(
                "SELECT * FROM subscriptions WHERE kind = ? AND target_id = ?",
                (kind, str(target_id)),
            ).fetchone()
            return dict(row)

    def delete_subscription(self, sub_id: int) -> bool:
        with self.tx() as conn:
            cur = conn.execute("DELETE FROM subscriptions WHERE id = ?", (sub_id,))
            return cur.rowcount > 0

    # ---------------- Videos & Summaries ----------------

    def get_video(self, bvid: str) -> dict[str, Any] | None:
        with self.tx() as conn:
            row = conn.execute("SELECT * FROM videos WHERE bvid = ?", (bvid,)).fetchone()
            if row is None:
                return None
            v = dict(row)
            v["warnings"] = json.loads(v.pop("warnings_json") or "[]")
            v["danmaku_sample"] = json.loads(v.pop("danmaku_sample_json") or "[]")
            v["comment_sample"] = json.loads(v.pop("comment_sample_json") or "[]")
            rows = conn.execute("SELECT * FROM video_summaries WHERE bvid = ?", (bvid,)).fetchall()
            summaries: dict[str, dict[str, Any]] = {}
            for s in rows:
                sd = dict(s)
                sd["segments"] = json.loads(sd.pop("segments_json") or "[]")
                summaries[sd["kind"]] = sd
            v["summaries"] = {k: summaries[k] for k in SUMMARY_DISPLAY_ORDER if k in summaries}
            return v

    def has_video(self, bvid: str, *, include_failed: bool = False) -> bool:
        with self.tx() as conn:
            if include_failed:
                row = conn.execute("SELECT 1 FROM videos WHERE bvid = ?", (bvid,)).fetchone()
            else:
                row = conn.execute(
                    "SELECT 1 FROM videos WHERE bvid = ? AND status != 'failed'",
                    (bvid,),
                ).fetchone()
            return row is not None

    def upsert_video(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        fetched_date = record.get("fetched_date") or local_today_str()
        fetched_at = record.get("fetched_at") or now
        warnings_json = json.dumps(record.get("warnings", []), ensure_ascii=False)
        danmaku_json = json.dumps(record.get("danmaku_sample", []), ensure_ascii=False)
        comment_json = json.dumps(record.get("comment_sample", []), ensure_ascii=False)
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO videos (
                    bvid, aid, cid, title, owner_mid, owner_name, zone_rid, zone_name,
                    duration_s, desc_text, cover_url, pub_at, fetched_date, fetched_at,
                    status, transcript, danmaku_raw_cnt, danmaku_uniq_cnt, comment_cnt,
                    danmaku_sample_json, comment_sample_json, warnings_json, error_msg, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?
                )
                ON CONFLICT(bvid) DO UPDATE SET
                    aid = CASE WHEN excluded.aid > 0 THEN excluded.aid ELSE videos.aid END,
                    cid = CASE WHEN excluded.cid > 0 THEN excluded.cid ELSE videos.cid END,
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE videos.title END,
                    owner_mid = CASE WHEN excluded.owner_mid != '' THEN excluded.owner_mid ELSE videos.owner_mid END,
                    owner_name = CASE WHEN excluded.owner_name != '' THEN excluded.owner_name ELSE videos.owner_name END,
                    zone_rid = CASE WHEN excluded.zone_rid > 0 THEN excluded.zone_rid ELSE videos.zone_rid END,
                    zone_name = CASE WHEN excluded.zone_name != '' THEN excluded.zone_name ELSE videos.zone_name END,
                    duration_s = CASE WHEN excluded.duration_s > 0 THEN excluded.duration_s ELSE videos.duration_s END,
                    desc_text = CASE WHEN excluded.desc_text != '' THEN excluded.desc_text ELSE videos.desc_text END,
                    cover_url = CASE WHEN excluded.cover_url != '' THEN excluded.cover_url ELSE videos.cover_url END,
                    pub_at = CASE WHEN excluded.pub_at != '' THEN excluded.pub_at ELSE videos.pub_at END,
                    status = excluded.status,
                    transcript = CASE WHEN excluded.transcript != '' THEN excluded.transcript ELSE videos.transcript END,
                    danmaku_raw_cnt = CASE WHEN excluded.danmaku_raw_cnt > 0 THEN excluded.danmaku_raw_cnt ELSE videos.danmaku_raw_cnt END,
                    danmaku_uniq_cnt = CASE WHEN excluded.danmaku_uniq_cnt > 0 THEN excluded.danmaku_uniq_cnt ELSE videos.danmaku_uniq_cnt END,
                    comment_cnt = CASE WHEN excluded.comment_cnt > 0 THEN excluded.comment_cnt ELSE videos.comment_cnt END,
                    danmaku_sample_json = CASE WHEN excluded.danmaku_sample_json != '[]' THEN excluded.danmaku_sample_json ELSE videos.danmaku_sample_json END,
                    comment_sample_json = CASE WHEN excluded.comment_sample_json != '[]' THEN excluded.comment_sample_json ELSE videos.comment_sample_json END,
                    warnings_json = excluded.warnings_json,
                    error_msg = excluded.error_msg,
                    updated_at = excluded.updated_at
                """,
                (
                    record["bvid"],
                    int(record.get("aid", 0) or 0),
                    int(record.get("cid", 0) or 0),
                    str(record.get("title", record["bvid"])),
                    str(record.get("owner_mid", "")),
                    str(record.get("owner_name", "")),
                    int(record.get("zone_rid", 0) or 0),
                    str(record.get("zone_name", "")),
                    int(record.get("duration_s", 0) or 0),
                    str(record.get("desc_text", "")),
                    str(record.get("cover_url", "")),
                    str(record.get("pub_at", "")),
                    fetched_date,
                    fetched_at,
                    str(record.get("status", "queued")),
                    str(record.get("transcript", "")),
                    int(record.get("danmaku_raw_cnt", 0) or 0),
                    int(record.get("danmaku_uniq_cnt", 0) or 0),
                    int(record.get("comment_cnt", 0) or 0),
                    danmaku_json,
                    comment_json,
                    warnings_json,
                    str(record.get("error_msg", "")),
                    now,
                ),
            )
        return self.get_video(record["bvid"])  # type: ignore[return-value]

    def save_summary(
        self,
        bvid: str,
        kind: str,
        content: str,
        *,
        audio_path: str = "",
        audio_duration_s: float = 0.0,
        segments: list[dict[str, Any]] | None = None,
        model_used: str = "",
    ) -> None:
        now = utc_now_iso()
        seg_json = json.dumps(segments or [], ensure_ascii=False)
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO video_summaries (
                    bvid, kind, content, audio_path, audio_duration_s, segments_json, model_used, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bvid, kind) DO UPDATE SET
                    content = excluded.content,
                    audio_path = CASE WHEN excluded.audio_path != '' THEN excluded.audio_path ELSE video_summaries.audio_path END,
                    audio_duration_s = CASE WHEN excluded.audio_duration_s > 0 THEN excluded.audio_duration_s ELSE video_summaries.audio_duration_s END,
                    segments_json = CASE WHEN excluded.segments_json != '[]' THEN excluded.segments_json ELSE video_summaries.segments_json END,
                    model_used = CASE WHEN excluded.model_used != '' THEN excluded.model_used ELSE video_summaries.model_used END,
                    created_at = excluded.created_at
                """,
                (bvid, kind, content, audio_path, float(audio_duration_s), seg_json, model_used, now),
            )

    def update_summary_audio(
        self,
        bvid: str,
        kind: str,
        audio_path: str,
        audio_duration_s: float,
        segments: list[dict[str, Any]],
    ) -> None:
        with self.tx() as conn:
            conn.execute(
                """
                UPDATE video_summaries
                SET audio_path = ?, audio_duration_s = ?, segments_json = ?
                WHERE bvid = ? AND kind = ?
                """,
                (audio_path, float(audio_duration_s), json.dumps(segments, ensure_ascii=False), bvid, kind),
            )

    def list_videos(self, limit: int = 50, date: str | None = None) -> list[dict[str, Any]]:
        with self.tx() as conn:
            if date:
                rows = conn.execute(
                    "SELECT * FROM videos WHERE fetched_date = ? ORDER BY fetched_at DESC LIMIT ?",
                    (date, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM videos ORDER BY fetched_date DESC, fetched_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                v = dict(row)
                v["warnings"] = json.loads(v.pop("warnings_json") or "[]")
                v.pop("danmaku_sample_json", None)
                v.pop("comment_sample_json", None)
                srows = conn.execute(
                    "SELECT kind, audio_path, length(content) AS chars FROM video_summaries WHERE bvid = ?",
                    (v["bvid"],),
                ).fetchall()
                v["summary_kinds"] = [r["kind"] for r in srows]
                v["audio_kinds"] = [r["kind"] for r in srows if r["audio_path"]]
                result.append(v)
            return result

    def daily_usage(self, date_str: str | None = None) -> dict[str, int]:
        day = date_str or local_today_str()
        with self.tx() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt, COALESCE(SUM(duration_s), 0) AS total_s
                FROM videos
                WHERE fetched_date = ? AND status IN ('transcribed', 'summarized', 'done')
                """,
                (day,),
            ).fetchone()
            return {"count": int(row["cnt"]), "total_duration_s": int(row["total_s"])}

    # ---------------- Jobs ----------------

    def enqueue_job(
        self,
        job_type: str,
        payload: dict[str, Any],
        *,
        dedup_key: str | None = None,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.tx() as conn:
            if dedup_key:
                existing = conn.execute(
                    "SELECT * FROM jobs WHERE dedup_key = ? AND status IN ('pending', 'running') ORDER BY id DESC LIMIT 1",
                    (dedup_key,),
                ).fetchone()
                if existing is not None:
                    d = dict(existing)
                    d["payload"] = json.loads(d.pop("payload_json") or "{}")
                    return d
            cur = conn.execute(
                """
                INSERT INTO jobs (job_type, dedup_key, payload_json, status, attempts, max_attempts, scheduled_at)
                VALUES (?, ?, ?, 'pending', 0, ?, ?)
                """,
                (job_type, dedup_key, json.dumps(payload, ensure_ascii=False), max_attempts, now),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (cur.lastrowid,)).fetchone()
            d = dict(row)
            d["payload"] = json.loads(d.pop("payload_json") or "{}")
            return d

    def recover_interrupted_jobs(self) -> int:
        """服务重启后，把上次异常中断的 running 任务重置为 pending 以便断点续传。"""
        with self.tx() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status = 'pending' WHERE status = 'running' AND attempts < max_attempts"
            )
            return cur.rowcount

    def claim_next_job(self) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.tx() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status = 'pending' ORDER BY id ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE jobs SET status = 'running', attempts = attempts + 1, started_at = ? WHERE id = ?",
                (now, row["id"]),
            )
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
            d = dict(updated)
            d["payload"] = json.loads(d.pop("payload_json") or "{}")
            return d

    def update_job(
        self,
        job_id: int,
        *,
        status: str | None = None,
        stage: str | None = None,
        error_msg: str | None = None,
    ) -> None:
        fields: list[str] = []
        values: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            values.append(status)
            if status in ("done", "failed", "skipped"):
                fields.append("finished_at = ?")
                values.append(utc_now_iso())
        if stage is not None:
            fields.append("stage = ?")
            values.append(stage)
        if error_msg is not None:
            fields.append("error_msg = ?")
            values.append(error_msg)
        if not fields:
            return
        values.append(job_id)
        with self.tx() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?", values)

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.tx() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
                out.append(d)
            return out

    # ---------------- Daily Digests ----------------

    def save_digest(
        self,
        digest_date: str,
        bvids: list[str],
        headline: str,
        content: str,
        *,
        audio_path: str = "",
        segments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.tx() as conn:
            conn.execute(
                """
                INSERT INTO daily_digests (
                    digest_date, video_count, bvid_list_json, headline, content,
                    audio_path, segments_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(digest_date) DO UPDATE SET
                    video_count = excluded.video_count,
                    bvid_list_json = excluded.bvid_list_json,
                    headline = excluded.headline,
                    content = excluded.content,
                    audio_path = CASE WHEN excluded.audio_path != '' THEN excluded.audio_path ELSE daily_digests.audio_path END,
                    segments_json = CASE WHEN excluded.segments_json != '[]' THEN excluded.segments_json ELSE daily_digests.segments_json END,
                    created_at = excluded.created_at
                """,
                (
                    digest_date,
                    len(bvids),
                    json.dumps(bvids, ensure_ascii=False),
                    headline,
                    content,
                    audio_path,
                    json.dumps(segments or [], ensure_ascii=False),
                    now,
                ),
            )
        return self.get_digest(digest_date)  # type: ignore[return-value]

    def get_digest(self, digest_date: str | None = None) -> dict[str, Any] | None:
        with self.tx() as conn:
            if digest_date:
                row = conn.execute(
                    "SELECT * FROM daily_digests WHERE digest_date = ?", (digest_date,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM daily_digests ORDER BY digest_date DESC LIMIT 1"
                ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["bvids"] = json.loads(d.pop("bvid_list_json") or "[]")
            d["segments"] = json.loads(d.pop("segments_json") or "[]")
            return d

    def list_digests(self, limit: int = 14) -> list[dict[str, Any]]:
        with self.tx() as conn:
            rows = conn.execute(
                "SELECT * FROM daily_digests ORDER BY digest_date DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["bvids"] = json.loads(d.pop("bvid_list_json") or "[]")
                d["segments"] = json.loads(d.pop("segments_json") or "[]")
                out.append(d)
            return out

    def mark_digest_announced(self, digest_date: str) -> None:
        with self.tx() as conn:
            conn.execute(
                "UPDATE daily_digests SET announced_at = ? WHERE digest_date = ?",
                (utc_now_iso(), digest_date),
            )

    # ---------------- Mind & Memories ----------------

    def get_mind_state(self) -> dict[str, Any]:
        with self.tx() as conn:
            row = conn.execute("SELECT * FROM mind_state WHERE id = 1").fetchone()
            return dict(row)

    def update_mind_state(self, **kwargs: Any) -> dict[str, Any]:
        allowed = {"valence", "energy", "affection", "current_mood", "last_spoke_at", "last_seen_at"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return self.get_mind_state()
        updates["updated_at"] = utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in updates)
        with self.tx() as conn:
            conn.execute(f"UPDATE mind_state SET {cols} WHERE id = 1", list(updates.values()))
        return self.get_mind_state()

    def add_memory(
        self,
        source: str,
        summary: str,
        *,
        kind: str = "episodic",
        importance: int = 5,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        clean = summary.strip()
        valid_sources = {"dsh_chat", "pet_chat", "activity", "bilibili", "system"}
        safe_source = source if source in valid_sources else (
            "pet_chat" if source == "reminder" else ("activity" if "vision" in source else "system")
        )
        with self.tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories (source, kind, summary, importance, tags_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (safe_source, kind, clean, max(1, min(10, int(importance))), json.dumps(tags or [], ensure_ascii=False), now),
            )
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (cur.lastrowid,)).fetchone()
            d = dict(row)
            d["tags"] = json.loads(d.pop("tags_json") or "[]")
            return d

    def list_memories(self, limit: int = 12, min_importance: int = 1) -> list[dict[str, Any]]:
        with self.tx() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE importance >= ? ORDER BY id DESC LIMIT ?",
                (min_importance, limit),
            ).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["tags"] = json.loads(d.pop("tags_json") or "[]")
                out.append(d)
            return out

    # ---------------- Activity Logs & Pending Notifications ----------------

    def log_activity(
        self,
        category: str,
        *,
        app_group: str = "",
        is_fullscreen: bool = False,
        mic_active: bool = False,
        dnd_active: bool = False,
        idle_sec: int = 0,
        media_status: str = "",
    ) -> int:
        now = utc_now_iso()
        with self.tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO activity_logs (
                    category, app_group, is_fullscreen, mic_active, dnd_active,
                    idle_sec, media_status, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    category,
                    app_group,
                    int(is_fullscreen),
                    int(mic_active),
                    int(dnd_active),
                    int(idle_sec),
                    media_status,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def recent_activities(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.tx() as conn:
            rows = conn.execute(
                "SELECT * FROM activity_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def list_activity_samples(self, *, since_iso: str, limit: int = 4000) -> list[dict[str, Any]]:
        with self.tx() as conn:
            rows = conn.execute(
                """
                SELECT category, idle_sec, started_at
                FROM activity_logs
                WHERE started_at >= ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (since_iso, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_circadian_state(self) -> dict[str, Any]:
        with self.tx() as conn:
            row = conn.execute("SELECT * FROM circadian_state WHERE id = 1").fetchone()
            return dict(row) if row else {}

    def update_circadian_state(self, **fields: Any) -> dict[str, Any]:
        allowed = {
            "session_awake_started_at",
            "last_active_at",
            "last_sleep_gap_hours",
            "last_wake_greet_session",
            "last_sleep_care_session",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        updates["updated_at"] = utc_now_iso()
        sets = ", ".join(f"{k} = ?" for k in updates)
        with self.tx() as conn:
            conn.execute(f"UPDATE circadian_state SET {sets} WHERE id = 1", list(updates.values()))
            row = conn.execute("SELECT * FROM circadian_state WHERE id = 1").fetchone()
            return dict(row) if row else {}

    def enqueue_notification(
        self,
        kind: str,
        title: str,
        body: str,
        *,
        priority: int = 50,
        payload: dict[str, Any] | None = None,
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO pending_notifications (kind, priority, title, body, payload_json, status, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (kind, int(priority), title, body, json.dumps(payload or {}, ensure_ascii=False), now, expires_at),
            )
            row = conn.execute("SELECT * FROM pending_notifications WHERE id = ?", (cur.lastrowid,)).fetchone()
            d = dict(row)
            d["payload"] = json.loads(d.pop("payload_json") or "{}")
            return d

    def list_pending_notifications(self, limit: int = 10) -> list[dict[str, Any]]:
        with self.tx() as conn:
            rows = conn.execute(
                """
                SELECT * FROM pending_notifications
                WHERE status = 'pending'
                ORDER BY priority DESC, id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
                out.append(d)
            return out

    def mark_notification_delivered(self, notif_id: int) -> None:
        with self.tx() as conn:
            conn.execute(
                "UPDATE pending_notifications SET status = 'delivered', delivered_at = ? WHERE id = ?",
                (utc_now_iso(), notif_id),
            )

    # ---------- 定时备忘提醒（语音/控制台） ----------
    def add_reminder(self, text: str, fire_at_iso: str) -> dict[str, Any]:
        now = utc_now_iso()
        with self.tx() as conn:
            cur = conn.execute(
                "INSERT INTO reminders (text, fire_at, status, created_at) VALUES (?, ?, 'pending', ?)",
                (text.strip(), fire_at_iso, now),
            )
            row = conn.execute("SELECT * FROM reminders WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def list_reminders(self, status: str | None = "pending", limit: int = 20) -> list[dict[str, Any]]:
        with self.tx() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM reminders WHERE status = ? ORDER BY fire_at ASC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM reminders ORDER BY fire_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def list_due_reminders(self, now_iso: str) -> list[dict[str, Any]]:
        with self.tx() as conn:
            rows = conn.execute(
                "SELECT * FROM reminders WHERE status = 'pending' AND fire_at <= ? ORDER BY fire_at ASC",
                (now_iso,),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_reminder_status(self, reminder_id: int, status: str = "fired") -> bool:
        with self.tx() as conn:
            cur = conn.execute(
                "UPDATE reminders SET status = ?, fired_at = ? WHERE id = ?",
                (status, utc_now_iso(), reminder_id),
            )
            return cur.rowcount > 0
