"""A gating post-hook parked in ``_pending_posthooks`` with NO task behind it
must be re-requested, or the source hangs in 'ungraded' forever.

Live m92 (2026-12-13 22:33Z): 1.0c's on_task_finished applied its
RequestPostHook actions in one loop. ``grounding`` spawned; the next
``add_task`` hit "database is locked" (60s busy_timeout) and raised, aborting
the loop. ``prior_art_min_coverage`` + ``capture_hint`` stayed in
``_pending_posthooks`` with no task. Nothing re-drives that state:
  * the sweep safety net skips ungraded rows WITH pending posthooks
    (correctly — promoting would bypass the gate);
  * reconcile_stranded_posthook_chains only handles a non-empty
    ``_posthook_queue``.
The step (and all 191 downstream steps) sat ungraded for 7h.
"""
from __future__ import annotations

import json

import pytest

import dabidabi as _db_mod
from dabidabi.times import db_now, to_db, utc_now
from datetime import timedelta
from general_beckman import cron_seed as _cs
from general_beckman import paused_patterns as _pp

_OLD = "2026-01-01 00:00:00"


async def _fresh_db(tmp_path, monkeypatch):
    db_file = tmp_path / "orphan.db"
    monkeypatch.setattr(_db_mod, "DB_PATH", str(db_file))
    if _db_mod._db_connection is not None:
        await _db_mod._db_connection.close()
    monkeypatch.setattr(_db_mod, "_db_connection", None)
    monkeypatch.setattr(_cs, "_seeded", False)
    _pp._patterns.clear()
    await _db_mod.init_db()


async def _close_db():
    if _db_mod._db_connection is not None:
        await _db_mod._db_connection.close()
        _db_mod._db_connection = None


_SRC_CTX = {
    "produces": ["mission_92/.research/prior_art_report.json"],
    "candidates_path": "mission_92/.research/prior_art_candidates.json",
    "post_hooks": ["grounding", "capture_hint", "prior_art_min_coverage"],
}


async def _ungraded_source(pending, queue=None, started_at=_OLD):
    from dabidabi import add_task
    ctx = dict(_SRC_CTX, _pending_posthooks=list(pending),
               _posthook_queue=list(queue or []))
    sid = await add_task(title="[1.0c] prior_art_synthesize", description="",
                         agent_type="prior_art_synthesizer", context=ctx)
    db = await _db_mod.get_db()
    await db.execute(
        "UPDATE tasks SET status='ungraded', started_at=?, result=? WHERE id=?",
        (started_at, '{"attempted_solutions": []}', sid))
    await db.commit()
    return sid


async def _posthook_task(sid, kind, status, created_at=_OLD, completed_at=None):
    from dabidabi import add_task
    tid = await add_task(
        title=f"{kind} for #{sid}", description="", agent_type="mechanical",
        context={"source_task_id": sid, "posthook_kind": kind,
                 "executor": "mechanical", "payload": {"action": kind}})
    db = await _db_mod.get_db()
    await db.execute(
        "UPDATE tasks SET status=?, created_at=?, completed_at=? WHERE id=?",
        (status, created_at, completed_at, tid))
    await db.commit()
    return tid


async def _posthook_rows(sid):
    db = await _db_mod.get_db()
    cur = await db.execute("SELECT id, status, context FROM tasks WHERE id > ?",
                           (sid,))
    out = []
    for tid, st, raw in await cur.fetchall():
        ctx = json.loads(raw or "{}")
        if ctx.get("source_task_id") == sid:
            out.append((tid, st, ctx))
    return out


@pytest.mark.asyncio
async def test_orphaned_pending_kinds_are_respawned(tmp_path, monkeypatch):
    await _fresh_db(tmp_path, monkeypatch)
    try:
        from general_beckman.apply import reconcile_orphaned_pending_posthooks
        sid = await _ungraded_source(["prior_art_min_coverage", "capture_hint"])
        n = await reconcile_orphaned_pending_posthooks()
        assert n == 2
        rows = await _posthook_rows(sid)
        kinds = sorted(c["posthook_kind"] for _, st, c in rows if st == "pending")
        assert kinds == ["capture_hint", "prior_art_min_coverage"]
        cov = next(c for _, _, c in rows
                   if c["posthook_kind"] == "prior_art_min_coverage")
        # Payload rebuilt from the source's own DB context.
        assert cov["payload"]["candidates_path"] == _SRC_CTX["candidates_path"]
        assert cov["payload"]["report_path"] == _SRC_CTX["produces"][0]
        # Second pass is a no-op: the respawned tasks are live now.
        assert await reconcile_orphaned_pending_posthooks() == 0
    finally:
        await _close_db()


@pytest.mark.asyncio
async def test_live_task_is_not_duplicated(tmp_path, monkeypatch):
    await _fresh_db(tmp_path, monkeypatch)
    try:
        from general_beckman.apply import reconcile_orphaned_pending_posthooks
        sid = await _ungraded_source(["prior_art_min_coverage", "capture_hint"])
        await _posthook_task(sid, "prior_art_min_coverage", "pending")
        assert await reconcile_orphaned_pending_posthooks() == 1
        rows = await _posthook_rows(sid)
        cov = [r for r in rows if r[2]["posthook_kind"] == "prior_art_min_coverage"]
        assert len(cov) == 1, "a live coverage task must not be duplicated"
    finally:
        await _close_db()


@pytest.mark.asyncio
async def test_recent_activity_waits_for_quiet_window(tmp_path, monkeypatch):
    """A request loop may still be mid-flight (each add_task can block on the
    write lock); only act once the source has been quiet."""
    await _fresh_db(tmp_path, monkeypatch)
    try:
        from general_beckman.apply import reconcile_orphaned_pending_posthooks
        sid = await _ungraded_source(["prior_art_min_coverage"])
        await _posthook_task(sid, "grounding", "completed",
                             created_at=_OLD, completed_at=db_now())
        assert await reconcile_orphaned_pending_posthooks() == 0
    finally:
        await _close_db()


@pytest.mark.asyncio
async def test_verdict_lost_on_completed_task_is_respawned(tmp_path, monkeypatch):
    """The check ran but its verdict never reached the source (e.g. the
    verdict apply hit the lock): kind still pending, task terminal, quiet
    for long enough → re-run the (deterministic) check."""
    await _fresh_db(tmp_path, monkeypatch)
    try:
        from general_beckman.apply import reconcile_orphaned_pending_posthooks
        sid = await _ungraded_source(["prior_art_min_coverage"])
        old_done = to_db(utc_now() - timedelta(hours=2))
        await _posthook_task(sid, "prior_art_min_coverage", "completed",
                             created_at=old_done, completed_at=old_done)
        assert await reconcile_orphaned_pending_posthooks() == 1
    finally:
        await _close_db()


@pytest.mark.asyncio
async def test_recently_started_source_is_left_alone(tmp_path, monkeypatch):
    await _fresh_db(tmp_path, monkeypatch)
    try:
        from general_beckman.apply import reconcile_orphaned_pending_posthooks
        await _ungraded_source(["prior_art_min_coverage"], started_at=db_now())
        assert await reconcile_orphaned_pending_posthooks() == 0
    finally:
        await _close_db()


@pytest.mark.asyncio
async def test_previous_attempt_tasks_do_not_count_as_live(tmp_path, monkeypatch):
    """A non-terminal post-hook row from an EARLIER attempt (created before
    the current attempt started) is stale — it must not mask the orphan."""
    await _fresh_db(tmp_path, monkeypatch)
    try:
        from general_beckman.apply import reconcile_orphaned_pending_posthooks
        started = to_db(utc_now() - timedelta(hours=1))
        sid = await _ungraded_source(["prior_art_min_coverage"],
                                     started_at=started)
        await _posthook_task(sid, "prior_art_min_coverage", "pending",
                             created_at=to_db(utc_now() - timedelta(hours=3)))
        assert await reconcile_orphaned_pending_posthooks() == 1
    finally:
        await _close_db()


@pytest.mark.asyncio
async def test_pending_llm_continuation_counts_as_live(tmp_path, monkeypatch):
    await _fresh_db(tmp_path, monkeypatch)
    try:
        from general_beckman.apply import reconcile_orphaned_pending_posthooks
        sid = await _ungraded_source(["grade"])
        db = await _db_mod.get_db()
        await db.execute(
            "INSERT INTO continuations (child_task_id, resume_name, "
            "on_error_name, state_json, status, created_at) "
            "VALUES (?, ?, ?, ?, 'pending', ?)",
            (sid + 1000, "posthook.grade.resume", "posthook.grade.error",
             json.dumps({"source_task_id": sid, "kind": "grade"}), _OLD))
        await db.commit()
        assert await reconcile_orphaned_pending_posthooks() == 0
    finally:
        await _close_db()


@pytest.mark.asyncio
async def test_chain_cursor_sources_left_to_chain_reconciler(tmp_path, monkeypatch):
    await _fresh_db(tmp_path, monkeypatch)
    try:
        from general_beckman.apply import reconcile_orphaned_pending_posthooks
        await _ungraded_source(["grade"], queue=["self_reflect", "grade"])
        assert await reconcile_orphaned_pending_posthooks() == 0
    finally:
        await _close_db()
