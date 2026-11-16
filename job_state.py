# job_state.py
"""
Job guard + live progress for every generate / model load / unload endpoint.

Concurrency (config.JOB_CONCURRENCY, or env LSAPI_JOB_CONCURRENCY):

  "per_engine" (default)
      Each engine (XTTS, Fish, Kokoro, Stable Audio, ACE-Step) has its own
      lock. Jobs on DIFFERENT engines may run at the same time (if you have
      the VRAM); a second job on the SAME engine is rejected while one runs.
      An engine's load/unload endpoints share that engine's lock, so a model
      can't be loaded/unloaded under a running job.

  "single"
      One job at a time across all engines (and their load/unload).
      Safest for small GPUs.

A request that can't run is rejected immediately with HTTP 503 ("busy"),
a Retry-After header and the job that is blocking it. There is no queue.

Models shared between engines are guarded separately:
  • Whisper (XTTS/Fish/Kokoro verification, voice upload, video tool) — models/whisper.py
  • CLAP (Stable Audio / ACE-Step scoring) — models/clap.py

Usage in a route:

    @bp.route("/infer", methods=["POST"])
    @gpu_job("xtts", on_start=_drain_cancel_queue)
    def infer():
        job_state.set_stage("preparing", "Loading model")
        job_state.set_progress(i, total, unit="chunk")
        ...

Progress is exposed via GET /job_status (see routes/job_status.py).
"""
import os
import threading
from pathlib import Path
import time
import uuid
from functools import wraps

from flask import jsonify, request

try:
    from config import JOB_CONCURRENCY as _MODE
except Exception:  # config unavailable (e.g. stand-alone tests)
    _MODE = os.getenv("LSAPI_JOB_CONCURRENCY", "per_engine")

MODE = "single" if str(_MODE).strip().lower() == "single" else "per_engine"

RETRY_AFTER_SECONDS = 5

_single_lock = threading.Lock()
_engine_locks: dict[str, threading.Lock] = {}
_engine_locks_guard = threading.Lock()

_state_lock = threading.RLock()     # protects _jobs / _last_jobs
_jobs: dict[str, dict] = {}         # engine -> running job
_last_jobs: dict[str, dict] = {}    # engine -> last finished job

_tl = threading.local()             # which engine's job this request thread runs


def _now() -> float:
    return time.time()


def _lock_for(engine: str) -> threading.Lock:
    if MODE == "single":
        return _single_lock
    with _engine_locks_guard:
        lock = _engine_locks.get(engine)
        if lock is None:
            lock = _engine_locks[engine] = threading.Lock()
        return lock


def _current() -> dict | None:
    engine = getattr(_tl, "engine", None)
    return _jobs.get(engine) if engine else None


def _begin(engine: str, kind: str, client_id: str | None, on_start=None) -> None:
    t = _now()
    with _state_lock:
        # Reset this engine's cancel state and publish the job atomically with
        # respect to cancel_job(): a cancel either lands before (and is cleared)
        # or after (and targets this job), never in between.
        if on_start is not None:
            try:
                on_start()
            except Exception as e:  # never block a job on housekeeping
                print(f"[JOB] on_start hook failed for {engine}: {e}")
        _jobs[engine] = {
            "job_id": uuid.uuid4().hex,
            # optional id sent by the caller (web UI) via X-Job-Client-Id so it
            # can tell its own job apart from one started by someone else
            "client_id": client_id,
            "engine": engine,
            "kind": kind,               # generate | load | unload
            "stage": "preparing",
            "message": {"load": "Loading model", "unload": "Unloading model"}.get(kind, "Preparing"),
            "current": 0,
            "total": None,
            "unit": None,
            "started_at": t,
            "updated_at": t,
            # baseline for ETA (so resumed/recovered jobs estimate correctly)
            "_base_current": 0,
            "_base_time": None,
        }


def _end(engine: str, http_status: int | None) -> None:
    with _state_lock:
        job = _jobs.pop(engine, None)
        if job is not None:
            job["stage"] = "finished"
            job["http_status"] = http_status
            job["finished_at"] = _now()
            _last_jobs[engine] = job


def set_stage(stage: str, message: str | None = None) -> None:
    """stage: 'preparing' | 'generating' | 'finalizing' (for the calling request's job)"""
    with _state_lock:
        job = _current()
        if job is None:
            return
        job["stage"] = stage
        if message is not None:
            job["message"] = message
        job["updated_at"] = _now()


def set_message(message: str) -> None:
    with _state_lock:
        job = _current()
        if job is None:
            return
        job["message"] = message
        job["updated_at"] = _now()


def set_progress(current: int, total: int, unit: str | None = None,
                 message: str | None = None) -> None:
    """Report `current` of `total` units done (chunks, steps, variants)."""
    with _state_lock:
        job = _current()
        if job is None:
            return
        t = _now()
        if job["_base_time"] is None or job["total"] != total or (unit and unit != job["unit"]):
            job["_base_current"] = current
            job["_base_time"] = t
        job["stage"] = "generating"
        job["current"] = current
        job["total"] = total
        if unit is not None:
            job["unit"] = unit
        if message is not None:
            job["message"] = message
        job["updated_at"] = t


def hold(acquire, release) -> None:
    """Call acquire() now and release() when the current job ends (any exit path)."""
    acquire()
    cleanups = getattr(_tl, "cleanups", None)
    if cleanups is None:   # not inside a gpu_job: caller must release itself
        raise RuntimeError("job_state.hold() used outside a gpu_job request")
    cleanups.append(release)


_claimed_dirs: dict = {}   # resolved job folder -> engine using it


def claim_dir(path) -> str | None:
    """Reserve a job folder for the current job until it ends.

    Different engines can now run at once, and two requests may name the same
    save_path; they'd overwrite each other's chunk files. Returns None on
    success, or the engine already using that folder."""
    key = str(Path(path).resolve()).lower()
    engine = getattr(_tl, "engine", None)
    with _state_lock:
        owner = _claimed_dirs.get(key)
        if owner is not None:
            # same engine ⇒ this very job (an engine runs one job at a time)
            return None if owner == engine else owner
        _claimed_dirs[key] = engine

    def _release():
        with _state_lock:
            _claimed_dirs.pop(key, None)
    hold(lambda: None, _release)
    return None


def dir_in_use_response(owner: str):
    resp = jsonify({
        "error": "busy",
        "busy_with": owner,
        "message": f"That save_path is in use by a running {owner} job; choose another or try again later.",
        "retry_after_sec": RETRY_AFTER_SECONDS,
    })
    resp.status_code = 409
    resp.headers["Retry-After"] = str(RETRY_AFTER_SECONDS)
    return resp


def _public(job: dict | None) -> dict | None:
    if job is None:
        return None
    t = job.get("finished_at") or _now()
    out = {k: v for k, v in job.items() if not k.startswith("_")}
    out["elapsed_sec"] = round(t - job["started_at"], 1)

    total, current = job.get("total"), job.get("current") or 0
    out["percent"] = round(100.0 * current / total, 1) if total else None

    eta = None
    base_time, base_cur = job.get("_base_time"), job.get("_base_current", 0)
    done_this_run = current - base_cur
    if total and base_time is not None and done_this_run > 0 and job["stage"] == "generating":
        per_unit = (t - base_time) / done_this_run
        eta = round(per_unit * (total - current), 1)
    out["eta_sec"] = eta
    return out


def snapshot() -> dict:
    """Public view used by /job_status and the busy response."""
    with _state_lock:
        jobs = [_public(j) for j in sorted(_jobs.values(), key=lambda j: j["started_at"])]
        latest = max(_last_jobs.values(), key=lambda j: j["finished_at"], default=None)
        return {
            "mode": MODE,
            "busy": bool(jobs),
            "jobs": jobs,
            "job": jobs[0] if jobs else None,          # oldest running job (back-compat)
            "last_jobs": {e: _public(j) for e, j in _last_jobs.items()},
            "last_job": _public(latest),               # most recently finished (back-compat)
        }


def _client_id_from_request() -> str | None:
    """Optional caller tag (the web UI sends one per generation)."""
    return (request.headers.get("X-Job-Client-Id") or "").strip()[:64] or None


def cancel_job(engine: str, do_cancel) -> bool:
    """
    Apply an engine's cancel action to its running *generation*.
    If the request carries X-Job-Client-Id it only fires when that engine's
    running job is that caller's job (checked and applied under the state
    lock, so it can't hit a job that starts or ends in between).
    Without the header it behaves as before: engine-wide cancel.
    Returns True if the cancel action was applied.
    """
    client_id = _client_id_from_request()
    with _state_lock:
        job = _jobs.get(engine)
        if job is not None and job["kind"] != "generate":
            return False                      # loading/unloading: nothing to cancel
        if client_id is not None and (job is None or job.get("client_id") != client_id):
            return False
        do_cancel()
        return True


def is_busy(engine: str | None = None) -> bool:
    with _state_lock:
        if engine is None or MODE == "single":
            return bool(_jobs)
        return engine in _jobs


def _busy_response(engine: str):
    with _state_lock:
        running = _jobs.get(engine)
        if running is None and _jobs:     # single mode: whichever job holds the lock
            running = min(_jobs.values(), key=lambda j: j["started_at"])
        running = _public(running) or {}
    who = running.get("engine") or engine
    what = {"load": "loading its model", "unload": "unloading its model"}.get(running.get("kind"), "generating")
    scope = "This endpoint" if MODE == "single" else f"The {engine} engine"
    resp = jsonify({
        "error": "busy",
        "message": (f"{scope} is busy ({who} is {what}). Retry in a few seconds"
                    + (", or run another LocalSoundsAPI instance for parallel work." if MODE == "single"
                       else ", or use a different engine / another LocalSoundsAPI instance.")),
        "busy_with": who,
        "mode": MODE,
        "job": running or None,
        "retry_after_sec": RETRY_AFTER_SECONDS,
    })
    resp.status_code = 503
    resp.headers["Retry-After"] = str(RETRY_AFTER_SECONDS)
    return resp


def gpu_job(engine: str, on_start=None, kind: str = "generate"):
    """
    Decorator for generate (kind="generate") and model load/unload
    (kind="load" / "unload") routes. Rejects with 503 if the engine (or, in
    "single" mode, the endpoint) is busy; otherwise tracks the job until the
    route returns (success, error, cancel, or exception).
    """
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            lock = _lock_for(engine)
            if not lock.acquire(blocking=False):
                return _busy_response(engine)

            http_status = None
            _tl.engine = engine
            _tl.cleanups = []
            try:
                _begin(engine, kind, _client_id_from_request(), on_start=on_start)
                rv = fn(*args, **kwargs)
                http_status = _status_of(rv)
                return rv
            except Exception:
                http_status = 500
                raise
            finally:
                for release in reversed(_tl.cleanups):
                    try:
                        release()
                    except Exception as e:
                        print(f"[JOB] cleanup failed for {engine}: {e}")
                _tl.cleanups = None
                _tl.engine = None
                _end(engine, http_status)
                lock.release()
        return wrapper
    return deco


def _status_of(rv) -> int:
    if isinstance(rv, tuple) and len(rv) >= 2 and isinstance(rv[1], int):
        return rv[1]
    return getattr(rv, "status_code", 200)
