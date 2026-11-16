# routes/model.py
from flask import jsonify, request
from . import bp
from config import resolve_device
from job_state import gpu_job, RETRY_AFTER_SECONDS
import models.whisper as whisper_mod

from models.xtts import load_xtts, unload_xtts
from models.fish import load_fish, unload_fish, fish_loaded, fish_device_id
from models.kokoro import load_kokoro, unload_kokoro, model_loaded as kokoro_loaded
import models.kokoro as kokoro_mod

whisper_model = None
load_whisper = None
unload_whisper = None

try:
    from models.whisper import (
        load_whisper as _lw,
        unload_whisper as _uw,
        whisper_model as _wm,
    )
    load_whisper = _lw
    unload_whisper = _uw
    # NOTE: 
    
except Exception as e:   
    print(f"[WARN] Whisper import failed: {e}")

def _whisper_in_use():
    """503 while a job relies on the shared Whisper model (it can't be moved/unloaded)."""
    resp = jsonify({
        "error": "busy",
        "busy_with": "whisper",
        "message": f"Whisper is in use by {whisper_mod.users()} running job(s); try again when they finish.",
        "retry_after_sec": RETRY_AFTER_SECONDS,
    })
    resp.status_code = 503
    resp.headers["Retry-After"] = str(RETRY_AFTER_SECONDS)
    return resp


@bp.route("/whisper_load", methods=["POST"])
def whisper_load():
    if load_whisper is None:
        return jsonify({"error": "Whisper not available"}), 500

    raw_device = request.json.get("device") or "cpu"
    device = resolve_device(raw_device)
    # quick check first: don't queue behind a running transcription
    if whisper_mod.users() > 0 and whisper_mod._current_device != device:
        return _whisper_in_use()
    with whisper_mod._lock, whisper_mod._users_lock:   # same order as models/whisper.py
        if whisper_mod.users() > 0:
            if whisper_mod.whisper_model is not None and whisper_mod._current_device == device:
                return jsonify({"message": "Whisper loaded"})
            return _whisper_in_use()
        success = load_whisper(device)

    if success:
        return jsonify({"message": "Whisper loaded"})
    return jsonify({"error": "Failed"}), 500


@bp.route("/whisper_unload", methods=["POST"])
def whisper_unload():
    if unload_whisper is None:
        return jsonify({"error": "Whisper not available"}), 500

    if whisper_mod.users() > 0:   # quick check: don't queue behind a transcription
        return _whisper_in_use()
    with whisper_mod._lock, whisper_mod._users_lock:   # same order as models/whisper.py
        if whisper_mod.users() > 0:
            return _whisper_in_use()
        print("UnloadingWhisper model...")
        unload_whisper()
    print("Whisper unloaded")
    return jsonify({"message": "Unloaded"})

@bp.route("/whisper_status", methods=["GET"])
def whisper_status():
    """Return {"loaded": true/false} – used by the UI badge."""
    try:
        from models.whisper import whisper_model
        return jsonify({"loaded": whisper_model is not None})
    except Exception:        
        return jsonify({"loaded": False})

@bp.route("/load", methods=["POST"])
@gpu_job("xtts", kind="load")
def load():
    raw_device = request.json.get("device") 
    device = resolve_device(raw_device)  
    success, msg = load_xtts(device)  
    if success:
        return jsonify({"message": msg or "Loaded"})
    return jsonify({"error": msg or "Failed"}), 500

@bp.route("/unload", methods=["POST"])
@gpu_job("xtts", kind="unload")
def unload():
    print("Unloading XTTS model...")
    unload_xtts()
    return jsonify({"message": "Unloaded"})

@bp.route("/fish_load", methods=["POST"])
@gpu_job("fish", kind="load")
def fish_load():
    device = request.json.get("device") or "cpu"
    dev = resolve_device(device)

    # UNLOAD IF DEVICE CHANGED
    if fish_loaded and fish_device_id != dev:
        print(f"[FISH] UI requested device {dev}, current {fish_device_id} → unloading")
        unload_fish()

    success, msg = load_fish(device)
    if success:
        return jsonify({"message": msg or "Loaded"})
    return jsonify({"error": msg or "Failed"}), 500

@bp.route("/fish_unload", methods=["POST"])
@gpu_job("fish", kind="unload")
def fish_unload():
    print("Unloading Fish model...")
    unload_fish()
    return jsonify({"message": "Unloaded"})

@bp.route("/kokoro_load", methods=["POST"])
@gpu_job("kokoro", kind="load")
def kokoro_load():
    device = request.json.get("device") or "cpu"
    lang_code = request.json.get("lang_code", "a")
    resolved = resolve_device(device)
    success, msg = kokoro_mod.load_kokoro(resolved, lang_code=lang_code)
    return jsonify({"message": msg}), 200 if success else 500

@bp.route("/kokoro_unload", methods=["POST"])
@gpu_job("kokoro", kind="unload")
def kokoro_unload():
    kokoro_mod.unload_kokoro()
    return jsonify({"message": "Kokoro unloaded"})    