# models/whisper.py
import whisper
import torch
import gc
import threading
from config import WHISPER_PATH, resolve_device

# Valid choices: tiny.en, base.en, small.en, medium.en, large-v3, turbo
# You set it once in config.py → it works forever

WHISPER_MODEL_NAME = WHISPER_PATH.stem  # extracts "medium.en" or "base.en" etc.

whisper_model = None
_current_device = None

# ── Sharing between concurrent jobs ──────────────────────────────────────────
# Whisper is ONE model shared by XTTS/Fish/Kokoro verification, voice upload
# transcription and the video tool, which may now run at the same time.
#   • _lock serialises load / unload / transcribe on the shared model
#   • _users counts jobs currently relying on it; while > 0 nobody may unload
#     it or move it to another device (that would silently skip or break the
#     other job's verification).
_lock = threading.RLock()
_users = 0
# Guards _users. Unload/move decisions hold it too (lock order: _lock → _users_lock),
# so a job can't register between "no users" and the unload. Never held while
# transcribing, so acquire_user()/users() don't wait on a transcription.
_users_lock = threading.RLock()


def acquire_user():
    global _users
    with _users_lock:
        _users += 1


def release_user():
    global _users
    with _users_lock:
        _users = max(0, _users - 1)


def users() -> int:
    with _users_lock:
        return _users


def ensure_loaded(device=None) -> bool:
    """Make sure Whisper is loaded for a job. Loads it if missing; moves it to
    `device` only if no OTHER job is using it (else keeps the current device)."""
    with _lock, _users_lock:
        dev = device if device is not None else "cpu"
        if whisper_model is None:
            return load_whisper(dev)
        if _current_device != dev:
            if _users <= 1:   # only the caller (or nobody) relies on it
                return load_whisper(dev)
            print(f"[WHISPER] In use by another job on {_current_device} → keeping it there (requested {dev})")
        return True


def unload_if_unused() -> bool:
    """Free Whisper's VRAM unless some job is still relying on it."""
    with _lock, _users_lock:
        if whisper_model is None:
            return True
        if _users > 0:
            return False
        unload_whisper()
        return True


def transcribe(audio, **kwargs):
    """Thread-safe transcribe on the shared model; None if Whisper isn't loaded."""
    with _lock:
        if whisper_model is None:
            return None
        dev = getattr(whisper_model, "device", None)
        if dev is not None and dev.type == "cuda":
            # Whisper's word-timestamp Triton kernels launch on the *current* CUDA
            # device; on a second GPU (cuda:1) that fails with "Pointer argument
            # cannot be accessed from Triton" unless we switch to the model's GPU.
            with torch.cuda.device(dev):
                return whisper_model.transcribe(audio, **kwargs)
        return whisper_model.transcribe(audio, **kwargs)

def load_whisper(device=None):
    with _lock:
        return _load_whisper_locked(device)


def _load_whisper_locked(device=None):
    global whisper_model, _current_device
    if whisper_model is not None:
        print(f"[WHISPER] Unloading from {_current_device}...")
        _force_unload()

    dev = device if device is not None else "cpu"
    gpu_id = int(dev.split(":")[-1]) if "cuda" in dev else None
    if gpu_id is not None:
        torch.cuda.reset_peak_memory_stats(gpu_id)

    try:
        # Auto-download the exact model name you chose in config.py
        if not WHISPER_PATH.exists():
            print(f"[WHISPER] Downloading '{WHISPER_MODEL_NAME}' → {WHISPER_PATH.parent}")
            whisper.load_model(WHISPER_MODEL_NAME, download_root=str(WHISPER_PATH.parent))

        print(f"[WHISPER] Loading {WHISPER_MODEL_NAME} → {dev}")
        whisper_model = whisper.load_model(str(WHISPER_PATH), device=dev)
        whisper_model = whisper_model.to(dtype=torch.float32)
        _current_device = dev

        if gpu_id is not None:
            peak = torch.cuda.max_memory_allocated(gpu_id) / 1024**3
            print(f"[WHISPER] Peak VRAM: {peak:.2f} GB")

        print(f"[WHISPER] Loaded {WHISPER_MODEL_NAME} on {dev}")
        return True

    except Exception as e:
        print(f"[WHISPER LOAD FAILED] {e}")
        return False

def _force_unload():
    global whisper_model, _current_device
    if whisper_model is not None:
        del whisper_model
        whisper_model = None
    if _current_device and "cuda" in _current_device:
        torch.cuda.empty_cache()
    _current_device = None
    gc.collect()

def unload_whisper():
    with _lock:
        _force_unload()
    print("[WHISPER] Unloaded")