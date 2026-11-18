# models/fish.py
"""
FishSpeech model loader and high-level inference wrapper.

This module manages:
- Safe loading/unloading of the FishSpeech inference codebase
- Global temporary directory tracking with crash-safe cleanup
- Reference audio length safety trimming (max 29 seconds)
- The `FishSpeechDemo` class — a complete, self-contained inference run that:
    - Splits text into chunks
    - Executes DAC encode → Text2Sem → DAC decode for each chunk
    - Applies dedicated Fish post-processing (audio_post_FISH)
    - Performs Whisper verification per chunk
    - Assembles final audio with correct front-pad, inter-chunk pause, and global padding
    - Guarantees cleanup of all temporary files

All heavy lifting is done by the original FishSpeech repository code, running
in one persistent worker process (models/fish_worker.py) in the correct
environment. The worker loads the models once when Fish is loaded and keeps
them in memory until Fish is unloaded, so chunks do not reload the models.
If a chunk fails inside the worker, the worker is stopped and the retry
starts a fresh one (unload → reload → retry).
"""

import os, sys
import json
import queue
import threading
import uuid
import time
import gc
import logging
import subprocess
import tempfile
import shutil
import atexit

from huggingface_hub import snapshot_download

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly


from config import (
    FISH_REPO_DIR,
    FISH_MODEL_DIR,
    FISH_TEXT2SEM_DIR,
    FISH_DAC_CKPT,
    resolve_device,
    OUTPUT_DIR,
    FISH_PADDING_SECONDS,
    FISH_FRONT_PAD,
    FISH_INTER_PAUSE,
)
from text_utils import split_text_fish


from audio_post_FISH import (
    post_process_fish,
    verify_with_whisper
)
from pathlib import Path

_global_temp_dirs: list[Path] = []

def _register_temp_dir(tdir: Path):
    if tdir not in _global_temp_dirs:
        _global_temp_dirs.append(tdir)

atexit.register(lambda: [shutil.rmtree(p, ignore_errors=True) for p in _global_temp_dirs])

fish_loaded = False
fish_device_id = None

def _ts() -> str:
    return time.strftime("%H:%M:%S")


# ───────────────────────── persistent worker ─────────────────────────
# One child process holds the text2semantic model and the DAC codec in memory
# for as long as Fish is loaded.
_WORKER_SCRIPT = Path(__file__).with_name("fish_worker.py")
_worker = None                      # {"proc", "replies", "device"}
_worker_lock = threading.RLock()


def _worker_alive() -> bool:
    w = _worker
    return w is not None and w["proc"].poll() is None


def _read_replies(proc, replies):
    """Reader thread: protocol lines from the worker's stdout → queue."""
    try:
        for line in proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                replies.put(json.loads(line))
            except ValueError:
                pass
    finally:
        replies.put(None)           # worker exited


def _wait_reply(w, what: str) -> dict:
    while True:
        try:
            msg = w["replies"].get(timeout=1.0)
        except queue.Empty:
            if w["proc"].poll() is not None and w["replies"].empty():
                raise RuntimeError(f"Fish worker exited during {what} (code {w['proc'].returncode})")
            continue
        if msg is None:
            raise RuntimeError(f"Fish worker exited during {what} (code {w['proc'].poll()})")
        return msg


def _start_worker(dev) -> float:
    """Start the worker on `dev` and wait until both models are loaded. Returns load seconds."""
    global _worker
    with _worker_lock:
        _stop_worker()
        env = os.environ.copy()
        if dev == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            gpu_count = torch.cuda.device_count()
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(gpu_count))
        env["PYTHONPATH"] = str(FISH_REPO_DIR)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        print(f"[{_ts()} FISH] Starting worker — loading models ONCE on {resolve_device(dev)}")
        proc = subprocess.Popen(
            [
                sys.executable, "-c",
                "import runpy,sys; runpy.run_path(sys.argv[1], run_name='__main__')",
                str(_WORKER_SCRIPT), str(FISH_MODEL_DIR), str(FISH_DAC_CKPT), resolve_device(dev),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            cwd=FISH_REPO_DIR,
            text=True,
            encoding="utf-8",
        )
        w = {"proc": proc, "replies": queue.Queue(), "device": dev}
        threading.Thread(target=_read_replies, args=(proc, w["replies"]), daemon=True).start()
        try:
            msg = _wait_reply(w, "model load")
            if msg.get("event") != "ready":
                raise RuntimeError(f"Fish worker failed to load: {msg.get('error', msg)}")
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            raise
        _worker = w
        print(f"[{_ts()} FISH] Worker ready — models loaded in {msg.get('load_sec')} s, staying loaded")
        return float(msg.get("load_sec") or 0)


def _stop_worker(reason: str = ""):
    """Stop the worker; this is what actually frees Fish's VRAM."""
    global _worker
    with _worker_lock:
        w, _worker = _worker, None
    if w is None:
        return
    proc = w["proc"]
    if reason:
        print(f"[{_ts()} FISH] Stopping worker ({reason})")
    try:
        if proc.poll() is None:
            try:
                proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _worker_request(payload: dict, what: str) -> dict:
    w = _worker
    if w is None or w["proc"].poll() is not None:
        raise RuntimeError("Fish worker is not running")
    try:
        w["proc"].stdin.write(json.dumps(payload) + "\n")
        w["proc"].stdin.flush()
    except (OSError, ValueError) as e:
        raise RuntimeError(f"Fish worker is not reachable: {e}")
    msg = _wait_reply(w, what)
    if not msg.get("ok"):
        raise RuntimeError(f"Fish {what} failed: {msg.get('error', 'unknown error')}")
    return msg


atexit.register(_stop_worker)

def load_fish(device=None) -> tuple[bool, str]:
    """Load FishSpeech: start the worker process and load the models into memory.

    The models stay loaded (in the worker) until unload_fish() is called.

    Args:
        device: Target device string (e.g. "cuda:0"). If None, resolved via config.

    Returns:
        Tuple of (success: bool, message: str).
    """
    global fish_loaded, fish_device_id
    dev = device if device is not None else resolve_device(None)

    if fish_loaded and fish_device_id != dev:
        print(f"[{_ts()} FISH] Device change {fish_device_id} → {dev}, unloading first")
        unload_fish()

    if fish_loaded and _worker_alive():
        return True, "Fish already loaded"

    # Auto-download model if missing/empty (gated repo: run `huggingface-cli login` first)
    if not FISH_MODEL_DIR.exists() or not any(FISH_MODEL_DIR.iterdir()):
        print(f"[{_ts()} FISH] Downloading OpenAudio S1-mini (Fish 1.4 successor) to {FISH_MODEL_DIR}")
        snapshot_download(
            repo_id="fishaudio/openaudio-s1-mini",
            local_dir=str(FISH_MODEL_DIR),
            local_dir_use_symlinks=False,
            token=os.getenv("HF_TOKEN"),
        )

    try:
        if not FISH_DAC_CKPT.exists():
            raise FileNotFoundError(f"DAC checkpoint missing: {FISH_DAC_CKPT}")

        _start_worker(dev)
        logging.info(f"Fish Speech ready on {dev}")
        fish_loaded = True
        fish_device_id = dev
        return True, f"Fish loaded on {dev}"
    except Exception as e:
        err = f"Fish load failed: {e}"
        logging.error(err)
        return False, err

def unload_fish() -> tuple[bool, str]:
    global fish_loaded, fish_device_id
    _stop_worker("unload")
    fish_loaded = False
    fish_device_id = None
    torch.cuda.empty_cache()
    gc.collect()
    logging.info("Fish Speech unloaded")
    return True, "Fish unloaded"


class FishSpeechDemo:
    def __init__(
        self,
        ref_text: str = "",
        ref_audio: str = "",
        temperature: float = 0.7,
        top_p: float = 0.7,
        max_tokens: int = 0,
        speed: float = 1.0,
        de_reverb: float = 0.7,
        de_ess: float = 0.0,
        gpu_id: str = "0",
    ):
        print(f"[{_ts()} FISH] Initializing FishSpeechDemo — reference encoding ONCE")

        self.ref_text = (ref_text or "").strip()
        self.ref_audio_raw = Path(ref_audio)
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens or 0
        self.speed = speed
        self.de_reverb = de_reverb
        self.de_ess = de_ess
        self.gpu_id = gpu_id

        self.repo_dir = FISH_REPO_DIR
        self.temp_dir = Path(tempfile.mkdtemp(dir=str(OUTPUT_DIR)))
        _register_temp_dir(self.temp_dir)

        # Trim reference once
        wav, sr = sf.read(self.ref_audio_raw)
        if len(wav) / sr > 29.0:
            wav = wav[:int(29.0 * sr)]
            safe_path = self.temp_dir / f"ref_trimmed_{uuid.uuid4().hex}.wav"
            sf.write(safe_path, wav, sr)
            self.ref_audio = safe_path
        else:
            self.ref_audio = self.ref_audio_raw




        # ENCODE REFERENCE ONCE (the worker keeps the codes in memory)
        self._attempts: dict[str, int] = {}
        self._encode_reference()

    def _encode_reference(self):
        """Make sure the worker is running (models loaded) and holds this job's reference."""
        global fish_loaded, fish_device_id
        if not _worker_alive():
            dev = self.gpu_id if self.gpu_id is not None else resolve_device(None)
            print(f"[{_ts()} FISH] Worker not running → (re)loading models on {dev}")
            _start_worker(dev)
            fish_loaded = True
            fish_device_id = dev
        print(f"[{_ts()} FISH] Encoding reference audio ONCE...")
        _worker_request({"op": "encode", "audio": str(self.ref_audio)}, "reference encoding")
        print(f"[{_ts()} FISH] Reference encoded — codes cached")

    def infer(self, text: str, output_wav: str) -> tuple[str, float]:
        chunk = text.strip()
        if not chunk:
            raise ValueError("Empty text chunk")





        # First attempt at a chunk uses the same seed the CLI used (42); a retry of
        # the same chunk gets a new seed so it does not repeat the same output.
        attempt = self._attempts.get(chunk, 0)
        self._attempts[chunk] = attempt + 1

        raw_wav = self.temp_dir / f"raw_{uuid.uuid4().hex}.wav"
        try:
            if not _worker_alive():          # e.g. stopped after a failed chunk
                self._encode_reference()
            _worker_request(
                {
                    "op": "tts",
                    "text": chunk,
                    "prompt_text": self.ref_text,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "max_new_tokens": self.max_tokens,
                    "seed": 42 + attempt,
                    "out": str(raw_wav),
                },
                "generation",
            )
        except Exception:
            # Fish failed on this chunk: unload, so the retry reloads and tries again
            _stop_worker("chunk failed → will reload on retry")
            raise

        # Load and resample
        wav, sr = sf.read(raw_wav)
        raw_wav.unlink(missing_ok=True)
        wav_24k = resample_poly(wav, 24000, sr) if sr != 24000 else wav

        # Post-process
        temp_wav = self.temp_dir / f"temp_{uuid.uuid4().hex}.wav"
        sf.write(temp_wav, wav_24k, 24000, subtype="PCM_16")
        processed = post_process_fish(str(temp_wav), self.speed, self.de_reverb, self.de_ess)

        # Final output
        final_path = Path(output_wav)
        Path(processed).replace(final_path)
        duration = len(wav_24k) / 24000

        return str(final_path), duration

    def __del__(self):
        if hasattr(self, "temp_dir") and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)    