import os, gc
import threading
from pathlib import Path
import torch
from transformers import ClapModel, ClapProcessor
from huggingface_hub import snapshot_download

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

MODEL_DIR = Path(__file__).parent.parent / "models" / "clap-htsat-unfused"

# This PR adds the real model.safetensors (600 MB) to laion’s repo
REPO_ID = "laion/clap-htsat-unfused"
REVISION = "refs/pr/3"      # contains model.safetensors + everything else

_clap_model = None
_processor = None

# CLAP is shared by Stable Audio and ACE-Step, which can now be loaded (and run)
# at the same time. Owners are reference-counted so unloading one engine doesn't
# pull CLAP out from under the other.
_lock = threading.RLock()
_owners: set = set()

def load_clap(device="cuda:0", owner=None):  # Changed: Accept dynamic device
    with _lock:
        result = _load_clap_locked(device)   # raises on failure → owner not recorded
        if owner:
            _owners.add(owner)
        return result


def _load_clap_locked(device):
    global _clap_model, _processor
    if _clap_model is not None:
        return _clap_model, _processor

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[CLAP] Checking {MODEL_DIR} ...")

    # Only trigger download if the big file is missing (fast check)
    if not (MODEL_DIR / "model.safetensors").exists():
        print("[CLAP] Downloading full model (with safetensors) – this can take 20–90 seconds ...")
        snapshot_download(
            repo_id=REPO_ID,
            revision=REVISION,
            local_dir=str(MODEL_DIR),
            local_dir_use_symlinks=False,
            max_workers=8,          # faster + resume support
            tqdm_class=None,        # we print our own messages
        )
        print("[CLAP] Download complete")

    model = ClapModel.from_pretrained(str(MODEL_DIR)).to(device).eval()
    processor = ClapProcessor.from_pretrained(str(MODEL_DIR))
    _clap_model, _processor = model, processor   # only publish a complete pair
    print(f"[CLAP] Loaded on {device}")
    return _clap_model, _processor


def unload_clap(owner=None) -> None:
    """Release `owner`'s use of CLAP; unload it from GPU memory once no engine owns it.

    Deletes the objects, clears PyTorch cache. Safe to call even if nothing is loaded.
    """
    with _lock:
        if owner:
            _owners.discard(owner)
        if _owners:
            print(f"[CLAP] Still used by {sorted(_owners)} → keeping it loaded")
            return
        _unload_clap_locked()


def _unload_clap_locked() -> None:
    global _clap_model, _processor
    if _clap_model is not None:
        del _clap_model
        _clap_model = None
    if _processor is not None:
        del _processor
        _processor = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    print("[UNLOAD] CLAP unloaded.")