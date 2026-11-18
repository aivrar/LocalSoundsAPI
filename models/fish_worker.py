# models/fish_worker.py
"""
Persistent Fish Speech worker.

Started once by models/fish.py when Fish is loaded, and kept alive until Fish
is unloaded. It loads the text2semantic model and the DAC codec ONE time and
then serves requests, so a multi-chunk job no longer reloads the models for
every chunk.

It runs the same upstream code, with the same arguments, as the two command
line tools it replaces:
    python -m fish_speech.models.dac.inference            (encode / decode)
    python -m fish_speech.models.text2semantic.inference  (text -> codes)

Protocol: one JSON object per line.
    stdin   {"op": "encode", "audio": path}
            {"op": "tts", "text", "prompt_text", "temperature", "top_p",
             "max_new_tokens", "seed", "out": wav path}
            {"op": "ping"} / {"op": "quit"}
    stdout  {"event": "ready", "load_sec": s}   once, after the models load
            {"ok": true, ...} or {"ok": false, "error": "..."} per request
All logging (loguru, tqdm, prints) goes to stderr, which is the server log.

Launch (cwd = the fish-speech repo, PYTHONPATH = the fish-speech repo):
    python -c "import runpy,sys; runpy.run_path(sys.argv[1], run_name='__main__')" \
        fish_worker.py <text2semantic dir> <dac checkpoint> <device>
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

# Keep the real stdout for the protocol only; send everything else to stderr.
_proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
sys.stdout = sys.stderr


def _reply(**obj):
    _proto.write(json.dumps(obj) + "\n")
    _proto.flush()


def main():
    ckpt, dac_ckpt, device = sys.argv[-3], sys.argv[-2], sys.argv[-1]

    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from loguru import logger

    from fish_speech.models.dac.inference import load_model as load_dac
    from fish_speech.models.text2semantic.inference import generate_long, init_model

    t0 = time.time()
    logger.info(f"[FISH WORKER] Loading models on {device} (once) ...")
    model, decode_one_token = init_model(Path(ckpt), device, torch.bfloat16, compile=False)
    with torch.device(device):
        model.setup_caches(
            max_batch_size=1,
            max_seq_len=model.config.max_seq_len,
            dtype=next(model.parameters()).dtype,
        )
    dac = load_dac("modded_dac_vq", dac_ckpt, device=device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_sec = round(time.time() - t0, 2)
    logger.info(f"[FISH WORKER] Models loaded in {load_sec} s; staying loaded")
    _reply(event="ready", load_sec=load_sec)

    prompt_tokens = None  # reference codes, encoded once per job

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")

            if op == "quit":
                break

            if op == "ping":
                _reply(ok=True)

            elif op == "encode":
                with torch.no_grad():
                    audio, sr = torchaudio.load(req["audio"])
                    if audio.shape[0] > 1:
                        audio = audio.mean(0, keepdim=True)
                    audio = torchaudio.functional.resample(audio, sr, dac.sample_rate)
                    audios = audio[None].to(device)
                    lengths = torch.tensor([audios.shape[2]], device=device, dtype=torch.long)
                    indices, _ = dac.encode(audios, lengths)
                    if indices.ndim == 3:
                        indices = indices[0]
                # same values the CLI wrote to fake.npy and read back
                prompt_tokens = torch.from_numpy(indices.cpu().numpy())
                logger.info(f"[FISH WORKER] Reference encoded: indices {tuple(prompt_tokens.shape)}")
                _reply(ok=True, frames=int(prompt_tokens.shape[1]))

            elif op == "tts":
                if prompt_tokens is None:
                    raise RuntimeError("no reference encoded yet")
                t1 = time.time()
                seed = int(req.get("seed", 42))
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(seed)

                codes, result = [], None
                for response in generate_long(
                    model=model,
                    device=device,
                    decode_one_token=decode_one_token,
                    text=req["text"],
                    num_samples=1,
                    max_new_tokens=int(req.get("max_new_tokens", 0)),
                    top_p=float(req.get("top_p", 0.7)),
                    repetition_penalty=1.1,
                    temperature=float(req.get("temperature", 0.7)),
                    compile=False,
                    iterative_prompt=True,
                    chunk_length=300,
                    prompt_text=[req.get("prompt_text", "")],
                    prompt_tokens=[prompt_tokens],
                ):
                    if response.action == "sample":
                        codes.append(response.codes)
                    elif response.action == "next":
                        if codes:
                            result = torch.cat(codes, dim=1)
                        codes = []
                if result is None:
                    raise RuntimeError("Fish generated no audio codes")

                with torch.no_grad():
                    indices = torch.from_numpy(result.cpu().numpy()).to(device).long()
                    assert indices.ndim == 2, f"Expected 2D indices, got {indices.ndim}"
                    lens = torch.tensor([indices.shape[1]], device=device, dtype=torch.long)
                    fake_audios, _ = dac.decode(indices, lens)
                    wav = fake_audios[0, 0].float().cpu().numpy()
                sf.write(req["out"], wav, dac.sample_rate)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _reply(ok=True, sample_rate=int(dac.sample_rate),
                       tokens=int(indices.shape[1]), sec=round(time.time() - t1, 2))

            else:
                _reply(ok=False, error=f"unknown op: {op}")

        except Exception as e:  # the parent restarts the worker before retrying
            logger.error(traceback.format_exc())
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            _reply(ok=False, error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
