# routes/job_status.py
"""
GET /job_status → what (if anything) this endpoint is generating right now.

Response:
    {
      "busy": true,
      "job": {
        "job_id": "...", "engine": "xtts",
        "stage": "preparing" | "generating" | "finalizing",
        "message": "Chunk 3/12",
        "current": 3, "total": 12, "unit": "chunk",
        "percent": 25.0, "elapsed_sec": 41.2, "eta_sec": 120.5,
        ...
      },
      "last_job": { ...same shape, stage "finished", http_status ... } | null
    }

Never blocks, safe to poll (the UI polls it every ~0.5s during generation).
"""
from flask import jsonify
from . import bp
import job_state


@bp.route("/job_status", methods=["GET"])
def job_status():
    return jsonify(job_state.snapshot())
