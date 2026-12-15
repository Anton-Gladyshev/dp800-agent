"""Train a single controller request. No LLM, account, agent prompts or network calls required."""
from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path
import time

from scripts.check_weights import check_selected
from seg.execution import request_identity, check_result, write_json


def execute(request):
    request = Path(request)
    folder = request.parent
    d = json.loads(request.read_text())
    cfg, arm, tag = d["config"], d["arm"], d["tag"]
    cfg["data"]["label_map"] = {int(k): v for k, v in cfg["data"]["label_map"].items()}
    identity = request_identity(cfg, arm, tag)
    if (folder.parent.name, folder.name, request.name) != (arm, tag, "request.json"):
        raise ValueError("Expected RUNS/<arm>/<tag>/request.json")
    if any(d[k] != v for k, v in identity.items()):
        raise ValueError("Request mismatch. Check config and split on worker.")
    result = folder / "summary.json"
    if result.exists():
        check_result(json.loads(result.read_text()), identity)
        print(f"Already finished: {result}")
        return
    claim = folder / "worker.lock"
    with claim.open("x") as f:
        json.dump(dict(host=socket.gethostname(), pid=os.getpid(), slurm_job=os.getenv("SLURM_JOB_ID")), f)
    try:
        start = time.monotonic()
        try:
            check_selected(cfg)
        except Exception as exc:
            # Report a failed trial so the controller can recover. Do not start a GPU job
            # with random initialization when a specific pretrained encoder was requested.
            message = f"Encoder preflight failed: {type(exc).__name__}: {exc}"
            write_json(result, {**identity, "status": "failed", "error": message,
                                "architecture": cfg["model"]["arch"],
                                "wall_seconds": time.monotonic() - start, "job_id": os.getenv("SLURM_JOB_ID")})
            print(f"{arm}/{tag}: {message}")
            return
        # Never pass LLM responses or authorisation data to training jobs.
        from seg.train import run_candidate
        s = run_candidate(cfg, arm, tag, str(folder.parent.parent), save_weights=True, record=False)
        if s.get("status") == "failed" and s.get("data_signature") is None:
            s["data_signature"] = identity["data_signature"]
            write_json(result, s)
        check_result(s, identity)
    finally:
        claim.unlink(missing_ok=True)
    print(f"{arm}/{tag}: {s['status']} → {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request")
    execute(parser.parse_args().request)


if __name__ == "__main__":
    main()
