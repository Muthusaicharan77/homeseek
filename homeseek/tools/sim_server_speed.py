"""Steps per second of the sim server with rendering, as its client sees it (laptop, env
``hab``).

  python -m homeseek.tools.sim_server_speed --data /mnt/work/data

Starts a server, resets one val episode, drives STEPS steps over ZeroMQ (forward while turning,
spinning where the robot hits something) and writes ``results/03_ros/sim_server_speed.json``.
The time covers the step's motion, render and the transfer of the three images.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from homeseek.bridge_protocol import decode, encode
from homeseek.episode import load_episodes
from homeseek.motion import DT

STEPS = 500
ADDRESS = "tcp://127.0.0.1:5561"


def main() -> None:
    import numpy as np
    import zmq

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--episodes", type=Path, default=Path("data/episodes/pilot.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/03_ros/sim_server_speed.json"))
    a = ap.parse_args()
    episode = next(e for e in load_episodes(a.episodes)
                   if e.split == "val" and e.move is not None)
    server = subprocess.Popen([sys.executable, "-m", "homeseek.sim.server", "--data",
                               str(a.data), "--episodes", str(a.episodes), "--bind", ADDRESS])
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.RCVTIMEO, 120_000)
    socket.setsockopt(zmq.LINGER, 0)
    socket.connect(ADDRESS)

    def ask(kind: str, **meta):
        socket.send_multipart(encode(kind, meta, {}))
        reply, out, arrays = decode(socket.recv_multipart())
        if reply == "error":
            raise RuntimeError(out["message"])
        return out, arrays

    try:
        t0 = time.perf_counter()
        ask("reset", episode_id=episode.episode_id)
        reset_s = time.perf_counter() - t0
        latencies, collided, hit = [], 0, False
        for _ in range(STEPS):
            t0 = time.perf_counter()
            meta, _ = ask("step", v=0.0 if hit else 0.3, w=1.0 if hit else 0.4)
            latencies.append(time.perf_counter() - t0)
            hit = meta["collided"]
            collided += hit
        ask("close")
        server.wait(timeout=60)
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=60)
        socket.close()
        context.term()
    ms = np.array(latencies) * 1000
    result = {"episode_id": episode.episode_id, "steps": STEPS,
              "collided_steps": int(collided),
              "steps_per_second": round(STEPS / (ms.sum() / 1000), 1),
              "step_ms": {"median": round(float(np.median(ms)), 2),
                          "p95": round(float(np.percentile(ms, 95)), 2),
                          "max": round(float(ms.max()), 2)},
              "real_time_factor": round(STEPS * DT / (ms.sum() / 1000), 2),
              "first_reset_s": round(reset_s, 2),
              "python": platform.python_version()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
