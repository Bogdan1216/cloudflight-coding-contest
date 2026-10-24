"""Measure actual process CPU and per-side search CPU at official MCTS100."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import league_arena as league


def profile(task):
    original = league.mcts.search_action
    searches = {"CYAN": 0.0, "MAGENTA": 0.0}

    def measured(*args, **kwargs):
        start = time.process_time()
        result = original(*args, **kwargs)
        searches[args[1]] += time.process_time() - start
        return result

    league.mcts.search_action = measured
    start = time.process_time()
    try:
        result = league.match(task)
    finally:
        league.mcts.search_action = original
    result["process_cpu_seconds"] = time.process_time() - start
    result["search_cpu_seconds"] = searches
    result["model"] = Path(task[0]).name
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    artifacts = root / "artifacts"
    tasks = [
        (
            str(artifacts / f"{name}.onnx"),
            str(artifacts / "champion_v0.onnx"),
            15000000 + i,
            side,
        )
        for name in ("champion_v0", "candidate_A", "candidate_B", "candidate_C")
        for i in range(2)
        for side in ("CYAN", "MAGENTA")
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(profile, tasks))
    (artifacts / "promotion/runtime.json").write_text(json.dumps(rows, indent=2))
    print("max whole-game process CPU", max(r["process_cpu_seconds"] for r in rows))
    print(
        "max per-side search CPU",
        max(max(r["search_cpu_seconds"].values()) for r in rows),
    )
