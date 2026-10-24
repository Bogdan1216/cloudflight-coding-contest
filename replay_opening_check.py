"""Repeated-seed MCTS800 confirmation of noisy early value-gap hypotheses."""

import json

import numpy as np

from contest_runtime import configure_imports

configure_imports()

from colony_one.onnx_runner import OnnxEvaluator

from replay_reanalysis import ART, OUT, q, restore, search
from replay_reconstruct import parse

if __name__ == "__main__":
    records = json.loads((OUT / "critical_analysis.json").read_text())
    ev = OnnxEvaluator(ART / "champion_before_replay_training.onnx")
    results = []
    for r in records:
        if r["ply"] > 8 or not r["reason"] or r["outcome"] > 0:
            continue
        rows, _ = parse(r["game_id"])
        row = rows[r["ply"] - 1]
        m = row["meta"]
        e = restore(row["obs"], m["side"], m["round"], m["actions_left"])
        gaps = []
        for seed in range(25000000, 25000005):
            values = []
            for action in (r["played_action"], r["best_safe_alternative"]):
                child = e.clone()
                child.step(action)
                values.append(
                    (1.0 if child.winner == e.current_team else -1.0)
                    if child.terminated
                    else q(search(child, ev, 800, seed))
                    * (1 if child.current_team == e.current_team else -1)
                )
            gaps.append(values[1] - values[0])
        results.append(
            {
                "game_id": r["game_id"],
                "ply": r["ply"],
                "paired_mcts800_gaps": gaps,
                "stable_substantial_gap": bool(min(gaps) > 0 and np.mean(gaps) >= 0.3),
            }
        )
        (OUT / "opening_error_confirmation.json").write_text(json.dumps(results, indent=2))
        print(results[-1], flush=True)
