"""Small heuristic sweep against the actual GreedyAgent and published MCTS."""

import json
from pathlib import Path

from training_games import HEURISTIC, play, teacher


def main():
    base = {
        "material": 0.55,
        "center": 0.45,
        "capture": 1.5,
        "piece_center": 0.6,
        "kernel_center": 1.2,
    }
    variants = [
        {},
        {"material": 0.25, "center": 0.8},
        {"material": 1.0, "center": 0.25},
        {"capture": 0.5},
        {"capture": 2.5},
        {"kernel_center": 2.5},
        {"piece_center": 0.15},
        {"piece_center": 1.2},
    ]
    reports = []
    for overrides in variants:
        HEURISTIC.update(base)
        HEURISTIC.update(overrides)
        wins = sum(play(teacher, 50000 + i)[0] == 1 for i in range(60))
        report = {
            "parameters": HEURISTIC.copy(),
            "wins": wins,
            "games": 60,
            "seed_start": 50000,
        }
        reports.append(report)
        print(report, flush=True)
    Path(__file__).with_name("prior_sweep.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
