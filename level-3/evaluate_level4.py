"""Held-out paired-side evaluation of the final Level 4 artifact."""

import argparse
import json

from colony_one.onnx_runner import OnnxEvaluator
from train_level4 import OUT, ROOT, arena


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=80)
    p.add_argument("--seed", type=int, default=950000)
    args = p.parse_args()
    reports = json.loads((OUT / "training_report.json").read_text())
    promotions = [r for r in reports if r["promoted"]]
    predecessor = (
        OUT / f"champion_before_{promotions[-1]['iteration']}.onnx"
        if promotions
        else ROOT / "level3_baseline.onnx"
    )
    candidate = OnnxEvaluator(ROOT / "model.onnx")
    results = {
        "simulations": 100,
        "games_per_opponent": args.games,
        "seed_start": args.seed,
        "promotions": [r["iteration"] for r in promotions],
        "opponents": {},
    }
    for name, opponent in [
        ("previous_champion", OnnxEvaluator(predecessor)),
        ("level3", OnnxEvaluator(ROOT / "level3_baseline.onnx")),
        ("greedy", "greedy"),
    ]:
        result = arena(candidate, opponent, args.games, args.seed)
        results["opponents"][name] = result
        print(name, {k: v for k, v in result.items() if k != "results"}, flush=True)
        (OUT / "evaluation_report.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
