"""Fresh-seed evaluation of the exact ONNX artifact with referee MCTS."""

import argparse
import json
import time
from pathlib import Path

from colony_one.onnx_runner import OnnxEvaluator
from training_games import play


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=200000)
    p.add_argument(
        "--report", type=Path, default=Path(__file__).with_name("evaluation_report.json")
    )
    args = p.parse_args()
    evaluator = OnnxEvaluator(args.model)
    start = time.time()
    results = []
    for i in range(args.games):
        outcome, _, actions = play(evaluator, args.seed + i)
        results.append({"seed": args.seed + i, "win": outcome == 1, "actions": actions})
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{args.games}: {sum(r['win'] for r in results)} wins", flush=True)
    outcome, _, actions = play(evaluator, 0)
    report = {
        "model": str(args.model.resolve()),
        "bytes": args.model.stat().st_size,
        "games": args.games,
        "wins": sum(r["win"] for r in results),
        "win_rate": sum(r["win"] for r in results) / args.games,
        "seed_start": args.seed,
        "simulations": 60,
        "seconds": time.time() - start,
        "validator_seed_0": {"win": outcome == 1, "actions": actions},
        "results": results,
    }
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
