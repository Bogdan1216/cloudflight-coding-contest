"""Generate MCTS policy/outcome targets without needing PyTorch installed."""

import argparse
import json
from pathlib import Path

import numpy as np
from training_games import play, teacher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    records = []
    wins = 0
    for i in range(args.games):
        outcome, rows, actions = play(teacher, args.seed + i, True)
        records.extend(rows)
        wins += outcome == 1
        if i % 50 == 0:
            print(f"{i + 1}/{args.games}, wins={wins}, positions={len(records)}", flush=True)
    np.savez_compressed(
        root / "bootstrap.npz",
        observations=np.stack([r[0] for r in records]),
        masks=np.stack([r[1] for r in records]),
        policies=np.stack([r[2] for r in records]),
        values=np.array([r[3] for r in records], np.float32),
    )
    (root / "bootstrap_report.json").write_text(
        json.dumps(
            {
                "games": args.games,
                "wins": wins,
                "win_rate": wins / args.games,
                "seed_start": args.seed,
                "simulations": 60,
                "positions": len(records),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
