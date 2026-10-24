"""Unchanged champion control on exactly the challenger arena seed schedule."""

import json
from pathlib import Path

from league_arena import arena


def main():
    root = Path(__file__).resolve().parent
    art = root / "artifacts"
    p = root / "level-3"
    results = {}
    for name, opponent, pairs in [
        ("calibrated_adversary", p / "level4_resnet/calibrated_0_3.onnx", 20),
        ("second_adversary", p / "level4_resnet/best_challenger.onnx", 20),
        ("level3", p / "level3_baseline.onnx", 10),
        ("greedy", "greedy", 10),
    ]:
        results[name] = arena(art / "champion_v0.onnx", opponent, pairs, 9000000)
        print(name, results[name]["wins"], "/", results[name]["games"], flush=True)
        (art / "data_league/champion_control.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
