"""Independent final opponent suite, with tournament MCTS and paired colours."""

import hashlib
import json

from colony_one.onnx_runner import OnnxEvaluator
from train_level4 import ROOT, arena
from train_level4_resnet import DEST


def main():
    candidate = OnnxEvaluator(ROOT / "model.onnx")
    report = {
        "simulations": 100,
        "seed_start": 2000000,
        "model_sha256": hashlib.sha256((ROOT / "model.onnx").read_bytes()).hexdigest(),
        "opponents": {},
    }
    for name, opponent, n in [
        ("compact_champion", OnnxEvaluator(DEST / "compact_champion.onnx"), 100),
        ("level3", OnnxEvaluator(ROOT / "level3_baseline.onnx"), 40),
        ("greedy", "greedy", 40),
    ]:
        result = arena(candidate, opponent, n, 2000000)
        report["opponents"][name] = result
        print(name, {k: v for k, v in result.items() if k != "results"}, flush=True)
        (DEST / "final_evaluation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
