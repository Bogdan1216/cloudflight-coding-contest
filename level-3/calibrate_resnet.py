"""Small held-out screening of policy-logit calibration; promotion is separate."""

import argparse
import json

import torch
from colony_one.onnx_runner import OnnxEvaluator
from train_level4 import arena
from train_level4_resnet import DEST, ResidualNet, export_checked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=int, default=0)
    args = p.parse_args()
    rival = OnnxEvaluator(DEST / "compact_champion.onnx")
    reports = []
    for scale in (2.0, 3.0):
        model = ResidualNet()
        model.load_state_dict(
            torch.load(DEST / f"candidate_{args.checkpoint}.pt", weights_only=True)
        )
        with torch.no_grad():
            model.policy[-1].weight.mul_(scale)
            model.policy[-1].bias.mul_(scale)
        path = DEST / f"calibrated_{args.checkpoint}_{int(scale)}.onnx"
        export_checked(model, path)
        torch.save(model.state_dict(), path.with_suffix(".pt"))
        result = arena(OnnxEvaluator(path), rival, 20, 1500000)
        reports.append({"scale": scale, **result})
        print("calibration", scale, result["wins"], "/20", flush=True)
    (DEST / f"calibration_{args.checkpoint}.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
