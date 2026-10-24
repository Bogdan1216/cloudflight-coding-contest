"""Check numerical agreement and latency of the chosen residual checkpoint."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from colony_one.onnx_runner import OnnxEvaluator
from train_level4_resnet import DEST, ROOT, ResidualNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "model.onnx")
    parser.add_argument("--checkpoint", type=Path, default=DEST / "best.pt")
    args = parser.parse_args()
    m = ResidualNet()
    m.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    m.eval()
    e = OnnxEvaluator(args.model)
    data = np.load(DEST / "replay.npz")
    obs = data["observations"]
    assert (data["policies"][~data["masks"]] == 0).all()
    np.testing.assert_allclose(data["policies"].sum(1), 1, atol=1e-5)
    assert set(np.unique(data["values"])) == {-1, 1}
    checks = []
    for batch in (1, 8, 16):
        x = obs[:batch]
        with torch.no_grad():
            p, v = m(torch.from_numpy(x))
        po, vo = e(x)
        assert po.shape == (batch, 4096) and vo.shape == (batch,)
        np.testing.assert_allclose(p.numpy(), po, atol=2e-5, rtol=2e-4)
        np.testing.assert_allclose(v.numpy(), vo, atol=2e-5, rtol=2e-4)
        assert np.isfinite(po).all() and np.isfinite(vo).all() and (abs(vo) <= 1).all()
        start = time.perf_counter()
        for _ in range(100):
            e(x)
        checks.append(
            {
                "batch": batch,
                "milliseconds": (time.perf_counter() - start) * 10,
                "policy_error": float(abs(p.numpy() - po).max()),
                "value_error": float(abs(v.numpy() - vo).max()),
            }
        )
    g = onnx.load(args.model, load_external_data=False)
    assert g.opset_import[0].version == 17 and not any(t.external_data for t in g.graph.initializer)
    for tensor in [*g.graph.input, *g.graph.output]:
        assert tensor.type.tensor_type.shape.dim[0].dim_param == "batch"
    size = args.model.stat().st_size
    assert size < 5 * 1024 * 1024
    report = {
        "bytes": size,
        "parameters": sum(p.numel() for p in m.parameters()),
        "sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "replay_positions": len(obs),
        "cyan_positions": int((obs[:, 15, 0, 0] == 0).sum()),
        "magenta_positions": int((obs[:, 15, 0, 0] == 1).sum()),
        "checks": checks,
    }
    (DEST / "verification_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
