"""Verify the selected ONNX model, its scene, and both-side replay targets."""

import hashlib
import json
import time

import numpy as np
import onnx
import torch
from colony_one import ColonyOneEnv, encoding
from colony_one.onnx_runner import OnnxEvaluator
from train_level4 import OUT, ROOT, TournamentNet


def main():
    model = TournamentNet()
    model.load_state_dict(torch.load(OUT / "best.pt", weights_only=True))
    model.eval()
    evaluator = OnnxEvaluator(ROOT / "model.onnx")
    data = np.load(OUT / "replay.npz")
    masks = data["masks"]
    targets = data["policies"]
    values = data["values"]
    obs = data["observations"]
    assert np.all(targets[~masks] == 0)
    np.testing.assert_allclose(targets.sum(1), 1.0, atol=1e-5)
    assert set(np.unique(values)) == {-1.0, 1.0}
    assert set(np.unique(obs[:, 15, 0, 0])) == {0.0, 1.0}
    checks = []
    for batch in (1, 8, 16):
        x = obs[:batch].copy()
        with torch.no_grad():
            p, v = model(torch.from_numpy(x))
        po, vo = evaluator(x)
        assert po.shape == (batch, 4096) and vo.shape == (batch,)
        np.testing.assert_allclose(p.numpy(), po, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(v.numpy(), vo, atol=1e-5, rtol=1e-4)
        assert np.isfinite(po).all() and np.isfinite(vo).all() and (abs(vo) <= 1).all()
        start = time.perf_counter()
        for _ in range(100):
            evaluator(x)
        checks.append(
            {
                "batch": batch,
                "milliseconds": (time.perf_counter() - start) * 10,
                "policy_max_error": float(abs(p.numpy() - po).max()),
                "value_max_error": float(abs(v.numpy() - vo).max()),
            }
        )
    g = onnx.load(ROOT / "model.onnx", load_external_data=False)
    assert g.opset_import[0].version == 17 and not any(t.external_data for t in g.graph.initializer)
    for tensor in [*g.graph.input, *g.graph.output]:
        assert tensor.type.tensor_type.shape.dim[0].dim_param == "batch"
    count = 0
    env = ColonyOneEnv(seed=17)
    sides = set()
    while not env.terminated:
        sides.add(env.current_team)
        for action in env.legal_actions():
            idx = encoding.action_index(action, env.current_team)
            assert encoding.decode_action(idx, env.current_team, env.board) == action
            count += 1
        env.step(env.sample_legal_action_index())
    assert len(sides) == 2
    report = {
        "bytes": (ROOT / "model.onnx").stat().st_size,
        "sha256": hashlib.sha256((ROOT / "model.onnx").read_bytes()).hexdigest(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "replay_positions": len(obs),
        "cyan_positions": int((obs[:, 15, 0, 0] == 0).sum()),
        "magenta_positions": int((obs[:, 15, 0, 0] == 1).sum()),
        "action_round_trips": count,
        "checks": checks,
    }
    (OUT / "verification_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
