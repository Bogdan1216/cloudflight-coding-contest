"""Reproducible Level 3 training. All transitions/search/legal masks use the engine."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from colony_one import encoding
from colony_one.onnx_runner import OnnxEvaluator
from torch import nn
from training_games import CENTER, MATERIAL, play, teacher

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parent


class PolicyValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Flatten(),
            nn.Linear(encoding.NUM_PLANES * 64, 96),
            nn.ReLU(),
            nn.Linear(96, 64),
            nn.ReLU(),
        )
        self.policy = nn.Linear(64, encoding.NUM_ACTIONS)
        self.value = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1), nn.Tanh())
        self.register_buffer("center", torch.from_numpy(CENTER.copy()))
        self.register_buffer("material", torch.from_numpy(MATERIAL.copy()))
        self.register_buffer("capture_weights", torch.tensor([1.0, 2.0, 1.7, 1.5, 2.5, 5.0]))
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)
        nn.init.zeros_(self.value[2].weight)
        nn.init.zeros_(self.value[2].bias)

    def forward(self, observation):
        x = self.trunk(observation)
        b = observation.reshape(-1, encoding.NUM_PLANES, 64)
        own, enemy = b[:, :6, :], b[:, 6:12, :]
        material = ((own.sum(2) - enemy.sum(2)) * self.material).sum(1)
        central = ((own[:, 5, :] - enemy[:, 5, :]) * self.center).sum(1)
        capture = (enemy * self.capture_weights.unsqueeze(0).unsqueeze(2)).sum(1)
        delta = self.center.unsqueeze(0) - self.center.unsqueeze(1)
        prior = 1.5 * capture.unsqueeze(1) + (0.6 + 1.2 * own[:, 5, :].unsqueeze(2)) * delta
        return self.policy(x) + prior.flatten(1), torch.tanh(
            material + 0.25 * central + self.value(x).squeeze(1)
        )


def export(model, path):
    import onnx

    model.eval()
    torch.onnx.export(
        model,
        torch.zeros(1, 16, 8, 8),
        str(path),
        input_names=["observation"],
        output_names=["policy", "value"],
        dynamic_axes={k: {0: "batch"} for k in ["observation", "policy", "value"]},
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    # The shipped evaluator's allow-list omits Constant, despite documenting it.
    # Store every exporter-created literal as an embedded initializer instead.
    graph = onnx.load(str(path))
    keep = []
    for node in graph.graph.node:
        if node.op_type == "Constant":
            literal = onnx.helper.get_attribute_value(
                next(a for a in node.attribute if a.name == "value")
            )
            literal.name = node.output[0]
            graph.graph.initializer.append(literal)
        else:
            keep.append(node)
    del graph.graph.node[:]
    graph.graph.node.extend(keep)
    graph.graph.output[0].type.tensor_type.shape.dim[1].dim_value = encoding.NUM_ACTIONS
    onnx.checker.check_model(graph)
    onnx.save_model(graph, str(path), save_as_external_data=False)


def fit(model, records, epochs, seed):
    rng = np.random.default_rng(seed)
    observations = torch.from_numpy(np.stack([r[0] for r in records]))
    masks = torch.from_numpy(np.stack([r[1] for r in records]))
    targets = torch.from_numpy(np.stack([r[2] for r in records]))
    values = torch.tensor([r[3] for r in records], dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for indices in np.array_split(
            rng.permutation(len(records)), max(1, (len(records) + 127) // 128)
        ):
            p, v = model(observations[indices])
            logp = torch.log_softmax(p.masked_fill(~masks[indices], -1e4), 1)
            pl = -(targets[indices] * logp).sum(1).mean()
            vl = ((v - values[indices]) ** 2).mean()
            loss = pl + vl
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total += loss.item()
        if epoch in (0, epochs - 1):
            print(f"epoch={epoch + 1} loss_sum={total:.4f}", flush=True)


def evaluate(path, games, seed):
    evaluator = OnnxEvaluator(path)
    results = []
    start = time.time()
    for i in range(games):
        win, _, actions = play(evaluator, seed + i)
        results.append({"seed": seed + i, "win": win == 1, "actions": actions})
        print(
            f"eval {i + 1}/{games} wins={sum(r['win'] for r in results)} actions={actions}",
            flush=True,
        )
    return {
        "games": games,
        "wins": sum(r["win"] for r in results),
        "win_rate": sum(r["win"] for r in results) / games,
        "seconds": time.time() - start,
        "simulations": 60,
        "seed_start": seed,
        "results": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=80)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--evaluate", type=Path)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--bootstrap", type=Path, help="Optional pre-generated teacher data")
    args = ap.parse_args()
    if args.evaluate:
        report = evaluate(args.evaluate, args.eval_games, args.seed)
        print(json.dumps(report, indent=2))
        return
    torch.manual_seed(args.seed)
    model = PolicyValue()
    records = []
    reports = []
    best = -1
    evaluator = teacher
    bootstrap_games = 0
    if args.bootstrap:
        data = np.load(args.bootstrap)
        records = list(zip(data["observations"], data["masks"], data["policies"], data["values"]))
        fit(model, records, args.epochs, args.seed)
        export(model, ROOT / "model.onnx")
        torch.save(model.state_dict(), ROOT / "best.pt")
        initial = evaluate(ROOT / "model.onnx", args.eval_games, 100000)
        initial["iteration"] = -1
        bootstrap_report = ROOT / "bootstrap_report.json"
        initial["training_games"] = (
            json.loads(bootstrap_report.read_text())["games"] if bootstrap_report.exists() else None
        )
        bootstrap_games = initial["training_games"] or 0
        reports.append(initial)
        best = initial["win_rate"]
        evaluator = OnnxEvaluator(ROOT / "model.onnx")
    for iteration in range(args.iterations):
        wins = 0
        for game in range(args.games):
            win, rows, actions = play(evaluator, args.seed + iteration * 10000 + game, True)
            records.extend(rows)
            wins += win == 1
            if game % 5 == 0 or game == args.games - 1:
                print(
                    f"iteration={iteration} game={game + 1}/{args.games} wins={wins} examples={len(records)} actions={actions}",
                    flush=True,
                )
        # Bound replay memory; preserve recent data while retaining initial teacher games.
        if len(records) > 20000:
            records = records[-20000:]
        fit(model, records, args.epochs, args.seed + iteration)
        path = ROOT / f"candidate_{iteration}.onnx"
        export(model, path)
        report = evaluate(path, args.eval_games, 100000)
        report["iteration"] = iteration
        report["training_games"] = bootstrap_games + (iteration + 1) * args.games
        reports.append(report)
        if report["win_rate"] > best:
            best = report["win_rate"]
            export(model, ROOT / "model.onnx")
            torch.save(model.state_dict(), ROOT / "best.pt")
        (ROOT / "training_report.json").write_text(json.dumps(reports, indent=2))
        evaluator = OnnxEvaluator(ROOT / "model.onnx")
    np.savez_compressed(
        ROOT / "training_data.npz",
        observations=np.stack([r[0] for r in records]),
        masks=np.stack([r[1] for r in records]),
        policies=np.stack([r[2] for r in records]),
        values=np.array([r[3] for r in records], np.float32),
    )


if __name__ == "__main__":
    main()
