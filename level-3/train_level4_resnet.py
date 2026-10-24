"""Requested 64-channel, four-block residual network and Level 4 league training."""

import argparse
import json
import shutil

import numpy as np
import torch
from colony_one.baselines import GreedyAgent
from colony_one.onnx_runner import OnnxEvaluator
from torch import nn
from train_level3 import export
from train_level4 import OUT, ROOT, Replay, arena, game

DEST = ROOT / "level4_resnet"
torch.set_num_threads(2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(64, 64, 3, padding=1)
        self.b = nn.Conv2d(64, 64, 3, padding=1)

    def forward(self, x):
        return torch.relu(x + self.b(torch.relu(self.a(x))))


class ResidualNet(nn.Module):
    def __init__(self, bottleneck=128):
        super().__init__()
        self.stem = nn.Conv2d(16, 64, 3, padding=1)
        self.blocks = nn.Sequential(*[Block() for _ in range(4)])
        self.policy = nn.Sequential(
            nn.Conv2d(64, 32, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2048, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, 4096),
        )
        self.value = nn.Sequential(
            nn.Conv2d(64, 16, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(self, observation):
        x = self.blocks(torch.relu(self.stem(observation)))
        return self.policy(x), self.value(x).squeeze(1)


def fit(model, replay, epochs, seed, optimizer):
    rng = np.random.default_rng(seed)
    rows = replay.rows
    # Sampling from the whole reservoir retains old examples with bounded fit memory.
    if len(rows) > 20000:
        rows = [rows[i] for i in rng.choice(len(rows), 20000, replace=False)]
    x = torch.from_numpy(np.stack([r[0] for r in rows]))
    mask = torch.from_numpy(np.stack([r[1] for r in rows]))
    pi = torch.from_numpy(np.stack([r[2] for r in rows]))
    z = torch.tensor([r[3] for r in rows], dtype=torch.float32)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for start in range(0, len(rows), 128):
            # One shuffled permutation per epoch, with every row used once.
            if start == 0:
                order = rng.permutation(len(rows))
            idx = order[start : start + 128]
            p, v = model(x[idx])
            logp = torch.log_softmax(p.masked_fill(~mask[idx], -1e4), 1)
            loss = -(pi[idx] * logp).sum(1).mean() + ((v - z[idx]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{epochs}, loss={total:.4f}", flush=True)


def export_checked(model, path):
    export(model, path)
    size = path.stat().st_size
    if size >= 5 * 1024 * 1024:
        raise RuntimeError(f"Export too large: {size}")
    print(f"export {path.name}: {size} bytes", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--games", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bootstrap-games", type=int, default=80)
    ap.add_argument("--seed", type=int, default=88000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    DEST.mkdir(exist_ok=True)
    torch.manual_seed(args.seed)
    replay = Replay(100000, args.seed)
    historical = np.load(DEST / "replay.npz" if args.resume else OUT / "replay.npz")
    replay.extend(
        list(
            zip(
                historical["observations"],
                historical["masks"],
                historical["policies"],
                historical["values"],
            )
        )
    )
    if args.resume:
        replay.seen = int(historical["seen"])
    if not args.resume:
        shutil.copyfile(OUT / "best.onnx", DEST / "incumbent.onnx")
    champion = OnnxEvaluator(DEST / "incumbent.onnx")
    level3 = OnnxEvaluator(ROOT / "level3_baseline.onnx")
    for i in range(0 if args.resume else args.bootstrap_games):
        rival = GreedyAgent(args.seed + i) if i % 4 < 2 else level3
        players = (
            {"CYAN": champion, "MAGENTA": rival}
            if i % 2 == 0
            else {"MAGENTA": champion, "CYAN": rival}
        )
        _, rows, _ = game(players, args.seed + i, True)
        replay.extend(rows)
        if i % 10 == 0:
            print("bootstrap", i + 1, "replay", len(replay.rows), flush=True)
    model = ResidualNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    reports = []
    pool = [level3, champion]
    learner = champion
    if args.resume:
        reports = json.loads((DEST / "training_report.json").read_text())
        model.load_state_dict(
            torch.load(DEST / f"candidate_{len(reports) - 1}.pt", weights_only=True)
        )
        learner = OnnxEvaluator(DEST / f"candidate_{len(reports) - 1}.onnx")
        pool.extend(OnnxEvaluator(p) for p in sorted(DEST.glob("previous_*.onnx")))
    for iteration in range(len(reports), len(reports) + args.iterations):
        if iteration:
            rng = np.random.default_rng(args.seed + iteration)
            for i in range(args.games):
                rival = learner if rng.random() < 0.75 else pool[int(rng.integers(len(pool)))]
                players = (
                    {"CYAN": learner, "MAGENTA": rival}
                    if i % 2 == 0
                    else {"MAGENTA": learner, "CYAN": rival}
                )
                _, rows, _ = game(players, args.seed + iteration * 10000 + i, True)
                replay.extend(rows)
                if i % 10 == 0:
                    print(
                        "selfplay",
                        iteration,
                        i + 1,
                        "replay",
                        len(replay.rows),
                        flush=True,
                    )
        fit(model, replay, args.epochs, args.seed + iteration, optimizer)
        path = DEST / f"candidate_{iteration}.onnx"
        export_checked(model, path)
        torch.save(model.state_dict(), DEST / f"candidate_{iteration}.pt")
        learner = OnnxEvaluator(path)
        seed = 1200000 + iteration * 1000
        report = {
            "iteration": iteration,
            "replay_positions": len(replay.rows),
            "training_simulations": 50,
            "evaluation_simulations": 100,
        }
        report["incumbent"] = arena(learner, champion, 100, seed)
        print("vs incumbent", report["incumbent"]["wins"], "/100", flush=True)
        report["level3"] = arena(learner, level3, 20, seed + 100)
        report["greedy"] = arena(learner, "greedy", 20, seed + 200)
        report["promoted"] = report["incumbent"]["wins"] >= 55
        if report["promoted"]:
            shutil.copyfile(DEST / "incumbent.onnx", DEST / f"previous_{iteration}.onnx")
            shutil.copyfile(path, DEST / "incumbent.onnx")
            shutil.copyfile(path, DEST / "best.onnx")
            torch.save(model.state_dict(), DEST / "best.pt")
            champion = OnnxEvaluator(DEST / "best.onnx")
        pool.append(learner)
        reports.append(report)
        (DEST / "training_report.json").write_text(json.dumps(reports, indent=2))
        replay.save(DEST / "replay.npz")
        print("round complete", iteration, "promoted", report["promoted"], flush=True)
    selected = DEST / "incumbent.onnx"
    shutil.copyfile(selected, ROOT / "model.onnx")
    shutil.copyfile(selected, ROOT.parent / "model.onnx")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
