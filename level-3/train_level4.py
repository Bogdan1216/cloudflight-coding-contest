"""Level 4 self-play, reservoir replay, opponent league and conservative arena."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from colony_one import ColonyOneEnv, encoding, mcts
from colony_one.baselines import GreedyAgent
from colony_one.onnx_runner import OnnxEvaluator
from torch import nn
from train_level3 import PolicyValue, export

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "level4"
torch.set_num_threads(2)


class TournamentNet(PolicyValue):
    """Warm-started evaluator plus a spatial residual branch; under 3 MiB."""

    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1024, 64),
            nn.ReLU(),
        )
        self.extra_policy = nn.Linear(64, encoding.NUM_ACTIONS)
        self.extra_value = nn.Linear(64, 1)
        for layer in [self.extra_policy, self.extra_value]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, observation):
        # Same prior as the Level 3 model; all legality remains in the engine.
        x = self.trunk(observation)
        s = self.spatial(observation)
        b = observation.reshape(-1, 16, 64)
        own, enemy = b[:, :6, :], b[:, 6:12, :]
        material = ((own.sum(2) - enemy.sum(2)) * self.material).sum(1)
        central = ((own[:, 5, :] - enemy[:, 5, :]) * self.center).sum(1)
        capture = (enemy * self.capture_weights.unsqueeze(0).unsqueeze(2)).sum(1)
        delta = self.center.unsqueeze(0) - self.center.unsqueeze(1)
        prior = 1.5 * capture.unsqueeze(1) + (0.6 + 1.2 * own[:, 5, :].unsqueeze(2)) * delta
        p = self.policy(x) + prior.flatten(1) + self.extra_policy(s)
        v = torch.tanh(
            material + 0.25 * central + self.value(x).squeeze(1) + self.extra_value(s).squeeze(1)
        )
        return p, v


def game(players, seed, collect=False):
    env = ColonyOneEnv(seed=seed)
    rngs = {team: np.random.default_rng(seed) for team in ("CYAN", "MAGENTA")}
    config = mcts.MCTSConfig(simulations=50 if collect else 100)
    rows = []
    while not env.terminated:
        team = env.current_team
        agent = players[team]
        if isinstance(agent, GreedyAgent):
            action = agent.select(env.board, team, env.actions_left, env.round_number)
        elif collect:
            obs = env.observation()
            mask = env.legal_mask()
            root = mcts.run(
                env.board,
                team,
                env.actions_left,
                env.round_number,
                agent,
                config,
                rng=rngs[team],
            )
            target = mcts.policy_target(root)
            assert np.all(target[~mask] == 0) and abs(target.sum() - 1) < 1e-5
            temperature = max(0.25, mcts.warmup_temperature(env.action))
            idx = mcts.select_action_index(root, temperature, rngs[team])
            action = encoding.decode_action(idx, team, env.board)
            rows.append((obs, mask, target, team))
        else:
            action = mcts.search_action(
                env.board,
                team,
                env.actions_left,
                env.round_number,
                agent,
                config,
                rng=rngs[team],
            )
        if action is None:
            raise RuntimeError("No legal action in nonterminal state")
        env.step(action)
    return (
        env.winner,
        [(o, m, p, 1.0 if team == env.winner else -1.0) for o, m, p, team in rows],
        env.action - 1,
    )


def arena(candidate, opponent, games, seed):
    assert games % 2 == 0
    scores = []
    start = time.time()
    for pair in range(games // 2):
        for side in ("CYAN", "MAGENTA"):
            other = "MAGENTA" if side == "CYAN" else "CYAN"
            rival = GreedyAgent(seed + pair) if opponent == "greedy" else opponent
            winner, _, actions = game({side: candidate, other: rival}, seed + pair)
            scores.append(
                {
                    "seed": seed + pair,
                    "side": side,
                    "win": winner == side,
                    "actions": actions,
                }
            )
            if games >= 100 and len(scores) % 20 == 0:
                print(
                    f"arena {len(scores)}/{games}, wins={sum(r['win'] for r in scores)}",
                    flush=True,
                )
    wins = sum(r["win"] for r in scores)
    return {
        "wins": wins,
        "games": games,
        "rate": wins / games,
        "cyan_wins": sum(r["win"] for r in scores if r["side"] == "CYAN"),
        "magenta_wins": sum(r["win"] for r in scores if r["side"] == "MAGENTA"),
        "seconds": time.time() - start,
        "results": scores,
    }


def wilson_low(w, n):
    z = 1.96
    p = w / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (
        1 + z * z / n
    )


class Replay:
    def __init__(self, capacity, seed):
        self.rows = []
        self.seen = 0
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)

    def extend(self, rows):
        for row in rows:
            self.seen += 1
            if len(self.rows) < self.capacity:
                self.rows.append(row)
            else:
                j = int(self.rng.integers(self.seen))
                if j < self.capacity:
                    self.rows[j] = row

    def save(self, path):
        np.savez_compressed(
            path,
            observations=np.stack([r[0] for r in self.rows]),
            masks=np.stack([r[1] for r in self.rows]),
            policies=np.stack([r[2] for r in self.rows]),
            values=np.array([r[3] for r in self.rows], np.float32),
            seen=self.seen,
        )


def fit(model, replay, epochs, seed):
    model.train()
    rng = np.random.default_rng(seed)
    rows = replay.rows
    x = torch.from_numpy(np.stack([r[0] for r in rows]))
    mask = torch.from_numpy(np.stack([r[1] for r in rows]))
    pi = torch.from_numpy(np.stack([r[2] for r in rows]))
    z = torch.tensor([r[3] for r in rows], dtype=torch.float32)
    extra = (
        list(model.spatial.parameters())
        + list(model.extra_policy.parameters())
        + list(model.extra_value.parameters())
    )
    extra_ids = {id(p) for p in extra}
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if id(p) not in extra_ids],
                "lr": 0.0001,
            },
            {"params": extra, "lr": 0.0005},
        ],
        weight_decay=0.0001,
    )
    for epoch in range(epochs):
        total = 0.0
        for idx in np.array_split(rng.permutation(len(rows)), max(1, math.ceil(len(rows) / 128))):
            logits, v = model(x[idx])
            logp = torch.log_softmax(logits.masked_fill(~mask[idx], -1e4), 1)
            loss = -(pi[idx] * logp).sum(1).mean() + 1.5 * ((v - z[idx]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{epochs} loss={total:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=4)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--arena-games", type=int, default=40)
    ap.add_argument("--seed", type=int, default=44000)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Continue champion and persisted reservoir replay",
    )
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = TournamentNet()
    model.load_state_dict(torch.load(ROOT / "best.pt", weights_only=True), strict=False)
    best = OUT / "best.onnx"
    if not args.resume:
        export(model, best)
        torch.save(model.state_dict(), OUT / "best.pt")
    baseline = OnnxEvaluator(ROOT / "level3_baseline.onnx")
    replay = Replay(20000, args.seed)
    pool = [ROOT / "level3_baseline.onnx"]
    reports = []
    if args.resume:
        model.load_state_dict(torch.load(OUT / "best.pt", weights_only=True))
        reports = json.loads((OUT / "training_report.json").read_text())
        data = np.load(OUT / "replay.npz")
        replay.rows = list(
            zip(data["observations"], data["masks"], data["policies"], data["values"])
        )
        replay.seen = int(data["seen"])
        pool.extend(sorted(OUT.glob("champion_before_*.onnx")))
        pool.extend(sorted(OUT.glob("candidate_*.onnx")))
    start_iteration = len(reports)
    for iteration in range(start_iteration, start_iteration + args.iterations):
        incumbent = OnnxEvaluator(best)
        counts = {"CYAN": 0, "MAGENTA": 0}
        for g in range(args.games):
            # Current-best self-play plus a historical/rejected-checkpoint league.
            rival = (
                incumbent
                if rng.random() < 0.6
                else OnnxEvaluator(pool[int(rng.integers(len(pool)))])
            )
            players = (
                {"CYAN": incumbent, "MAGENTA": rival}
                if g % 2 == 0
                else {"MAGENTA": incumbent, "CYAN": rival}
            )
            winner, rows, actions = game(players, args.seed + iteration * 10000 + g, True)
            counts[winner] += 1
            replay.extend(rows)
            if g % 10 == 0:
                print(
                    f"iteration {iteration} selfplay {g + 1}/{args.games} replay={len(replay.rows)} winners={counts}",
                    flush=True,
                )
        # Start every candidate from the incumbent, rather than a rejected model.
        model.load_state_dict(torch.load(OUT / "best.pt", weights_only=True))
        fit(model, replay, args.epochs, args.seed + iteration)
        path = OUT / f"candidate_{iteration}.onnx"
        export(model, path)
        candidate = OnnxEvaluator(path)
        seed = 700000 + iteration * 1000
        report = {
            "iteration": iteration,
            "selfplay_games": (iteration + 1) * args.games,
            "replay_size": len(replay.rows),
        }
        report["incumbent"] = arena(candidate, incumbent, args.arena_games, seed)
        print("incumbent arena", report["incumbent"]["wins"], args.arena_games, flush=True)
        report["level3"] = arena(candidate, baseline, 20, seed + 100)
        report["greedy"] = arena(candidate, "greedy", 20, seed + 200)
        first = report["incumbent"]
        promote = False
        if first["rate"] >= 0.6:
            second = arena(candidate, incumbent, args.arena_games, seed + 400)
            report["confirmation"] = second
            w = first["wins"] + second["wins"]
            n = first["games"] + second["games"]
            report["wilson_lower_95"] = wilson_low(w, n)
            promote = second["rate"] > 0.5 and w / n >= 0.6 and wilson_low(w, n) > 0.5
        report["promoted"] = promote
        print(
            "iteration result",
            json.dumps({k: v for k, v in report.items() if not isinstance(v, dict)}),
            flush=True,
        )
        if promote:
            shutil.copyfile(best, OUT / f"champion_before_{iteration}.onnx")
            pool.append(OUT / f"champion_before_{iteration}.onnx")
            shutil.copyfile(path, best)
            torch.save(model.state_dict(), OUT / "best.pt")
        pool.append(path)
        reports.append(report)
        (OUT / "training_report.json").write_text(json.dumps(reports, indent=2))
        replay.save(OUT / "replay.npz")
    shutil.copyfile(best, ROOT / "model.onnx")
    shutil.copyfile(best, ROOT.parent / "model.onnx")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
