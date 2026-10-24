"""Compact warm-start exploiters, hard-state reanalysis and three main seeds. No promotion."""

import hashlib
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from replay_dataset import state_digest

ROOT = Path(__file__).resolve().parent
from contest_runtime import configure_imports

configure_imports()

from colony_one import ColonyOneEnv, encoding, mcts
from colony_one.baselines import GreedyAgent
from colony_one.board import Board
from colony_one.onnx_runner import OnnxEvaluator
from train_level3 import export
from train_level4 import TournamentNet

from league_arena import arena

ART = ROOT / "artifacts"
OUT = ART / "data_league"
OUT.mkdir(exist_ok=True)
CHAMP = ART / "champion_v0.onnx"
HASH = hashlib.sha256(CHAMP.read_bytes()).hexdigest()
torch.set_num_threads(2)


def dump(path, x):
    Path(path).write_text(json.dumps(x, indent=2, allow_nan=False))


def protect():
    assert hashlib.sha256(CHAMP.read_bytes()).hexdigest() == HASH
    assert hashlib.sha256((ROOT / "model.onnx").read_bytes()).hexdigest() == HASH


def initial(seed):
    torch.manual_seed(seed)
    m = TournamentNet()
    m.load_state_dict(torch.load(ROOT / "level-3/level4/best.pt", weights_only=True))
    return m


def restore(obs, side, round_number, left):
    e = ColonyOneEnv()
    e.board = Board.from_observation(obs, team=side)
    e.current_team = side
    e.round_number = int(round_number)
    e.actions_left = int(left)
    e.action = mcts.move_number(side, e.actions_left, e.round_number)
    return e


def phase(e):
    if e.board.only_kernels_remain():
        return "endgame"
    if e.board.next_open_ring() > 0 or e.round_number in (8, 16, 24, 26):
        return "firewall"
    return "opening" if e.round_number <= 2 else "middle"


def row(e, pi, z, source, game_id, extra=None):
    obs = e.observation()
    key = state_digest(obs, e.current_team, e.round_number, e.actions_left)
    return {
        "obs": obs,
        "mask": e.legal_mask(),
        "pi": pi,
        "z": z,
        "source": source,
        "phase": phase(e),
        "side": e.current_team,
        "round": e.round_number,
        "left": e.actions_left,
        "game_id": game_id,
        "key": key,
        "extra": extra or {},
    }


def game(a, b, seed, source, start=None):
    e = start or ColonyOneEnv(seed=seed)
    rows = []
    rng = np.random.default_rng(seed)
    agents = {"CYAN": a, "MAGENTA": b} if seed % 2 == 0 else {"MAGENTA": a, "CYAN": b}
    if b == "greedy":
        for t in agents:
            if agents[t] == "greedy":
                agents[t] = GreedyAgent(seed)
    while not e.terminated:
        agent = agents[e.current_team]
        if isinstance(agent, GreedyAgent):
            action = agent.select(e.board, e.current_team, e.actions_left, e.round_number)
        else:
            root = mcts.run(
                e.board,
                e.current_team,
                e.actions_left,
                e.round_number,
                agent,
                mcts.MCTSConfig(simulations=60),
                rng=rng,
            )
            pi = mcts.policy_target(root)
            idx = mcts.select_action_index(root, max(0.25, mcts.warmup_temperature(e.action)), rng)
            logits, values = agent(e.observation()[None])
            legal = e.legal_mask()
            raw = logits[0, legal].astype(np.float64)
            raw = np.exp(raw - raw.max())
            raw /= raw.sum()
            entropy = float(-(raw[raw > 0] * np.log(raw[raw > 0])).sum())
            rows.append(
                row(
                    e,
                    pi,
                    0.0,
                    source,
                    f"{source}:{seed}",
                    {
                        "original_network_value": float(values[0]),
                        "normalized_policy_entropy": entropy / np.log(len(raw))
                        if len(raw) > 1
                        else 0.0,
                        "policy_visit_tv": float(abs(raw - pi[legal]).sum() / 2),
                    },
                )
            )
            action = encoding.decode_action(idx, e.current_team, e.board)
        assert action is not None
        e.step(action)
    for r in rows:
        r["z"] = 1.0 if r["side"] == e.winner else -1.0
    # Mine loss/entropy/disagreement/tactical/transition metadata continuously.
    for i, r in enumerate(rows):
        probs = r["pi"][r["mask"]]
        h = float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum())
        r["extra"].update(
            {
                "outcome": r["z"],
                "near_terminal": i >= len(rows) - 4,
                "visit_entropy": h,
                "value_sign_error": r["extra"].get("original_network_value", 0) * r["z"] < 0,
                "hard": r["z"] < 0
                or i >= len(rows) - 4
                or r["phase"] in ("firewall", "endgame")
                or r["extra"].get("normalized_policy_entropy", 0) >= 0.9
                or r["extra"].get("policy_visit_tv", 0) >= 0.5,
            }
        )
    return rows


def prepare_hard(evaluator):
    d = np.load(ART / "hard_states.npz", allow_pickle=False)
    records = []
    # Balance exact winning tactical leaves and observed difficult states.
    rng = np.random.default_rng(9041)
    ids = set()
    for reason in (
        "strong_positive_value_in_losing_game",
        "last_three_champion_decisions_before_loss",
        "strong_raw_policy_vs_visits_disagreement",
        "high_normalized_policy_entropy",
    ):
        found = [i for i, s in enumerate(d["reasons"]) if reason in s]
        ids.update(rng.choice(found, min(32, len(found)), replace=False).tolist())
    ids.update(np.where(d["observations"][:, 12].sum((1, 2)) > 0)[0][:32].tolist())
    for i in sorted(ids):
        e = restore(
            d["observations"][i],
            str(d["side"][i]),
            d["round_number"][i],
            d["actions_left"][i],
        )
        records.append(
            row(
                e,
                d["mcts_policy"][i].copy(),
                float(d["outcome"][i]),
                "hard",
                f"audit:{i}",
                {"audit_reasons": json.loads(str(d["reasons"][i]))},
            )
        )
    for i in rng.choice(len(d["exact_tactical_observations"]), 64, replace=False):
        e = restore(
            d["exact_tactical_observations"][i],
            str(d["exact_tactical_side"][i]),
            d["exact_tactical_round_number"][i],
            d["exact_tactical_actions_left"][i],
        )
        root = mcts.run(
            e.board,
            e.current_team,
            e.actions_left,
            e.round_number,
            evaluator,
            mcts.MCTSConfig(simulations=60),
            rng=np.random.default_rng(55),
        )
        records.append(
            row(
                e,
                mcts.policy_target(root),
                1.0,
                "hard",
                f"exact:{i}",
                {"exact_winning_action": int(d["exact_tactical_winning_action"][i])},
            )
        )
    costs = {}
    for budget in (200, 400):
        start = time.perf_counter()
        for r in records[:8]:
            e = restore(r["obs"], r["side"], r["round"], r["left"])
            mcts.run(
                e.board,
                e.current_team,
                e.actions_left,
                e.round_number,
                evaluator,
                mcts.MCTSConfig(simulations=budget),
                rng=np.random.default_rng(991),
            )
        costs[budget] = (time.perf_counter() - start) / 8
    budget = 400 if costs[400] < 0.12 else 200
    saved = []
    for i, r in enumerate(records):
        e = restore(r["obs"], r["side"], r["round"], r["left"])
        p, v = evaluator(r["obs"][None])
        root = mcts.run(
            e.board,
            e.current_team,
            e.actions_left,
            e.round_number,
            evaluator,
            mcts.MCTSConfig(simulations=budget),
            rng=np.random.default_rng(9100 + i),
        )
        new = mcts.policy_target(root)
        q = sum(root.W.values()) / sum(root.N.values())
        old = r["pi"].copy()
        tv = float(abs(new - old).sum() / 2)
        exact = r["extra"].get("exact_winning_action")
        # Never replace targets just because they came from more search.
        accepted = (
            new[exact] >= old[exact]
            if exact is not None
            else abs(q - r["z"]) < abs(float(v[0]) - r["z"]) and tv >= 0.05
        )
        saved.append(
            {
                **r,
                "old": old,
                "new": new,
                "root_value": q,
                "original_value": float(v[0]),
                "accepted": bool(accepted),
            }
        )
        if accepted:
            r["pi"] = new
    np.savez_compressed(
        OUT / "reanalysis.npz",
        observations=np.stack([r["obs"] for r in saved]),
        original_target=np.stack([r["old"] for r in saved]),
        improved_target=np.stack([r["new"] for r in saved]),
        search_value=np.array([r["root_value"] for r in saved]),
        original_value=np.array([r["original_value"] for r in saved]),
        accepted=np.array([r["accepted"] for r in saved]),
        metadata=np.array(
            [
                json.dumps(
                    {k: v for k, v in r.items() if k not in ("obs", "mask", "pi", "old", "new")}
                )
                for r in saved
            ]
        ),
    )
    dump(
        OUT / "reanalysis_report.json",
        {
            "seconds_per_state": costs,
            "chosen_simulations": budget,
            "states": len(saved),
            "accepted": sum(r["accepted"] for r in saved),
            "value_labels": "Original game outcomes or engine-proven +1; never search value substituted for outcome.",
        },
    )
    print(
        "reanalysis",
        len(saved),
        "accepted",
        sum(r["accepted"] for r in saved),
        flush=True,
    )
    return records


def metrics(model, rows):
    model.eval()
    with torch.no_grad():
        p, v = model(torch.from_numpy(np.stack([r["obs"] for r in rows])))
        mask = torch.from_numpy(np.stack([r["mask"] for r in rows]))
        pi = torch.from_numpy(np.stack([r["pi"] for r in rows]))
        z = torch.tensor([r["z"] for r in rows])
        logp = torch.log_softmax(p.masked_fill(~mask, -1e4), 1)
        ce = -(pi * logp).sum(1)
        kl = (pi * (torch.log(pi.clamp_min(1e-12)) - logp)).sum(1)
        bins = []
        for lo, hi in [(-1.01, -0.5), (-0.5, 0), (0, 0.5), (0.5, 1.01)]:
            ix = (v >= lo) & (v < hi)
            if ix.any():
                bins.append(
                    {
                        "range": [lo, hi],
                        "n": int(ix.sum()),
                        "predicted_win_proxy": float(((v[ix] + 1) / 2).mean()),
                        "observed_win": float((z[ix] > 0).float().mean()),
                    }
                )
        return {
            "n": len(rows),
            "policy_cross_entropy": float(ce.mean()),
            "policy_kl": float(kl.mean()),
            "value_mae": float(abs(v - z).mean()),
            "value_sign_accuracy": float(((v >= 0) == (z >= 0)).float().mean()),
            "policy_top1_target_agreement": float(
                (p.masked_fill(~mask, -1e4).argmax(1) == pi.argmax(1)).float().mean()
            ),
            "calibration": bins,
        }


def train(model, rows, seed, hard_fraction=0.15, epochs=7):
    # Exact observation+timing groups stay entirely on one side of the holdout.
    valid = [r for r in rows if int(r["key"][:8], 16) % 10 == 0]
    training = [r for r in rows if int(r["key"][:8], 16) % 10 != 0]
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, r in enumerate(training):
        groups[(r["source"], r["side"], r["phase"])].append(i)
    sources = sorted({r["source"] for r in training})
    weights = {
        "champion": 0.30,
        "exploiters": 0.25,
        "historical": 0.20,
        "hard": hard_fraction,
        "basic": 0.10,
    }
    sw = np.array([weights.get(s, 1.0) for s in sources])
    sw /= sw.sum()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    logs = []
    counts = Counter()
    for epoch in range(epochs):
        model.train()
        pl = vl = 0.0
        batches = max(12, (len(training) + 127) // 128)
        for _ in range(batches):
            ids = []
            for j in range(128):
                src = rng.choice(sources, p=sw)
                side = ("CYAN", "MAGENTA")[j % 2]
                phases = [p for s, t, p in groups if s == src and t == side]
                if not phases:
                    side = "MAGENTA" if side == "CYAN" else "CYAN"
                    phases = [p for s, t, p in groups if s == src and t == side]
                pw = np.array(
                    [
                        {
                            "opening": 0.10,
                            "middle": 0.5,
                            "firewall": 0.25,
                            "endgame": 0.15,
                        }[p]
                        for p in phases
                    ]
                )
                pw /= pw.sum()
                stage = rng.choice(phases, p=pw)
                i = int(rng.choice(groups[src, side, stage]))
                ids.append(i)
                counts[f"{src}:{side}:{stage}"] += 1
            batch = [training[i] for i in ids]
            p, v = model(torch.from_numpy(np.stack([r["obs"] for r in batch])))
            mask = torch.from_numpy(np.stack([r["mask"] for r in batch]))
            pi = torch.from_numpy(np.stack([r["pi"] for r in batch]))
            z = torch.tensor([r["z"] for r in batch], dtype=torch.float32)
            lp = -(pi * torch.log_softmax(p.masked_fill(~mask, -1e4), 1)).sum(1).mean()
            lv = ((v - z) ** 2).mean()
            opt.zero_grad()
            (lp + lv).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
            pl += lp.item()
            vl += lv.item()
        logs.append({"epoch": epoch + 1, "policy_loss": pl / batches, "value_mse": vl / batches})
    return {
        "epochs": logs,
        "holdout": metrics(model, valid),
        "sampling_counts": dict(counts),
        "raw_source_counts": dict(Counter(r["source"] for r in rows)),
        "holdout_rule": "state observation+side+round+actions_left SHA modulo 10; no exact state overlap with training",
        "training_seed": seed,
    }


def package(model, path, report):
    export(model, path)
    assert path.stat().st_size < 5 * 1024 * 1024
    ev = OnnxEvaluator(path)
    times = {}
    x = np.load(ART / "hard_states.npz")["observations"]
    for b in (1, 8, 16):
        for _ in range(10):
            ev(x[:b])
        t = time.perf_counter()
        for _ in range(100):
            ev(x[:b])
        times[b] = (time.perf_counter() - t) * 10
    v = subprocess.run(
        [sys.executable, str(ROOT / "level-3/tools/validate_submission.py"), str(path)],
        capture_output=True,
        text=True,
    )
    (OUT / (path.stem + "_validation.txt")).write_text(v.stdout + v.stderr)
    assert v.returncode == 0 and "ACCEPTED --" in v.stdout
    report.update(
        {
            "architecture": "Unchanged compact TournamentNet, fixed priors preserved",
            "warm_start": "level-3/level4/best.pt, verified against champion_v0 ONNX",
            "bytes": path.stat().st_size,
            "latency_ms": times,
            "validator": "ACCEPTED",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    )
    return ev


def main():
    protect()
    champ = OnnxEvaluator(CHAMP)
    m = initial(1)
    x = np.load(ART / "hard_states.npz")["observations"][:16]
    with torch.no_grad():
        p, v = m(torch.from_numpy(x))
    po, vo = champ(x)
    np.testing.assert_allclose(p.numpy(), po, atol=1e-5)
    np.testing.assert_allclose(v.numpy(), vo, atol=1e-5)
    league_paths = [
        ROOT / "level-3/level4/candidate_0.onnx",
        ROOT / "level-3/level4/candidate_2.onnx",
        ROOT / "level-3/level4_resnet/calibrated_0_3.onnx",
        ROOT / "level-3/level4_resnet/best_challenger.onnx",
    ]
    league = [OnnxEvaluator(p) for p in league_paths]
    base = OnnxEvaluator(ROOT / "level-3/level3_baseline.onnx")
    dump(
        OUT / "league.json",
        {
            "champion": str(CHAMP),
            "historical": [
                {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in league_paths
            ],
            "basic": ["level3_baseline", "GreedyAgent"],
            "selection": "Two prior compact strategies plus two calibrated CNNs with strong audit matchups; SHA deduplicated, no random weak checkpoint flood.",
        },
    )
    hard = prepare_hard(champ)
    exploiters = []
    all_rows = []
    for branch, seed in zip("ABC", (61001, 62003, 63007)):
        model = initial(seed)
        rows = list(hard) if branch == "C" else []
        actor = champ
        for iteration in range(2):
            rng = np.random.default_rng(seed + iteration)
            for i in range(32):
                opponent = (
                    champ
                    if branch == "A" or rng.random() < 0.6
                    else league[int(rng.integers(len(league)))]
                )
                start = None
                if branch == "C" and i % 2 == 0:
                    r = hard[int(rng.integers(len(hard)))]
                    start = restore(r["obs"], r["side"], r["round"], r["left"])
                rows.extend(
                    game(
                        actor,
                        opponent,
                        seed + iteration * 1000 + i,
                        "champion" if opponent is champ else "historical",
                        start,
                    )
                )
            report = train(model, rows, seed + iteration, epochs=6)
            path = OUT / f"exploiter_{branch}.onnx"
            actor = package(model, path, report)
            print(
                "exploiter",
                branch,
                "iteration",
                iteration,
                "positions",
                len(rows),
                flush=True,
            )
        report["role"] = {
            "A": "Champion-specific",
            "B": "Champion and strong historical opponents",
            "C": "Hard-state starts and loss-state emphasis",
        }[branch]
        report["arena"] = arena(path, CHAMP, 30, 7100000)
        report["reproduced_weakness"] = False
        if report["arena"]["rate"] >= 0.55:
            report["confirmation"] = arena(path, CHAMP, 20, 7200000)
            report["reproduced_weakness"] = report["confirmation"]["rate"] > 0.5
        dump(OUT / f"exploiter_{branch}_report.json", report)
        exploiters.append(actor)
        all_rows.extend(rows)
        print("exploiter result", branch, report["arena"]["wins"], "/60", flush=True)
    # Fixed multi-source corpus shared by all three main training seeds.
    replay = list(hard)
    rng = np.random.default_rng(81901)
    for source, n in [
        ("champion", 30),
        ("exploiters", 25),
        ("historical", 20),
        ("basic", 10),
    ]:
        for i in range(n):
            opponent = (
                champ
                if source == "champion"
                else exploiters[i % 3]
                if source == "exploiters"
                else league[i % len(league)]
                if source == "historical"
                else (base if i % 2 == 0 else "greedy")
            )
            replay.extend(game(champ, opponent, 8100000 + len(replay) + i, source))
            if i % 10 == 0:
                print("main corpus", source, i + 1, "positions", len(replay), flush=True)
    mined = [r for r in all_rows if r["extra"].get("hard")]
    # Preserve source metadata; mine only a bounded diverse subset, not every easy opening.
    for i in rng.choice(len(mined), min(800, len(mined)), replace=False):
        r = dict(mined[i])
        r["extra"] = {**r["extra"], "original_source": r["source"]}
        r["source"] = "hard"
        replay.append(r)
    np.savez_compressed(
        OUT / "replay.npz",
        observations=np.stack([r["obs"] for r in replay]),
        masks=np.stack([r["mask"] for r in replay]),
        policies=np.stack([r["pi"] for r in replay]),
        outcomes=np.array([r["z"] for r in replay]),
        metadata=np.array(
            [
                json.dumps({k: v for k, v in r.items() if k not in ("obs", "mask", "pi")})
                for r in replay
            ]
        ),
    )
    for letter, seed in zip("ABC", (91001, 92003, 93007)):
        model = initial(seed)
        report = train(model, replay, seed, epochs=9)
        path = ART / f"candidate_{letter}.onnx"
        package(model, path, report)
        torch.save(model.state_dict(), OUT / f"candidate_{letter}.pt")
        report["arena"] = {}
        for name, opponent, pairs in [
            ("champion_v0", CHAMP, 40),
            ("calibrated_adversary", league_paths[2], 20),
            ("second_adversary", league_paths[3], 20),
            ("level3", ROOT / "level-3/level3_baseline.onnx", 10),
            ("greedy", "greedy", 10),
        ]:
            report["arena"][name] = arena(path, opponent, pairs, 9000000)
            print(
                "candidate",
                letter,
                name,
                report["arena"][name]["wins"],
                "/",
                report["arena"][name]["games"],
                flush=True,
            )
        report["promoted"] = False
        dump(ART / f"candidate_{letter}_report.json", report)
    protect()
    dump(
        OUT / "completion.json",
        {
            "champion_sha256_unchanged": HASH,
            "promoted": False,
            "architecture_changed": False,
            "candidates": [
                "artifacts/candidate_A.onnx",
                "artifacts/candidate_B.onnx",
                "artifacts/candidate_C.onnx",
            ],
        },
    )
    print("COMPLETE; NO PROMOTION", flush=True)


if __name__ == "__main__":
    main()
