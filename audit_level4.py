"""Read-only model audit using the supplied engine and referee MCTS.

Run: .venv/Scripts/python.exe audit_level4.py --pairs 40 --workers 4
No training imports, model exports, or writes to existing model files.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "level-3"
ART = ROOT / "artifacts"
from contest_runtime import configure_imports

configure_imports()

from colony_one import ColonyOneEnv, encoding, mcts
from colony_one.baselines import _PIECE_VALUE, GreedyAgent
from colony_one.onnx_runner import OnnxEvaluator
from colony_one.pieces import PieceType

TEAMS = ("CYAN", "MAGENTA")
CONFIG = mcts.MCTSConfig(simulations=100)
EXPECTED = "d8e41cf7bfe16dc1b9565a9ba50b3853bd9f3992eb9c2d1eff7bd367bc403817"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def assert_baseline():
    assert digest(ROOT / "model.onnx") == EXPECTED, "Submission changed during audit"
    assert digest(ART / "champion_v0.onnx") == EXPECTED, "Immutable champion changed"


def seeds(seed, role):
    return np.random.default_rng(np.random.SeedSequence([seed, role, 2026]))


def entropy(p):
    return float(-np.sum(p[p > 0] * np.log(p[p > 0])))


def confidence(w, n):
    if not n:
        return [None, None]
    z = 1.96
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def board_state(env):
    pieces = []
    kernels = {t: None for t in TEAMS}
    material = {t: Counter() for t in TEAMS}
    scores = {t: 0 for t in TEAMS}
    for r, row in enumerate(env.board.grid):
        for c, p in enumerate(row):
            if p is None:
                continue
            pieces.append({"team": p.team, "type": p.piece_type.value, "pos": [r, c]})
            material[p.team][p.piece_type.value] += 1
            if p.piece_type is PieceType.KERNEL:
                kernels[p.team] = [r, c]
            else:
                scores[p.team] += _PIECE_VALUE[p.piece_type]
    guards = {
        t: (
            list(env.board._pick_guard(tuple(kernels[t]), t))
            if kernels[t] is not None and env.board._pick_guard(tuple(kernels[t]), t) is not None
            else None
        )
        for t in TEAMS
    }
    return {
        "pieces": pieces,
        "kernels": kernels,
        "selected_bodyguard": guards,
        "material_counts": {t: dict(material[t]) for t in TEAMS},
        "nonkernel_greedy_material": scores,
        "firewall_stage": env.board.next_open_ring(),
        "locked_squares": sum(map(sum, env.board.locked)),
    }


class ObservedEnv(ColonyOneEnv):
    """Observe the actual engine finish branch; never decide the winner here."""

    def _finish(self, winner, acting_team):
        frame = inspect.currentframe().f_back
        try:
            if frame.f_code.co_name == "step":
                self.terminal_condition = "kernel_capture"
            elif frame.f_locals.get("endgame_winner") is not None:
                self.terminal_condition = "bare_kernel_endgame"
            elif frame.f_locals.get("killed_kernels"):
                self.terminal_condition = "firewall_kernel_destruction"
            else:
                raise AssertionError("Unrecognized engine terminal path")
        finally:
            del frame
        return super()._finish(winner, acting_team)


class Recorder:
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.first = None

    def __call__(self, obs):
        p, v = self.evaluator(obs)
        if self.first is None:
            self.first = (p[0].copy(), float(v[0]))
        return p, v


_EVALUATORS = {}


def evaluator(path):
    if path not in _EVALUATORS:
        _EVALUATORS[path] = OnnxEvaluator(path, num_threads=1)
    return _EVALUATORS[path]


def search(env, agent, rng, record=False):
    wrapper = Recorder(agent)
    root = mcts.run(
        env.board,
        env.current_team,
        env.actions_left,
        env.round_number,
        wrapper,
        CONFIG,
        rng=rng,
    )
    temperature = mcts.warmup_temperature(
        mcts.move_number(env.current_team, env.actions_left, env.round_number),
        CONFIG.warmup_temperatures,
        CONFIG.warmup_step_actions,
    )
    idx = mcts.select_action_index(root, temperature, rng=rng)
    action = encoding.decode_action(idx, env.current_team, env.board)
    if not record:
        return action, None
    legal, visits = mcts.visit_distribution(root)
    logits, value = wrapper.first
    raw = logits[legal].astype(np.float64)
    raw = np.exp(raw - raw.max())
    raw /= raw.sum()
    counts = np.asarray(visits)
    pi = counts / counts.sum()
    raw_top = legal[int(raw.argmax())]
    search_top = legal[int(counts.argmax())]
    q = [root.W[a] / root.N[a] if root.N[a] else None for a in legal]
    h = entropy(raw)
    stats = {
        "value": value,
        "policy_entropy": h,
        "normalized_entropy": h / math.log(len(legal)) if len(legal) > 1 else 0.0,
        "legal_count": len(legal),
        "raw_top": raw_top,
        "visit_top": search_top,
        "selected": idx,
        "preference_disagreement": raw_top != search_top,
        "selected_differs_from_raw": idx != raw_top,
        "policy_visit_tv": float(np.abs(raw - pi).sum() / 2),
        "raw_top_visit_share": float(pi[legal.index(raw_top)]),
        "root_value": float(sum(root.W.values()) / sum(root.N.values())),
        "legal_indices": legal,
        "raw_probabilities": raw.tolist(),
        "root_priors": [root.P[a] for a in legal],
        "visits": visits,
        "action_values": q,
        "temperature": temperature,
    }
    return action, stats


def play_task(task):
    name, path, seed, side = task
    champion = evaluator(str(ART / "champion_v0.onnx"))
    rival = GreedyAgent() if path == "greedy" else evaluator(path)
    if path == "greedy":
        rival.rng = seeds(seed, 1)
    other = "MAGENTA" if side == "CYAN" else "CYAN"
    rng = {side: seeds(seed, 0), other: seeds(seed, 1)}
    env = ObservedEnv(seed=seed)
    events = []
    positions = []
    all_hashes = []
    start = time.perf_counter()
    initial = board_state(env)
    kernel_history = [
        {
            "ply": 0,
            "round": 1,
            **{k: initial[k] for k in ["kernels", "selected_bodyguard"]},
        }
    ]
    while not env.terminated:
        team = env.current_team
        ply = env.action
        round_number = env.round_number
        actions_left = env.actions_left
        before = board_state(env)
        obs = env.observation()
        if team == side:
            action, stats = search(env, champion, rng[team], True)
            # Full round and team are explicit: the urgency plane aliases some rounds.
            state_key = hashlib.sha256(
                obs.tobytes() + f"{team}:{round_number}:{actions_left}".encode()
            ).hexdigest()
            positions.append(
                {
                    "obs": obs,
                    "stats": stats,
                    "key": state_key,
                    "ply": ply,
                    "round": round_number,
                    "actions_left": actions_left,
                    "team": team,
                }
            )
        elif path == "greedy":
            action = rival.select(env.board, team, actions_left, round_number)
        else:
            action, _ = search(env, rival, rng[team])
        assert action is not None
        idx = encoding.action_index(action, team)
        assert env.legal_mask()[idx]
        # Engine apply/undo exposes exact capture/bodyguard facts without duplicating rules.
        record = env.board.apply_action(action)
        capture = (
            {
                "piece": record.captured_piece.piece_type.value,
                "team": record.captured_piece.team,
                "actual_pos": list(record.actual_target_pos),
            }
            if record.captured_piece
            else None
        )
        redirected = (
            record.actual_target_pos is not None and record.actual_target_pos != action.to_pos
        )
        moved = record.moved
        env.board.undo_action(record)
        env.step(action)
        after = board_state(env)
        event = {
            "ply": ply,
            "team": team,
            "round": round_number,
            "actions_left_before": actions_left,
            "index": idx,
            "notation": env.format_action(action),
            "from": list(action.from_pos),
            "to": list(action.to_pos),
            "kind": action.kind,
            "moved": moved,
            "captured": capture,
            "bodyguard_redirect": redirected,
            "kernel_before": before["kernels"],
            "guards_before": before["selected_bodyguard"],
            "kernel_after": after["kernels"],
            "guards_after": after["selected_bodyguard"],
            "firewall_before": before["firewall_stage"],
            "firewall_after": after["firewall_stage"],
            "material_after": after["material_counts"],
            "material_score_after": after["nonkernel_greedy_material"],
        }
        events.append(event)
        all_hashes.append(f"{team}:{idx}")
        kernel_history.append(
            {
                "ply": ply,
                "round": round_number,
                "kernels": after["kernels"],
                "selected_bodyguard": after["selected_bodyguard"],
            }
        )
    win = env.winner == side
    trajectory = [{"ply": p["ply"], "round": p["round"], **p["stats"]} for p in positions]
    result = {
        "opponent": name,
        "seed": seed,
        "side": side,
        "win": win,
        "winner": env.winner,
        "game_length": len(events),
        "round_number": env.round_number,
        "terminal_action_round": events[-1]["round"],
        "terminal_condition": env.terminal_condition,
        "firewall_stage": after["firewall_stage"],
        "material_at_termination": after["material_counts"],
        "nonkernel_greedy_material": after["nonkernel_greedy_material"],
        "kernel_at_termination": after["kernels"],
        "kernel_history": kernel_history,
        "champion_protection_before_terminal_action": events[-1]["guards_before"][side],
        "last_8_actions": events[-8:],
        "trajectory": trajectory,
        "actions": events,
        "trace_sha256": hashlib.sha256("|".join(all_hashes).encode()).hexdigest(),
        "opening_sha256": hashlib.sha256("|".join(all_hashes[:8]).encode()).hexdigest(),
        "seconds": time.perf_counter() - start,
    }
    categories = []
    if not win:
        if env.terminal_condition == "kernel_capture":
            categories.append("tactical_kernel_loss")
        if env.terminal_condition == "firewall_kernel_destruction":
            categories.append("firewall_failure")
        if env.terminal_condition == "bare_kernel_endgame":
            categories.append("bare_kernel_endgame_loss")
        if len(events) <= 8:
            categories.append("opening_loss_within_official_warmup")
        if events[-1]["round"] >= 16:
            categories.append("late_game_round_16_or_later")
        if any(e["bodyguard_redirect"] and e["captured"]["team"] == side for e in events[-8:]):
            categories.append("recent_bodyguard_sacrifice_before_loss")
        if (
            after["nonkernel_greedy_material"][side] + 50
            <= after["nonkernel_greedy_material"][other]
        ):
            categories.append("material_deficit_at_least_one_ice_value")
        if any(t["value"] >= 0.7 for t in trajectory):
            categories.append("optimistic_value_before_loss")
        if any(t["preference_disagreement"] and t["policy_visit_tv"] >= 0.5 for t in trajectory):
            categories.append("strong_policy_search_disagreement_before_loss")
    result["loss_categories"] = categories
    return result, positions


def inventory():
    reports = {}

    def summarize(x):
        if isinstance(x, list):
            if x and isinstance(x[0], dict) and "win" in x[0]:
                return {
                    "games": len(x),
                    "wins": sum(r["win"] for r in x),
                    "unique_seeds": len({r["seed"] for r in x}),
                    "cyan_games": sum(r.get("side") == "CYAN" for r in x),
                    "magenta_games": sum(r.get("side") == "MAGENTA" for r in x),
                }
            return [summarize(r) for r in x]
        return {k: summarize(v) for k, v in x.items()} if isinstance(x, dict) else x

    for folder in ["level4", "level4_resnet"]:
        for path in sorted((PROJECT / folder).rglob("*.json")):
            reports[str(path.relative_to(ROOT))] = {
                "sha256": digest(path),
                "summary": summarize(json.loads(path.read_bytes())),
            }
    aliases = defaultdict(list)
    excluded = []
    paths = [PROJECT / "level3_baseline.onnx"]
    paths += sorted((PROJECT / "level4").glob("*.onnx")) + sorted(
        (PROJECT / "level4_resnet").glob("*.onnx")
    )
    for path in paths:
        if path.name == "initial.onnx":
            excluded.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "reason": "untrained random initialization, not a trained historical checkpoint",
                }
            )
            continue
        aliases[digest(path)].append(str(path.relative_to(ROOT)))
    aliases[EXPECTED].insert(0, "artifacts/champion_v0.onnx")
    # The initial Level 4 warm start adds zero-output residual heads to Level 3.
    # Verify identical base parameter tensors and outputs, then avoid duplicate matches.
    functional_aliases = []
    base_path = PROJECT / "level3_baseline.onnx"
    zero_path = PROJECT / "level4/champion_before_0.onnx"
    if zero_path.exists():

        def named(path):
            return {
                t.name: onnx.numpy_helper.to_array(t)
                for t in onnx.load(path).graph.initializer
                if t.name.endswith((".weight", ".bias"))
            }

        base_weights = named(base_path)
        warm_weights = named(zero_path)
        heads = [
            v for k, v in warm_weights.items() if k.startswith(("extra_policy", "extra_value"))
        ]
        same = all(
            k in warm_weights and np.array_equal(v, warm_weights[k])
            for k, v in base_weights.items()
        )
        if same and len(heads) == 4 and all(np.count_nonzero(v) == 0 for v in heads):
            # Validate numerical equivalence on a diverse legal-board corpus.
            a = OnnxEvaluator(base_path)
            b = OnnxEvaluator(zero_path)
            env = ColonyOneEnv(seed=803)
            corpus = []
            while not env.terminated:
                corpus.append(env.observation())
                env.step(env.sample_legal_action_index())
            x = np.stack(corpus)
            pa, va = a(x)
            pb, vb = b(x)
            if np.array_equal(pa, pb) and np.array_equal(va, vb):
                h = digest(zero_path)
                if h in aliases:
                    functional_aliases.append(
                        {
                            "alias_paths": aliases.pop(h),
                            "canonical_sha256": digest(base_path),
                            "reason": "Identical inherited base parameters; all added residual output heads exactly zero; exact policy/value agreement on legal rollout corpus.",
                            "corpus_states": len(corpus),
                        }
                    )
    opponents = []
    for h, names in aliases.items():
        name = (
            "self"
            if h == EXPECTED
            else names[0]
            .removeprefix("level-3/")
            .replace("\\", "/")
            .replace("/", "__")
            .removesuffix(".onnx")
        )
        # pathlib strings on Windows use backslashes; normalize before naming.
        if h != EXPECTED:
            name = (
                names[0]
                .replace("\\", "/")
                .removeprefix("level-3/")
                .replace("/", "__")
                .removesuffix(".onnx")
            )
        opponents.append(
            {"name": name, "path": str(ROOT / names[0]), "sha256": h, "aliases": names}
        )
    opponents.sort(key=lambda o: (o["name"] != "self", o["name"]))
    opponents.append({"name": "greedy", "path": "greedy", "sha256": None, "aliases": []})
    return {
        "prior_reports": reports,
        "opponents": opponents,
        "excluded": excluded,
        "functional_aliases": functional_aliases,
    }


def baseline_metadata():
    assert_baseline()
    path = ART / "champion_v0.onnx"
    graph = onnx.load(path)
    # Parameter tensors retain .weight/.bias names; exclude fixed priors and shape literals.
    parameters = sum(
        math.prod(t.dims) for t in graph.graph.initializer if t.name.endswith((".weight", ".bias"))
    )
    env = ColonyOneEnv(seed=8027)
    corpus = []
    while not env.terminated:
        corpus.append(env.observation())
        env.step(env.sample_legal_action_index())
    e = OnnxEvaluator(path)
    timings = []
    for batch in (1, 8, 16):
        x = np.stack([corpus[i % len(corpus)] for i in range(batch)])
        for _ in range(20):
            e(x)
        samples = []
        for i in range(200):
            x = np.stack([corpus[(i + j) % len(corpus)] for j in range(batch)])
            start = time.perf_counter_ns()
            p, v = e(x)
            samples.append((time.perf_counter_ns() - start) / 1e6)
            assert (
                p.shape == (batch, 4096)
                and v.shape == (batch,)
                and np.isfinite(p).all()
                and np.isfinite(v).all()
            )
        timings.append(
            {
                "batch": batch,
                "median_ms": float(np.median(samples)),
                "p95_ms": float(np.percentile(samples, 95)),
                "mean_ms": float(np.mean(samples)),
                "calls": len(samples),
            }
        )
    validation = subprocess.run(
        [sys.executable, str(PROJECT / "tools/validate_submission.py"), str(path)],
        capture_output=True,
        text=True,
    )
    (ART / "champion_v0_validation.txt").write_text(
        validation.stdout + validation.stderr, encoding="utf-8"
    )
    assert validation.returncode == 0 and "ACCEPTED --" in validation.stdout, (
        validation.stdout + validation.stderr
    )
    return {
        "sha256": digest(path),
        "bytes": path.stat().st_size,
        "parameter_count": parameters,
        "parameter_count_definition": "ONNX named .weight/.bias tensors, excluding fixed priors and literals",
        "latency": timings,
        "latency_method": "CPU one intra/inter-op thread, real rollout corpus, 20 warmups then 200 calls per batch; no concurrent matches",
        "validator": "ACCEPTED",
        "validator_log": "artifacts/champion_v0_validation.txt",
        "validation_scope": "Official validator includes a 60-simulation match; Level 4 100-simulation play is measured separately.",
        "read_only_attribute": not bool(path.stat().st_mode & 0o200),
    }


def self_test():
    # Instrumentation must exactly match the public search_action entry point and RNG consumption.
    e = evaluator(str(ART / "champion_v0.onnx"))
    env = ObservedEnv(seed=919)
    a_rng = seeds(919, 0)
    b_rng = seeds(919, 0)
    for _ in range(12):
        if env.terminated:
            break
        before = env.observation().copy()
        action, _ = search(env, e, a_rng, True)
        assert np.array_equal(before, env.observation()), "MCTS mutated actual board"
        official = mcts.search_action(
            env.board,
            env.current_team,
            env.actions_left,
            env.round_number,
            e,
            CONFIG,
            rng=b_rng,
        )
        assert action == official and a_rng.bit_generator.state == b_rng.bit_generator.state
        env.step(action)
    return {"official_action_and_rng_parity": True, "steps_checked": env.action - 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3100000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    ART.mkdir(exist_ok=True)
    assert_baseline()
    inv = inventory()
    write_json(ART / "repository_inventory.json", inv)
    if args.resume or args.report_only:
        metadata = json.loads((ART / "champion_metadata.json").read_text())
    else:
        metadata = baseline_metadata()
        write_json(ART / "champion_metadata.json", metadata)
    tests = self_test()
    write_json(ART / "instrumentation_tests.json", tests)
    if args.report_only:
        import pickle

        old = json.loads((ART / "benchmark_config.json").read_text())
        assert old["mcts"] == json.loads(json.dumps(asdict(CONFIG)))
        assert old["scene_sha256"] == digest(PROJECT / "colony_one/scene.json")
        assert all(digest(ROOT / p) == h for p, h in old["source_hashes"].items())
        games = []
        positions = []
        raw_count = 0
        names = {o["name"] for o in inv["opponents"]}
        for file in sorted((ART / "audit_cache").glob("*.pickle")):
            with file.open("rb") as f:
                g, ps = pickle.load(f)
            raw_count += 1
            if g["opponent"] not in names:
                continue
            if not args.seed <= g["seed"] < args.seed + args.pairs:
                continue
            games.append(g)
            positions.extend((g, p) for p in ps)
        assert len(games) == len(names) * args.pairs * 2
        games.sort(key=lambda g: (g["opponent"], g["seed"], g["side"]))
        old["raw_games_completed"] = raw_count
        old["functional_duplicate_games_excluded"] = raw_count - len(games)
        write_json(ART / "benchmark_config.json", old)
        raw = ART / "games_all_completed.jsonl"
        if not raw.exists():
            (ART / "games.jsonl").rename(raw)
        with (ART / "games.jsonl").open("w", encoding="utf-8") as f:
            for g in games:
                f.write(json.dumps(g, allow_nan=False) + "\n")
        build_reports(inv, metadata, games, positions, args, tests)
        assert_baseline()
        print("REPORTS REBUILT; no new benchmark games", flush=True)
        return
    write_json(
        ART / "benchmark_config.json",
        {
            "mcts": asdict(CONFIG),
            "pairs_per_opponent": args.pairs,
            "seed_start": args.seed,
            "rng": "NumPy SeedSequence([pair_seed, player_role, 2026]); champion role 0, rival role 1; swapped with colours",
            "workers": args.workers,
            "scene_sha256": digest(PROJECT / "colony_one/scene.json"),
            "source_hashes": {
                str(p.relative_to(ROOT)): digest(p)
                for p in sorted((PROJECT / "colony_one").glob("*.py"))
            },
            "versions": {
                "python": sys.version,
                "numpy": np.__version__,
                "onnx": onnx.__version__,
                "onnxruntime": ort.__version__,
                "platform": platform.platform(),
            },
        },
    )
    games = []
    positions = []
    cache = ART / "audit_cache"
    cache.mkdir(exist_ok=True)
    tasks = []
    for opponent in inv["opponents"]:
        for offset in range(args.pairs):
            for side in TEAMS:
                tasks.append((opponent["name"], opponent["path"], args.seed + offset, side))
    # Cache only completed games. Unique opponent hash + seed + side, not path aliases.
    index = {o["name"]: o["sha256"] or "greedy" for o in inv["opponents"]}
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "engine": {
                    str(p): digest(p) for p in sorted((PROJECT / "colony_one").glob("*.py"))
                },
                "scene": digest(PROJECT / "colony_one/scene.json"),
                "champion": EXPECTED,
                "mcts": asdict(CONFIG),
                "audit_runner": digest(Path(__file__)),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    pending = []
    import pickle

    for task in tasks:
        name, _, seed, side = task
        key = hashlib.sha256(f"{fingerprint}:{index[name]}:{seed}:{side}".encode()).hexdigest()
        file = cache / (key + ".pickle")
        if args.resume and file.exists():
            with file.open("rb") as f:
                r, p = pickle.load(f)
            games.append(r)
            positions.extend((r, entry) for entry in p)
        else:
            pending.append((task, file))
    print(
        "Benchmark:",
        len(tasks),
        "games;",
        len(inv["opponents"]),
        "unique opponents; cached",
        len(games),
        flush=True,
    )
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(play_task, task): file for task, file in pending}
        for future in as_completed(futures):
            r, p = future.result()
            file = futures[future]
            with file.open("wb") as f:
                pickle.dump((r, p), f, protocol=5)
            games.append(r)
            positions.extend((r, entry) for entry in p)
            if len(games) % 20 == 0:
                print(
                    f"{len(games)}/{len(tasks)} games; champion losses={sum(not g['win'] for g in games)}; elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
    games.sort(key=lambda g: (g["opponent"], g["seed"], g["side"]))
    with (ART / "games.jsonl").open("w", encoding="utf-8") as f:
        for g in games:
            f.write(json.dumps(g, allow_nan=False) + "\n")
    build_reports(inv, metadata, games, positions, args, tests)
    assert_baseline()
    print("AUDIT COMPLETE", flush=True)


def build_reports(inv, metadata, games, positions, args, tests):
    # Implemented separately below so analysis/reporting can be rerun from the completed cache.
    from audit_report_level4 import build

    build(inv, metadata, games, positions, args, tests)


if __name__ == "__main__":
    main()
