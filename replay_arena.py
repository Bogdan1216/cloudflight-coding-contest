"""Fresh conservative qualification, frozen candidates and independent hold-out."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx

from league_arena import arena, model
from promotion_arena import ci

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
OUT = ART / "replay_training"
ARENA = OUT / "arenas"
ARENA.mkdir(exist_ok=True)
CHAMP = ART / "champion_before_replay_training.onnx"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2))


def enrich(x):
    x["wilson95"] = ci(x["wins"], x["games"])
    for side, row in x["sides"].items():
        row["rate"] = row["wins"] / row["games"]
        row["wilson95"] = ci(row["wins"], row["games"])
    return x


def merge(a, b):
    return enrich(
        {
            "wins": a["wins"] + b["wins"],
            "games": a["games"] + b["games"],
            "rate": (a["wins"] + b["wins"]) / (a["games"] + b["games"]),
            "sides": {
                s: {
                    "wins": a["sides"][s]["wins"] + b["sides"][s]["wins"],
                    "games": a["sides"][s]["games"] + b["sides"][s]["games"],
                }
                for s in a["sides"]
            },
            "results": a["results"] + b["results"],
        }
    )


def test(path, opp, games, seed):
    return enrich(arena(path, opp, games // 2, seed, workers=8))


def passed(x):
    return (
        x["rate"] >= 0.56
        and min(r["rate"] for r in x["sides"].values()) >= 0.52
        and x["wilson95"][0] > 0.5
    )


def main():
    baseline = sha(CHAMP)
    assert sha(ROOT / "model.onnx") == baseline
    results = {}
    paths = {}
    frozen = OUT / "frozen_candidates"
    frozen.mkdir(exist_ok=True)
    observations = np.load(ART / "hard_states.npz")["observations"]
    for name in "ABC":
        source = ART / f"candidate_{name}.onnx"
        training = json.loads((OUT / f"candidate_{name}_training.json").read_text())
        assert sha(source) == training["sha256"]
        p = frozen / f"candidate_{name}_{sha(source)[:12]}.onnx"
        if p.exists():
            assert p.read_bytes() == source.read_bytes()
        else:
            shutil.copyfile(source, p)
            p.chmod(0o444)
        validator = subprocess.run(
            [
                sys.executable,
                str(ROOT / "level-3/tools/validate_submission.py"),
                str(p),
            ],
            capture_output=True,
            text=True,
        )
        (ARENA / f"{name}_validation.txt").write_text(validator.stdout + validator.stderr)
        accepted = validator.returncode == 0 and "ACCEPTED --" in validator.stdout
        results[name] = {
            "sha256": sha(p),
            "filename": str(p.relative_to(ROOT)),
            "bytes": p.stat().st_size,
            "validator": "ACCEPTED" if accepted else "REJECTED",
            "opset": onnx.load(p).opset_import[0].version,
        }
        save(ARENA / "results.json", results)
        if not accepted:
            continue
        paths[name] = p
        ev = model(str(p))
        latency = {}
        for b in (1, 8, 16):
            for _ in range(20):
                ev(observations[:b])
            t = time.perf_counter()
            for _ in range(200):
                ev(observations[:b])
            latency[b] = (time.perf_counter() - t) * 5
        results[name]["latency_ms"] = latency
        head = test(p, CHAMP, 200, 31000000)
        save(ARENA / f"{name}_initial.json", head)
        # Resolve near-threshold aggregate/side samples with a fresh block.
        if (head["wilson95"][0] <= 0.5 and head["wilson95"][1] >= 0.56) or any(
            0.48 <= v["rate"] < 0.52 for v in head["sides"].values()
        ):
            extension = test(p, CHAMP, 200, 34000000)
            save(ARENA / f"{name}_extension.json", extension)
            head = merge(head, extension)
        results[name]["qualification"] = head
        save(ARENA / "results.json", results)
        print(
            "qualification",
            name,
            head["wins"],
            "/",
            head["games"],
            head["sides"],
            flush=True,
        )
    oldb = next((OUT / "previous_candidates").glob("candidate_B_30e9913e8dd0.onnx"))
    opponents = {
        "historical": ROOT / "level-3/level4/candidate_0.onnx",
        "previous_B": oldb,
        "exploiter_C": ART / "data_league/exploiter_C.onnx",
        "distinct_rejected": ROOT / "level-3/level4_resnet/calibrated_0_3.onnx",
        "second_adversary": ROOT / "level-3/level4_resnet/best_challenger.onnx",
        "level3": ROOT / "level-3/level3_baseline.onnx",
        "greedy": "greedy",
    }
    matrix = {}
    for name, path in {"champion": CHAMP, **paths}.items():
        matrix[name] = {}
        for opponent, p in opponents.items():
            matrix[name][opponent] = test(path, p, 80, 32000000)
            save(ARENA / "payoffs.json", matrix)
            print(
                "league",
                name,
                opponent,
                matrix[name][opponent]["wins"],
                "/80",
                flush=True,
            )
    suite = json.loads((ART / "tactical_regression.json").read_text())

    def tactical_pass(name):
        fixed = suite[name]["known_losing_states_fixed"]
        retained = suite[name]["known_winning_states_retained"]
        return (
            fixed["total"] > 0
            and fixed["fixed"] / fixed["total"] > 0.5
            and retained["retained"] / max(1, retained["total"]) >= 0.85
        )

    selected = max(
        paths,
        key=lambda name: (
            passed(results[name]["qualification"]) and tactical_pass(name),
            min(x["rate"] for x in matrix[name].values()),
            results[name]["qualification"]["rate"],
        ),
    )
    results[selected]["holdout"] = test(paths[selected], CHAMP, 100, 33000000)
    save(ARENA / "results.json", results)
    robust = all(
        matrix[selected][o]["rate"] >= matrix["champion"][o]["rate"] - 0.15 for o in opponents
    )
    eligible = (
        passed(results[selected]["qualification"])
        and passed(results[selected]["holdout"])
        and tactical_pass(selected)
        and robust
    )
    decision = {
        "selected": selected,
        "promotable": eligible,
        "discovery_pass": passed(results[selected]["qualification"]),
        "holdout_pass": passed(results[selected]["holdout"]),
        "tactical_pass": tactical_pass(selected),
        "robustness_pass": robust,
        "opponents": {k: str(v) for k, v in opponents.items()},
        "champion_sha256": baseline,
        "seed_schedule": {
            "training_selfplay": [22000000, 22000015],
            "qualification": [31000000, 31000099],
            "league": [32000000, 32000039],
            "holdout": [33000000, 33000049],
            "extension": [34000000, 34000099],
        },
    }
    # This archive is an upload proposal, never the current submission.
    if eligible:
        target = ART / "tournament_replay_challenger.onnx"
        assert not target.exists()
        shutil.copyfile(paths[selected], target)
        validation = subprocess.run(
            [
                sys.executable,
                str(ROOT / "level-3/tools/validate_submission.py"),
                str(target),
            ],
            capture_output=True,
            text=True,
        )
        (ARENA / "final_validation.txt").write_text(validation.stdout + validation.stderr)
        assert validation.returncode == 0 and "ACCEPTED --" in validation.stdout
        decision["upload_filename"] = target.name
        decision["upload_sha256"] = sha(target)
    assert sha(CHAMP) == baseline and sha(ROOT / "model.onnx") == baseline
    save(ARENA / "decision.json", decision)
    with (ART / "arena_payoff_matrix.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "vs_current_champion", *opponents, "worst"])
        for name, row in matrix.items():
            writer.writerow(
                [
                    name,
                    results[name]["qualification"]["rate"] if name != "champion" else "",
                    *[row[o]["rate"] for o in opponents],
                    min(x["rate"] for x in row.values()),
                ]
            )
    print("COMPLETE", decision, flush=True)


if __name__ == "__main__":
    main()
