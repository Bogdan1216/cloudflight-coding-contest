import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx

from league_arena import arena, model
from tournament_statistics import wilson_interval

R = Path(__file__).resolve().parent
A = R / "artifacts"
PROMOTION_DIRECTORY = A / "promotion"
PROMOTION_DIRECTORY.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


ci = wilson_interval


def save(x):
    (PROMOTION_DIRECTORY / "results.json").write_text(json.dumps(x, indent=2))


def test(p, opp, n, seed):
    x = arena(p, opp, n // 2, seed)
    x["wilson"] = ci(x["wins"], n)
    x["unique_openings"] = len({r["opening"] for r in x["results"]})
    x["largest_opening_share"] = (
        max(__import__("collections").Counter(r["opening"] for r in x["results"]).values()) / n
    )
    return x


def main():
    baseline = sha(A / "champion_v0.onnx")
    submission = sha(R / "model.onnx")
    results = {}
    paths = {k: A / f"candidate_{k}.onnx" for k in "ABC"}
    for k, p in paths.items():
        v = subprocess.run(
            [sys.executable, str(R / "level-3/tools/validate_submission.py"), str(p)],
            capture_output=True,
            text=True,
        )
        (PROMOTION_DIRECTORY / f"{k}_validation.txt").write_text(v.stdout + v.stderr)
        ok = v.returncode == 0 and "ACCEPTED --" in v.stdout
        results[k] = {
            "accepted": ok,
            "sha256": sha(p),
            "bytes": p.stat().st_size,
            "opset": onnx.load(p).opset_import[0].version,
        }
        if not ok:
            save(results)
            continue
        lat = {}
        for b in (1, 8, 16):
            e = model(str(p))
            x = np.load(A / "hard_states.npz")["observations"][:b]
            for _ in range(20):
                e(x)
            t = time.perf_counter()
            for _ in range(200):
                e(x)
            lat[b] = (time.perf_counter() - t) * 5
        results[k]["latency_ms"] = lat
        results[k]["v0"] = test(p, A / "champion_v0.onnx", 200, 11000000)
        save(results)
        print(k, results[k]["v0"]["wins"], "/200", flush=True)
    opponents = {
        "historical": R / "level-3/level4/candidate_0.onnx",
        "retained_exploiter": A / "data_league/exploiter_C.onnx",
        "distinct_rejected": R / "level-3/level4_resnet/calibrated_0_3.onnx",
        "second_adversary": R / "level-3/level4_resnet/best_challenger.onnx",
        "level3": R / "level-3/level3_baseline.onnx",
        "greedy": "greedy",
    }
    matrix = {}
    for k, p in {
        "v0": A / "champion_v0.onnx",
        **{k: p for k, p in paths.items() if results[k]["accepted"]},
    }.items():
        matrix[k] = {}
        for name, opp in opponents.items():
            matrix[k][name] = test(p, opp, 80, 12000000)
            print("league", k, name, matrix[k][name]["wins"], flush=True)
        (PROMOTION_DIRECTORY / "payoff_matrix.json").write_text(json.dumps(matrix, indent=2))
    best = max(
        (k for k in paths if results[k]["accepted"]),
        key=lambda k: (
            min(x["rate"] for x in matrix[k].values()),
            results[k]["v0"]["rate"],
        ),
    )
    results[best]["final_holdout"] = test(paths[best], A / "champion_v0.onnx", 100, 13000000)
    save(results)

    def passed(x):
        return (
            x["rate"] >= 0.56
            and all(v["wins"] / v["games"] >= 0.52 for v in x["sides"].values())
            and x["wilson"][0] > 0.5
        )

    eligible = (
        passed(results[best]["v0"])
        and passed(results[best]["final_holdout"])
        and min(x["rate"] for x in matrix[best].values())
        >= min(x["rate"] for x in matrix["v0"].values())
        and all(matrix[best][o]["rate"] >= matrix["v0"][o]["rate"] - 0.15 for o in opponents)
        and results[best]["v0"]["largest_opening_share"] < 0.25
    )
    lines = [
        "# Promotion decision",
        "",
        f"Best worst-case candidate: {best}. No tuning after holdout.",
        "",
        "| Model | vs v0 | Historical | Exploiter | Distinct reject | Second adversary | Level3 | Greedy | Worst |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, row in matrix.items():
        lines.append(
            "| "
            + k
            + " | "
            + (str(results[k]["v0"]["rate"]) if k != "v0" else "—")
            + " | "
            + " | ".join(f"{row[o]['rate']:.1%}" for o in opponents)
            + f" | {min(x['rate'] for x in row.values()):.1%} |"
        )
    for k, r in results.items():
        lines += [
            "",
            f"## Candidate {k}",
            json.dumps(
                {a: b for a, b in r.items() if a not in ("v0", "final_holdout")},
                indent=2,
            ),
        ]
        for stage in ("v0", "final_holdout"):
            if stage in r:
                lines.append(
                    stage + ": " + json.dumps({a: b for a, b in r[stage].items() if a != "results"})
                )
    if eligible:
        import shutil

        p = A / "tournament_champion_v1.onnx"
        assert not p.exists()
        shutil.copyfile(paths[best], p)
        v = subprocess.run(
            [sys.executable, str(R / "level-3/tools/validate_submission.py"), str(p)],
            capture_output=True,
            text=True,
        )
        (PROMOTION_DIRECTORY / "final_validation.txt").write_text(v.stdout + v.stderr)
        assert v.returncode == 0 and "ACCEPTED --" in v.stdout
        lines += [
            "",
            f"Upload bytes: {p.name}; SHA256 {sha(p)}; bytes {p.stat().st_size}; opset {results[best]['opset']}; ACCEPTED; batch1 ms {results[best]['latency_ms'][1]}",
        ]
    assert sha(A / "champion_v0.onnx") == baseline and sha(R / "model.onnx") == submission
    lines += [
        "",
        "UPLOAD tournament_champion_v1.onnx"
        if eligible
        else "DO NOT UPLOAD — champion_v0 remains stronger",
    ]
    (A / "PROMOTION_DECISION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[-1], flush=True)


if __name__ == "__main__":
    main()
