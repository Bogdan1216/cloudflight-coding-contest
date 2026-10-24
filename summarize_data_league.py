"""Paired robustness comparisons, held-out deep-search metrics and next-cycle mining."""

import hashlib
import json
from collections import Counter

import numpy as np
import torch

from contest_runtime import configure_imports

configure_imports()

from colony_one.onnx_runner import OnnxEvaluator

from train_data_league import ART, OUT, ROOT, dump, initial, metrics, protect


def paired_interval(rows):
    seeds = sorted({r["seed"] for r in rows})
    x = np.array([np.mean([r["win"] for r in rows if r["seed"] == s]) for s in seeds])
    rng = np.random.default_rng(491)
    ix = rng.integers(len(x), size=(5000, len(x)))
    return np.percentile(x[ix].mean(1), [2.5, 97.5]).tolist()


def uplift(candidate, control):
    base = {(r["seed"], r["side"]): r["win"] for r in control["results"]}
    rows = [
        {"seed": r["seed"], "win": int(r["win"]) - int(base[r["seed"], r["side"]])}
        for r in candidate["results"]
    ]
    return {
        "win_rate_difference": float(np.mean([r["win"] for r in rows])),
        "seed_cluster_bootstrap_95": paired_interval(rows),
    }


def main():
    protect()
    control = json.loads((OUT / "champion_control.json").read_text())
    with np.load(OUT / "replay.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    rows = []
    for i, meta in enumerate(data["metadata"]):
        r = json.loads(str(meta))
        r.update(
            obs=data["observations"][i],
            mask=data["masks"][i],
            pi=data["policies"][i],
            z=float(data["outcomes"][i]),
        )
        rows.append(r)
    held = [r for r in rows if int(r["key"][:8], 16) % 10 == 0]
    with np.load(OUT / "reanalysis.npz") as archive:
        re = {key: archive[key] for key in archive.files}
    deep = []
    for i, meta in enumerate(re["metadata"]):
        r = json.loads(str(meta))
        if not bool(re["accepted"][i]) or int(r["key"][:8], 16) % 10 != 0:
            continue
        obs = re["observations"][i]
        mask = np.array(data["masks"][next(j for j, t in enumerate(rows) if t["key"] == r["key"])])
        r.update(obs=obs, mask=mask, pi=re["improved_target"][i])
        deep.append(r)
    summary = {
        "promoted": False,
        "champion_sha256": hashlib.sha256((ART / "champion_v0.onnx").read_bytes()).hexdigest(),
        "control": control,
        "candidates": {},
        "architecture_changed": False,
        "champion_holdout": metrics(initial(0), held),
    }
    for letter in "ABC":
        p = ART / f"candidate_{letter}_report.json"
        report = json.loads(p.read_text())
        model = initial(0)
        model.load_state_dict(torch.load(OUT / f"candidate_{letter}.pt", weights_only=True))
        report["deeper_mcts_holdout"] = metrics(model, deep) if deep else {"n": 0}
        report["provenance"] = {
            "initial_onnx_sha256": summary["champion_sha256"],
            "initial_weights_sha256": hashlib.sha256(
                (ROOT / "level-3/level4/best.pt").read_bytes()
            ).hexdigest(),
            "replay_sha256": hashlib.sha256((OUT / "replay.npz").read_bytes()).hexdigest(),
            "scene_sha256": hashlib.sha256(
                (ROOT / "level-3/colony_one/scene.json").read_bytes()
            ).hexdigest(),
            "normal_simulations": 60,
            "reanalysis_simulations": 400,
            "evaluation_simulations": 100,
            "training_rounds": 9,
            "optimizer": "AdamW lr=1e-4 weight_decay=1e-4, compact warm-start, batch=128",
        }
        report["matched_control_uplift"] = {
            name: uplift(report["arena"][name], control[name]) for name in control
        }
        report["arena"]["champion_v0"]["paired_95"] = paired_interval(
            report["arena"]["champion_v0"]["results"]
        )
        report["training_side_draws"] = {
            side: sum(v for k, v in report["sampling_counts"].items() if ":" + side + ":" in k)
            for side in ("CYAN", "MAGENTA")
        }
        report["training_phase_draws"] = {
            phase: sum(v for k, v in report["sampling_counts"].items() if k.endswith(":" + phase))
            for phase in ("opening", "middle", "firewall", "endgame")
        }
        dump(p, report)
        summary["candidates"][letter] = {
            k: report[k]
            for k in [
                "training_seed",
                "bytes",
                "validator",
                "holdout",
                "deeper_mcts_holdout",
                "arena",
                "matched_control_uplift",
            ]
        }
    for letter in "ABC":
        p = OUT / f"exploiter_{letter}_report.json"
        r = json.loads(p.read_text())
        combined = r["arena"]["results"] + r.get("confirmation", {}).get("results", [])
        ci = paired_interval(combined)
        r["combined_paired_95"] = ci
        r["positive_on_both_seed_blocks"] = r.get("reproduced_weakness", False)
        r["statistically_established_edge"] = ci[0] > 0.5
        r["reproduced_weakness"] = r["statistically_established_edge"]
        dump(p, r)
    # Save a transparent next-cycle mining pass. These new flags do not claim to
    # have affected the already completed candidate training.
    champion = OnnxEvaluator(ART / "champion_v0.onnx")
    mined = []
    reasons = []
    for start in range(0, len(rows), 128):
        logits, values = champion(np.stack([r["obs"] for r in rows[start : start + 128]]))
        for offset, r in enumerate(rows[start : start + 128]):
            raw = logits[offset, r["mask"]].astype(np.float64)
            raw = np.exp(raw - raw.max())
            raw /= raw.sum()
            h = float(-(raw[raw > 0] * np.log(raw[raw > 0])).sum()) / max(1.0, np.log(len(raw)))
            tv = float(abs(raw - r["pi"][r["mask"]]).sum() / 2)
            tags = []
            if values[offset] * r["z"] < 0:
                tags.append("value_sign_error")
            if h >= 0.9:
                tags.append("high_policy_entropy")
            if tv >= 0.5:
                tags.append("policy_search_disagreement")
            if r["extra"].get("near_terminal"):
                tags.append("near_terminal")
            if r["phase"] in ("firewall", "endgame"):
                tags.append(r["phase"])
            if tags:
                mined.append(r)
                reasons.append(tags)
    np.savez_compressed(
        OUT / "next_cycle_hard_states.npz",
        observations=np.stack([r["obs"] for r in mined]),
        masks=np.stack([r["mask"] for r in mined]),
        policies=np.stack([r["pi"] for r in mined]),
        outcomes=np.array([r["z"] for r in mined]),
        metadata=np.array(
            [
                json.dumps(
                    {
                        "key": r["key"],
                        "source": r["source"],
                        "phase": r["phase"],
                        "side": r["side"],
                        "round": r["round"],
                        "actions_left": r["left"],
                        "reasons": tags,
                    }
                )
                for r, tags in zip(mined, reasons)
            ]
        ),
    )
    summary["next_cycle_mining"] = {
        "positions": len(mined),
        "reasons": dict(Counter(t for tags in reasons for t in tags)),
        "consumed_by_current_candidates": False,
    }
    # Selection for review only: worst of the two adversarial rates, then champion score.
    ranking = sorted(
        "ABC",
        key=lambda x: (
            min(
                summary["candidates"][x]["arena"][o]["rate"]
                for o in ("calibrated_adversary", "second_adversary")
            ),
            summary["candidates"][x]["arena"]["champion_v0"]["rate"],
        ),
        reverse=True,
    )
    summary["review_ranking"] = ranking
    dump(OUT / "summary.json", summary)
    lines = [
        "# Compact data/opponent experiment",
        "",
        "No promotion; champion_v0 and model.onnx remain byte-identical.",
        "",
        "| Candidate | Champion | Adversary 1 | Adversary 2 | Level 3 | Greedy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for letter in "ABC":
        r = summary["candidates"][letter]["arena"]
        lines.append(
            "| "
            + letter
            + " | "
            + " | ".join(
                f"{r[k]['wins']}/{r[k]['games']}"
                for k in (
                    "champion_v0",
                    "calibrated_adversary",
                    "second_adversary",
                    "level3",
                    "greedy",
                )
            )
            + " |"
        )
    lines += [
        "",
        "Control champion scores on the same seeds: "
        + ", ".join(f"{k}: {v['wins']}/{v['games']}" for k, v in control.items())
        + ".",
        "",
        f"Review ranking by worst adversarial matchup then champion score: {ranking}. This is exploratory selection, not a promotion decision.",
        "",
        "All three main seeds use the same fixed multi-source replay and state-group heldout split. Source/side/phase draw counts, separate losses, calibration, deeper-search agreement, matched-control paired bootstrap intervals, checkpoint hashes and latency are in candidate reports.",
        "",
        "Limitations: small arena samples; three-seed selection on these arenas needs fresh final confirmation. Exploiter C had positive point scores on both blocks, but its confidence interval must be checked before claiming a reliable edge. Next-cycle mining is saved separately and was not consumed by these completed candidates.",
        "",
        "Reanalysis cost and target acceptance are in reanalysis_report.json. Improved search values were saved as diagnostics; value training kept actual outcomes or engine-proven terminal labels.",
        "",
        "Reproduce with `.venv/Scripts/python.exe train_data_league.py`, then `league_control.py`, then `summarize_data_league.py`. No script promotes or overwrites the submission.",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines))
    protect()
    print("REVIEW RANKING", ranking, flush=True)


if __name__ == "__main__":
    main()
