"""Assemble replay-training evidence without modifying any champion bytes."""

import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict

import numpy as np

from contest_runtime import configure_imports

configure_imports()

from colony_one import encoding
from colony_one.onnx_runner import OnnxEvaluator

from kernel_safety_oracle import Oracle
from replay_reanalysis import ART, OUT, restore
from replay_reconstruct import IDS, parse
from replay_teachers import load


def pct(x):
    return "n/a" if x is None else f"{x * 100:.2f}%"


def interval(x):
    return f"{pct(x[0])}â€“{pct(x[1])}"


def notation(row, action):
    m = row["meta"]
    e = restore(row["obs"], m["side"], m["round"], m["actions_left"])
    a = encoding.decode_action(action, e.current_team, e.board)
    return e.format_action(a) + " " + a.kind


def main():
    baseline = json.loads((ART / "champion_before_replay_training.json").read_text())
    records = json.loads((OUT / "critical_analysis.json").read_text())
    teacher_original = {r["meta"]["key"]: r for r in load(OUT / "teachers.npz")}
    teachers = {r["meta"]["key"]: r for r in load(OUT / "final_teachers.npz")}
    defenses = json.loads((OUT / "exact_replay_defenses.json").read_text())
    hypothesis = json.loads((ART / "kernel_safety_report.json").read_text())
    diagnosis = json.loads((OUT / "search_diagnosis.json").read_text())
    confirmation = json.loads((OUT / "opening_error_confirmation.json").read_text())
    confirmed = {(r["game_id"], r["ply"]): r for r in confirmation}
    all_rows = []
    games = []
    for game in IDS:
        rows, info = parse(game)
        all_rows += rows
        games.append(info)
    lookup = {(r["meta"]["game_id"], r["meta"]["ply"]): r for r in all_rows}
    first = []
    for game in IDS:
        candidates = [
            r for r in records if r["game_id"] == game and r["outcome"] < 0 and r["reason"]
        ]
        supported = [
            r
            for r in candidates
            if r["ply"] > 8
            or any("exact_next_turn" in x for x in r["reason"])
            or confirmed.get((game, r["ply"]), {}).get("stable_substantial_gap")
        ]
        if supported:
            r = min(supported, key=lambda r: r["ply"])
            r["evidence"] = (
                "exact next-turn loss after played action; safe alternative exists"
                if any("exact_next_turn" in x for x in r["reason"])
                else "deep-search value-gap estimate; not a forced-loss proof"
            )
            if r["ply"] <= 8:
                r["opening_confirmation"] = confirmed[game, r["ply"]]
            first.append(r)
    # The permanent dataset retains original outcomes alongside teacher and
    # exact tactical targets, preventing provenance from being conflated.
    labels = save_labeled_replay_dataset(all_rows, teachers, defenses, teacher_original)
    write_critical_error_table(first, lookup)
    write_kernel_safety_report(hypothesis, defenses, labels)
    tactical = json.loads((ART / "tactical_regression.json").read_text())
    firewall = json.loads((ART / "firewall_report.json").read_text())
    danger_rows = {
        r["meta"]["key"]: r
        for r, x in zip(all_rows, labels)
        if x["own_kernel_death_unavoidable_next_turn"]
        and defenses[r["meta"]["key"]]["no_safe_turn_completion"]
    }
    danger_calibration = {}
    for name in ("champion", "A", "B", "C"):
        tactical[name]["summary"]["tactical_macro_score"] = (
            tactical[name]["summary"]["loss_survival"]
            + tactical[name]["summary"]["winning_retention"]
        ) / 2
        if danger_rows:
            path = ART / (
                "champion_before_replay_training.onnx"
                if name == "champion"
                else f"candidate_{name}.onnx"
            )
            ev = OnnxEvaluator(path)
            inputs = np.stack([r["obs"] for r in danger_rows.values()])
            values = np.concatenate([ev(inputs[i : i + 16])[1] for i in range(0, len(inputs), 16)])
            danger_calibration[name] = {
                "states": len(values),
                "mean_value": float(values.mean()),
                "value_mae_against_exact_minus_one": float(abs(values + 1).mean()),
                "incorrect_positive_fraction": float((values > 0).mean()),
                "scope": "full replay analysis/training states, not independent hold-out",
            }
    hypothesis["kernel_danger_value_calibration"] = danger_calibration
    (ART / "kernel_safety_report.json").write_text(json.dumps(hypothesis, indent=2))
    (ART / "tactical_regression.json").write_text(json.dumps(tactical, indent=2))
    firewall["evaluation"] = {
        k: {
            "accuracy": v["summary"]["firewall_survival_accuracy"],
            "fixable_states": v["summary"]["firewall_fixable_n"],
        }
        for k, v in tactical.items()
    }
    firewall["score_definition"] = (
        "On defendable critical pre-firewall real positions, at least 0.5 raw legal policy mass on exact safe turn-completion actions. Singleton defendable exposure: no broad generalization claim."
    )
    (ART / "firewall_report.json").write_text(json.dumps(firewall, indent=2))
    lines = [
        "# Tournament replay analysis",
        "",
        f"All {len(games)} logs reconstructed exactly: {len(all_rows)} action-state instances. Original captures, redirects, firewall removals and final winners agree with the official engine.",
        "",
        "| Replay | Actual winner | Actions | Terminal |",
        "|---|---|---:|---|",
    ]
    for g in games:
        lines.append(f"| {g['game_id']} | {g['winner']} | {g['actions']} | {g['terminal']} |")
    lines += [
        "",
        "## Kernel-safety hypothesis",
        "",
        "Four of five observed losses expose CYAN to an engine-proven Kernel capture within the next MAGENTA turn. The fifth loses to the firewall. Witness action sequences were executed and checked against the engine. No bodyguard-break-then-Kernel-capture witness occurs in these observed loss handoffs; this motif was not invented for the corpus.",
        "",
        "The attack oracle enumerates the actual attacking sideâ€™s remaining legal actions; it never skips the defending sideâ€™s action or flips the board turn. The defense oracle enumerates all own remaining-turn completions and all opponent-turn replies. Separate labels distinguish Kernel death from terminal bare-Kernel losses. Firewall ring exposure is a stationary projection, not proof that escape is impossible.",
        "",
        f"Complete defense enumeration: {len(defenses)} unique replay states, {sum(x['kernel_unique_defense'] for x in defenses.values())} unique-defense states. Exact safety is bounded to this turn/reply; surviving it does not prove an eventual win.",
        "",
        "## Earliest supported critical errors in the examined windows",
        "",
        "The last ten CYAN decision points in every loss were examined. Search-value gaps are estimates, not forced-loss proofs. Early opening gaps were independently checked with five paired MCTS800 seeds. These are earliest supported errors within the examined window, not a proof of the earliest global cause of defeat.",
        "",
        "| Match | Ply | Played | Better alternative | Value played | Value alternative | Evidence |",
        "|---|---:|---|---|---:|---:|---|",
    ]
    for r in first:
        row = lookup[r["game_id"], r["ply"]]
        lines.append(
            f"| {r['game_id']} | {r['ply']} | {notation(row, r['played_action'])} | {notation(row, r['best_safe_alternative'])} | {r['value_played']:.3f} | {r['value_best']:.3f} | {r['evidence']} |"
        )
    lines += [
        "",
        "The firewall example illustrates why the final move is too late: at ply 30 the Kernel has no safe legal turn completion, whereas ply 29 still has defenses. In match 11899, the final position at ply 26 is already beyond repair within this horizon; the preceding ply 25 is the relevant defensive decision.",
        "",
        "## Search versus network",
        "",
        "| Match / final CYAN ply | 25 | 50 | 100 | 200 | 400 | 800 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in diagnosis:
        lines.append(
            "| "
            + f"{r['game_id']} / {r['ply']}"
            + " | "
            + " | ".join("safe" if x["safe_defense"] else "miss" for x in r["budget_curve"])
            + " |"
        )
    lines += [
        "",
        "A miss at an already unavoidable state is not a search failure. See the exact safe-action lists in `replay_training/search_diagnosis.json`. At the earlier critical decisions, 11397 and 12400 become safe at MCTS400; 11899 becomes safe at MCTS800. The defendable 11647 state is missed even at MCTS800. This supports both search-budget sensitivity and bad learned priors/value estimates. It does not establish that network capacity is inadequate.",
        "",
        "## Teachers, counterfactuals and controlled training",
        "",
        "Every replay action received MCTS400 visit targets. The last six CYAN decisions in wins and last ten in losses also received top-four-alternative child reanalysis. Actual losing alternatives are retained as hard negatives; safe alternatives remain distinct counterfactual records. Leaf values are corrected only when official legal transitions prove an immediate Kernel capture, during dataset generation. The exported models contain no oracle or added tactical rules.",
        "",
        "All candidates use the same 709,506-trainable-parameter compact architecture and exact champion weights, 12 epochs Ă— 24 minibatches of 128, AdamW at 1e-4, and the same training seed. Requested source sampling is 30% standard self-play, 25% replay losses, 20% counterfactuals, 15% replay wins, 10% historical retention. Source/side sampling and exact-state deduplication are recorded. B/C use at most 2Ă— internal loss-sample weights for high-risk cases. C adds 0.2Ă— training-only auxiliary BCE; its head is not exported.",
        "",
        "The replay corpus includes 28 natural positions one, two or three turns before firewall transitions. Kernel ring exposure is present in two instances, with only one defendable critical fixture. This is a limited firewall curriculum and does not justify broad firewall-generalization claims.",
        "",
        "Held-out training metrics split exact canonical state hashes modulo ten. Related states from the same games can occur on both sides of that split; only fresh full-game arenas measure generalization.",
        "",
        "| Model | Fixed original failures | Retained original winning fixtures | Kernel safety | Firewall strong-safe-mass accuracy |",
        "|---|---|---|---:|---:|",
    ]
    for name, result in tactical.items():
        fix = result["known_losing_states_fixed"]
        keep = result["known_winning_states_retained"]
        s = result["summary"]
        lines.append(
            f"| {name} | {fix['fixed']}/{fix['total']} | {keep['retained']}/{keep['total']} | {pct(s['kernel_safety_test'])} | {pct(s['firewall_survival_accuracy'])} |"
        )
    lines += [
        "",
        "Winning retention uses exact own-turn wins when available and otherwise safe teacher-top-three agreement, a regression proxy. It does not claim an eventual win for every fixture. The fixed-fixture suite was used for training and diagnosis; it is not an independent hold-out.",
        "",
        "Detailed provenance: `tournament_replay_dataset.npz`, `critical_error_table.csv`, `kernel_safety_report.json`, `firewall_report.json`, `tactical_regression.json`, and `replay_training/` raw teacher/training reports.",
    ]
    (ART / "tournament_replay_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # The remaining report is produced only after the frozen hold-out exists.
    write_final_candidate_report(baseline, tactical)


def save_labeled_replay_dataset(all_rows, teachers, defenses, teacher_original):
    labels = []
    oracle = Oracle()
    for r in all_rows:
        k = r["meta"]["key"]
        t = teachers[k]
        if k not in teacher_original:
            raise ValueError(f"Missing original teacher provenance for state {k}")
        meta = r["meta"]
        e = restore(r["obs"], meta["side"], meta["round"], meta["actions_left"])
        victim = "MAGENTA" if e.current_team == "CYAN" else "CYAN"
        labels.append(
            {
                "opponent_kernel": oracle.attack(e, victim),
                "own_kernel_death_unavoidable_next_turn": t["extra"]["aux_kernel_death"],
                "exact_own_defenses": defenses[k],
            }
        )
    np.savez_compressed(
        ART / "tournament_replay_dataset.npz",
        observations=np.stack([r["obs"] for r in all_rows]),
        legal_masks=np.stack([r["mask"] for r in all_rows]),
        actions=np.array([r["meta"]["played_action"] for r in all_rows], np.int32),
        outcomes=np.array([r["meta"]["outcome"] for r in all_rows], np.float32),
        metadata=np.array([json.dumps(r["meta"]) for r in all_rows]),
        deep_mcts_policies=np.stack([teachers[r["meta"]["key"]]["pi"] for r in all_rows]),
        training_value_targets=np.array(
            [teachers[r["meta"]["key"]]["z"] for r in all_rows], np.float32
        ),
        oracle_labels=np.array([json.dumps(x) for x in labels]),
    )
    return labels


def write_critical_error_table(first, lookup):
    fields = [
        "game_id",
        "ply",
        "state_dataset",
        "state_key",
        "played_action",
        "best_action",
        "value_played",
        "value_best",
        "delta",
        "safe_alternative",
        "safe_alternative_value",
        "safe_alternative_delta",
        "network_value",
        "search_value",
        "evidence",
        "reason",
        "kernel_safety_labels",
    ]
    with (ART / "critical_error_table.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in first:
            row = lookup[r["game_id"], r["ply"]]
            deep_value = next(
                a["value"] for a in r["alternatives"] if a["action"] == r["best_action"]
            )
            record = {
                **r,
                "state_dataset": "tournament_replay_dataset.npz",
                "state_key": r["key"],
                "played_action": notation(row, r["played_action"]),
                "best_action": notation(row, r["best_action"]),
                "value_best": deep_value,
                "delta": deep_value - r["value_played"],
                "safe_alternative": notation(row, r["best_safe_alternative"]),
                "safe_alternative_value": r["value_best"],
                "safe_alternative_delta": r["delta"],
            }
            writer.writerow(
                {
                    k: json.dumps(record[k]) if isinstance(record[k], (list, dict)) else record[k]
                    for k in fields
                }
            )


def write_kernel_safety_report(hypothesis, defenses, labels):
    hypothesis["complete_defense_enumeration"] = {
        "unique_replay_positions": len(defenses),
        "unique_defense_states": sum(d["kernel_unique_defense"] for d in defenses.values()),
        "no_safe_current_turn_completion": sum(
            d["no_safe_turn_completion"] for d in defenses.values()
        ),
        "cache": "replay_training/exact_replay_defenses.json",
        "definition": "Exists own legal remaining-turn completion that avoids every opponent remaining-turn terminal win. Captures, bare-Kernel adjudication and firewall use official env.step.",
    }
    hypothesis["bodyguard_break_label_definition"] = (
        "Either directly capturing the final guard or a redirected Kernel attack can remove the bodyguard before the second-action Kernel capture."
    )
    hypothesis["bodyguard_break_then_kill"] = sum(
        x["opponent_kernel"]["kernel_bodyguard_break_then_dead"] for x in labels
    )
    (ART / "kernel_safety_report.json").write_text(json.dumps(hypothesis, indent=2))


def write_final_candidate_report(baseline, tactical):
    arena = OUT / "arenas"
    decision = json.loads((arena / "decision.json").read_text())
    results = json.loads((arena / "results.json").read_text())
    matrix = json.loads((arena / "payoffs.json").read_text())
    selected = decision["selected"]
    best = results[selected]
    modelpath = ART.parent / best["filename"]
    expected = best["sha256"]
    assert hashlib.sha256(modelpath.read_bytes()).hexdigest() == expected
    opponent_hashes = {
        name: hashlib.sha256(__import__("pathlib").Path(path).read_bytes()).hexdigest()
        for name, path in decision["opponents"].items()
        if path != "greedy"
    }
    source_files = [
        "level-3/colony_one/mcts.py",
        "level-3/colony_one/env.py",
        "level-3/colony_one/rules.py",
        "level-3/colony_one/encoding.py",
        "level-3/colony_one/scene.json",
        "kernel_safety_oracle.py",
        "replay_train.py",
        "replay_arena.py",
        "league_arena.py",
    ]
    (arena / "reproducibility.json").write_text(
        json.dumps(
            {
                "opponent_sha256": opponent_hashes,
                "source_sha256": {
                    p: hashlib.sha256((ART.parent / p).read_bytes()).hexdigest()
                    for p in source_files
                },
            },
            indent=2,
        )
    )
    validator = subprocess.run(
        [
            sys.executable,
            str(ART.parent / "level-3/tools/validate_submission.py"),
            str(modelpath),
        ],
        capture_output=True,
        text=True,
    )
    (arena / "selected_final_validation.txt").write_text(validator.stdout + validator.stderr)
    assert validator.returncode == 0 and "ACCEPTED --" in validator.stdout
    ev = OnnxEvaluator(modelpath)
    x = np.load(ART / "hard_states.npz")["observations"]
    lat = {}
    for b in (1, 8, 16):
        for _ in range(20):
            ev(x[:b])
        t = time.perf_counter()
        for _ in range(200):
            ev(x[:b])
        lat[b] = (time.perf_counter() - t) * 5
    best["final_latency_ms"] = lat
    best["final_validator"] = "ACCEPTED"
    (arena / "results.json").write_text(json.dumps(results, indent=2))
    qualification = best["qualification"]
    holdout = best["holdout"]
    worst = min(matrix[selected], key=lambda k: matrix[selected][k]["rate"])
    from promotion_arena import ci

    pooled_wins = qualification["wins"] + holdout["wins"]
    pooled_games = qualification["games"] + holdout["games"]
    pooled_sides = {
        s: (qualification["sides"][s]["wins"] + holdout["sides"][s]["wins"])
        / (qualification["sides"][s]["games"] + holdout["sides"][s]["games"])
        for s in qualification["sides"]
    }
    required = {"summary", "known_losing_states_fixed", "known_winning_states_retained"}
    if not required.issubset(tactical[selected]):
        raise ValueError(f"Incomplete tactical evidence for candidate {selected}")
    final = [
        "# Final replay-trained candidate report",
        "",
        "**UPLOAD PROPOSAL PASSED**"
        if decision["promotable"]
        else "**DO NOT DEPLOY: no candidate passed every required gate.**",
        "",
        "The local champion and submission remain unchanged. The frozen before-training archive is permanent. No upload was performed.",
        "",
        f"Current champion: `{baseline['filename']}`; SHA256 `{baseline['sha256']}`; {baseline['bytes']:,} bytes; opset {baseline['opset']}; {baseline['parameter_count']:,} trainable parameters ({baseline['initializer_elements']:,} initializer elements including fixed buffers); validator ACCEPTED.",
        "",
        f"Best challenger: candidate **{selected}**, `{best['filename']}`; SHA256 `{expected}`; {best['bytes']:,} bytes; opset {best['opset']}. Selection prioritizes passing all discovery/tactical gates, then strongest worst-opponent rate, then direct champion rate. All three fail the majority-of-known-failures tactical gate.",
        "",
        "| Candidate | Qualification | CYAN | MAGENTA | Wilson 95% | Fixed failures | Retained wins |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for name, r in results.items():
        a = r["qualification"]
        f = tactical[name]["known_losing_states_fixed"]
        k = tactical[name]["known_winning_states_retained"]
        final.append(
            f"| {name} | {a['wins']}/{a['games']} ({pct(a['rate'])}) | {pct(a['sides']['CYAN']['rate'])} | {pct(a['sides']['MAGENTA']['rate'])} | {interval(a['wilson95'])} | {f['fixed']}/{f['total']} | {k['retained']}/{k['total']} |"
        )
    final += [
        "",
        f"Independent frozen hold-out for {selected}: **{holdout['wins']}/{holdout['games']} ({pct(holdout['rate'])})**, CYAN {pct(holdout['sides']['CYAN']['rate'])}, MAGENTA {pct(holdout['sides']['MAGENTA']['rate'])}, Wilson 95% {interval(holdout['wilson95'])}. No training or model tuning followed hold-out exposure.",
        "",
        f"Descriptive pooled head-to-head: {pooled_wins}/{pooled_games} ({pct(pooled_wins / pooled_games)}), CYAN {pct(pooled_sides['CYAN'])}, MAGENTA {pct(pooled_sides['MAGENTA'])}, Wilson95 {interval(ci(pooled_wins, pooled_games))}. This does not replace the separate qualification and hold-out gates.",
        "",
        "## League payoff matrix",
        "",
        "| Model | " + " | ".join(matrix["champion"]) + " | Worst |",
        "|---|" + "---:|" * (len(matrix["champion"]) + 1),
    ]
    for name, row in matrix.items():
        final.append(
            "| "
            + name
            + " | "
            + " | ".join(pct(v["rate"]) for v in row.values())
            + " | "
            + pct(min(v["rate"] for v in row.values()))
            + " |"
        )
    final += [
        "",
        "Each league cell contains 80 paired games, 40 per side. Direct qualification and hold-out are separate from these screening estimates. Files and opponent hashes are in the arena manifest; the previous strongest B was archived before reusing the A/B/C filenames.",
        "",
        f"Worst challenger matchup: **{worst} {matrix[selected][worst]['wins']}/80 ({pct(matrix[selected][worst]['rate'])})**.",
        "",
        "## Gate decision",
        "",
        f"- Discovery gate: {decision['discovery_pass']}.",
        f"- Fresh hold-out gate: {decision['holdout_pass']}.",
        f"- Majority-of-known-failures plus retention gate: {decision['tactical_pass']}.",
        f"- League regression gate: {decision['robustness_pass']}.",
        "",
        "Promotion requires â‰Ą56% overall, â‰Ą52% each side and Wilson lower bound >50% in qualification and hold-out, more than half the original failing tactical fixtures fixed, at least 85% of original successful winning fixtures retained, and no league regression larger than 15 percentage points. A positive small arena is insufficient.",
        "",
        f"Exact best-candidate final validation: **ACCEPTED**. Final CPU inference means after 20 warm-up / 200 calls: batch1 {lat[1]:.3f} ms, batch8 {lat[8]:.3f} ms, batch16 {lat[16]:.3f} ms. One dynamic FLOAT input [batch,16,8,8], FLOAT policy [batch,4096], FLOAT value [batch], embedded weights, opset17 and accepted operators. Official Windows resource checks are approximate and do not reproduce Linux hard limits.",
        "",
        "Search settings: unmodified official MCTS100, c_puct1.5, batch8, virtual_loss1, root alpha0.3/epsilon0.15, opening temperatures1.0/0.5 over first eight actions, adaptive budget disabled. Seeds: training self-play22,000,000â€“22,000,015; qualification31,000,000â€“31,000,099; league32,000,000â€“32,000,039; hold-out33,000,000â€“33,000,049; qualification extension34,000,000â€“34,000,099. Role-independent paired RNG streams match the preceding benchmark protocol.",
        "",
        "## Interpretation",
        "",
        "The new data produces promising full-game results, but every controlled candidate fixes only three of nine original tactical failures and leaves the critical firewall policy-mass test unresolved. This does not meet the requested defensive improvement standard. Aux-task improvements cannot be claimed from one qualification block; paired game rows and the league give the relevant evidence. No architecture-capacity conclusion follows from these experiments.",
        "",
        "The next supported experiment is more diverse exact defensive/firewall counterfactual data with teachers checked against the bounded-turn oracle, while retaining the offensive fixtures. The observed failures do not support enlarging the model by default.",
        "",
        "Evidence: [replay analysis](tournament_replay_analysis.md), [tactical fixtures](tactical_regression.json), [payoffs](arena_payoff_matrix.csv), and raw files under `replay_training/arenas/`.",
    ]
    final += [
        "",
        "## Training hold-out diagnostics",
        "",
        "| Model | Policy loss | Policy KL | Value MAE | Value sign | Teacher top1 | Teacher top3 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in "ABC":
        training = json.loads((OUT / f"candidate_{name}_training.json").read_text())
        m = training["heldout"]
        final.append(
            f"| {name} | {m['policy_cross_entropy']:.3f} | {m['policy_kl']:.3f} | {m['value_mae']:.3f} | {pct(m['value_sign_accuracy'])} | {pct(m['policy_top1_target_agreement'])} | {pct(m['top3_teacher_agreement'])} |"
        )
    final += [
        "",
        "The 132-state hash hold-out contains zero high-confidence Kernel-danger examples; danger calibration cannot be inferred from this split. Exact full-fixture danger checks are reported in `kernel_safety_report.json`, and fresh arenas remain decisive. One exact opening state has conflicting real-game outcomes; original outcomes are preserved in the dataset, while the deduplicated training corpus uses one search-enhanced record. Aggregating outcome targets for such collisions is an identified limitation for the next controlled experiment.",
    ]
    opening_summary = {}
    for phase, data in (("qualification", qualification), ("holdout", holdout)):
        counts = Counter(row["opening"] for row in data["results"])
        pairs = defaultdict(list)
        for row in data["results"]:
            pairs[row["seed"]].append(int(row["win"]))
        values = np.array([np.mean(v) for v in pairs.values()])
        rng = np.random.default_rng(20261023)
        bootstrap = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
        opening_summary[phase] = {
            "unique_openings": len(counts),
            "games": data["games"],
            "largest_opening_share": max(counts.values()) / data["games"],
            "paired_seed_bootstrap95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        }
    comparisons = {}
    initial = {name: json.loads((arena / f"{name}_initial.json").read_text()) for name in "ABC"}
    for lhs, rhs in (("B", "A"), ("C", "B")):
        tables = {
            name: {(r["seed"], r["side"]): int(r["win"]) for r in initial[name]["results"]}
            for name in (lhs, rhs)
        }
        seeds = sorted({k[0] for k in tables[lhs]})
        values = np.array(
            [
                np.mean([tables[lhs][seed, s] - tables[rhs][seed, s] for s in ("CYAN", "MAGENTA")])
                for seed in seeds
            ]
        )
        rng = np.random.default_rng(20261023)
        boot = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
        comparisons[lhs + " minus " + rhs] = {
            "paired_win_rate_difference": float(values.mean()),
            "paired_seed_bootstrap95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    (arena / "opening_and_controlled_comparisons.json").write_text(
        json.dumps(
            {
                "best_candidate_openings": opening_summary,
                "controlled_comparisons": comparisons,
            },
            indent=2,
        )
    )
    final += ["", "## Opening variance and controlled comparisons", ""]
    for phase, row in opening_summary.items():
        final.append(
            f"- {phase}: {row['unique_openings']}/{row['games']} distinct first-eight-action hashes, largest line {pct(row['largest_opening_share'])}, paired-seed bootstrap95 {interval(row['paired_seed_bootstrap95'])}."
        )
    for name, row in comparisons.items():
        lo, hi = row["paired_seed_bootstrap95"]
        final.append(
            f"- {name}, common first 200 games: {row['paired_win_rate_difference'] * 100:+.2f} percentage points; paired-seed bootstrap95 [{lo * 100:+.2f}, {hi * 100:+.2f}] points."
        )
    final += [
        "",
        "These intervals resample whole two-game seed pairs. They supplement the requested nominal Wilson intervals and do not establish superiority of an auxiliary task when the interval includes zero.",
    ]
    final_line = (
        ("UPLOAD " + decision["upload_filename"])
        if decision["promotable"]
        else "DO NOT UPLOAD â€” CURRENT CHAMPION REMAINS STRONGER"
    )
    total_games = (
        sum(r["qualification"]["games"] for r in results.values())
        + sum(r["games"] for row in matrix.values() for r in row.values())
        + holdout["games"]
    )
    final += [
        "",
        f"Completed {total_games:,} fresh strength-evaluation games, plus 16 training self-play games and the permanent 80-state tactical fixture suite.",
    ]
    final += ["", final_line]
    (ART / "final_candidate_report.md").write_text("\n".join(final) + "\n", encoding="utf-8")
    assert (
        hashlib.sha256((ART / "champion_before_replay_training.onnx").read_bytes()).hexdigest()
        == baseline["sha256"]
    )
    assert (
        hashlib.sha256((ART.parent / "model.onnx").read_bytes()).hexdigest() == baseline["sha256"]
    )
    (OUT / "completion.json").write_text(
        json.dumps(
            {
                "finished": True,
                "champion_unchanged": True,
                "decision": decision,
                "selected_validation": "ACCEPTED",
            },
            indent=2,
        )
    )
    print(final_line, flush=True)


if __name__ == "__main__":
    main()
