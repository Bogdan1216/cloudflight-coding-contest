"""Measured summaries and hard-state selection; no training or rule implementation."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tournament_statistics import wilson_interval

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"


interval = wilson_interval


def summary(games):
    wins = sum(g["win"] for g in games)
    n = len(games)
    sides = {}
    for side in ("CYAN", "MAGENTA"):
        gs = [g for g in games if g["side"] == side]
        w = sum(g["win"] for g in gs)
        sides[side] = {
            "wins": w,
            "games": len(gs),
            "rate": w / len(gs),
            "wilson_95": interval(w, len(gs)),
        }
    pairs = defaultdict(dict)
    for g in games:
        pairs[(g["opponent"], g["seed"])][g["side"]] = g["win"]
    assert all(set(v) == {"CYAN", "MAGENTA"} for v in pairs.values())
    seed_scores = defaultdict(list)
    seed_gaps = defaultdict(list)
    for (opponent, seed), v in pairs.items():
        seed_scores[seed].append((v["CYAN"] + v["MAGENTA"]) / 2)
        seed_gaps[seed].append(int(v["CYAN"]) - int(v["MAGENTA"]))
    scores = np.array([np.mean(v) for v in seed_scores.values()])
    differences = np.array([np.mean(v) for v in seed_gaps.values()])
    rng = np.random.default_rng(12345)
    indices = rng.integers(len(scores), size=(5000, len(scores)))
    for side in ("CYAN", "MAGENTA"):
        per_seed = defaultdict(list)
        for g in games:
            if g["side"] == side:
                per_seed[g["seed"]].append(g["win"])
        values = np.array([np.mean(v) for v in per_seed.values()])
        sides[side]["seed_cluster_bootstrap_95"] = np.percentile(
            values[indices].mean(1), [2.5, 97.5]
        ).tolist()
    return {
        "wins": wins,
        "games": n,
        "rate": wins / n,
        "sides": sides,
        "paired_seed_count": len(seed_scores),
        "seed_opponent_pairs": len(pairs),
        "paired_bootstrap_95": np.percentile(scores[indices].mean(1), [2.5, 97.5]).tolist(),
        "cyan_minus_magenta_rate": float(differences.mean()),
        "side_gap_paired_bootstrap_95": np.percentile(
            differences[indices].mean(1), [2.5, 97.5]
        ).tolist(),
        "mean_actions": float(np.mean([g["game_length"] for g in games])),
        "action_range": [
            min(g["game_length"] for g in games),
            max(g["game_length"] for g in games),
        ],
        "unique_game_traces": len({g["trace_sha256"] for g in games}),
        "unique_openings": len({g["opening_sha256"] for g in games}),
        "terminal_conditions": dict(Counter(g["terminal_condition"] for g in games)),
    }


def stat_positions(entries):
    if not entries:
        return {}
    stats = [p["stats"] for g, p in entries]
    return {
        "decisions": len(entries),
        "mean_value": float(np.mean([s["value"] for s in stats])),
        "mean_normalized_entropy": float(np.mean([s["normalized_entropy"] for s in stats])),
        "high_entropy_decisions": sum(s["normalized_entropy"] >= 0.9 for s in stats),
        "raw_vs_visit_preference_disagreement_rate": float(
            np.mean([s["preference_disagreement"] for s in stats])
        ),
        "mean_policy_visit_tv": float(np.mean([s["policy_visit_tv"] for s in stats])),
        "strong_disagreement_decisions": sum(
            s["preference_disagreement"] and s["policy_visit_tv"] >= 0.5 for s in stats
        ),
        "mean_raw_top_visit_share": float(np.mean([s["raw_top_visit_share"] for s in stats])),
    }


def build(inv, metadata, games, positions, args, tests):
    tactical = (
        json.loads((ART / "tactical_checks.json").read_text())
        if (ART / "tactical_checks.json").exists()
        else None
    )
    by = defaultdict(list)
    for g in games:
        by[g["opponent"]].append(g)
    strength = {k: summary(v) for k, v in sorted(by.items())}
    losses = [g for g in games if not g["win"]]
    category_counts = Counter(c for g in losses for c in g["loss_categories"])
    by_game = defaultdict(list)
    for g, p in positions:
        by_game[(g["opponent"], g["seed"], g["side"])].append((g, p))
    for key in by_game:
        by_game[key].sort(key=lambda gp: gp[1]["ply"])
    last_losses = [rows[-1] for rows in by_game.values() if not rows[-1][0]["win"]]
    immediate = []
    missed_wins = []
    # Rules are delegated entirely to env.step, including turn-end/firewall resolution.
    import sys

    sys.path.insert(0, str(ROOT / "level-3"))
    from colony_one import ColonyOneEnv
    from colony_one.board import Board

    for g, p in last_losses:
        if g["terminal_condition"] == "kernel_capture" and 0 < g["game_length"] - p["ply"] <= 2:
            immediate.append((g, p))
        env = ColonyOneEnv()
        env.board = Board.from_observation(p["obs"], team=p["team"])
        env.current_team = p["team"]
        env.actions_left = p["actions_left"]
        env.round_number = p["round"]
        env.action = p["ply"]
        env.terminated = False
        env.winner = None
        wins = []
        for idx in env.legal_action_indices():
            child = env.clone()
            child.step(int(idx))
            if child.terminated and child.winner == p["team"]:
                wins.append(int(idx))
        if wins:
            missed_wins.append(
                {
                    "opponent": g["opponent"],
                    "seed": g["seed"],
                    "side": g["side"],
                    "ply": p["ply"],
                    "selected": p["stats"]["selected"],
                    "legal_immediate_wins": wins,
                }
            )
    calibration = []
    bins = [-1.000001, -0.6, -0.2, 0.2, 0.6, 1.000001]
    for lo, hi in zip(bins, bins[1:]):
        rows = [(g, p) for g, p in positions if lo <= p["stats"]["value"] < hi]
        if rows:
            calibration.append(
                {
                    "value_range": [max(-1, lo), min(1, hi)],
                    "decisions": len(rows),
                    "mean_predicted_win_proxy": float(
                        np.mean([(1 + p["stats"]["value"]) / 2 for g, p in rows])
                    ),
                    "observed_game_win_rate": float(np.mean([g["win"] for g, p in rows])),
                }
            )
    briers = [
        np.mean([(((1 + p["stats"]["value"]) / 2) - float(g["win"])) ** 2 for g, p in rows])
        for rows in by_game.values()
    ]
    key_games = defaultdict(set)
    by_state = defaultdict(list)
    for g, p in positions:
        by_state[p["key"]].append((g, p))
        if not g["win"]:
            key_games[p["key"]].add((g["opponent"], g["seed"], g["side"]))
    replay_keys = set()
    replay_coverage = {}
    for folder in ("level4", "level4_resnet"):
        path = ROOT / "level-3" / folder / "replay.npz"
        if path.exists():
            with np.load(path) as data:
                obs = data["observations"]
                keys = {hashlib.sha256(x.tobytes()).hexdigest() for x in obs}
                replay_keys |= keys
                # Board state coverage only: historical files do not store round separately.
                replay_coverage[folder] = {
                    "positions": len(obs),
                    "unique_observations": len(keys),
                    "cyan_fraction": float(np.mean(obs[:, 15, 0, 0] == 0)),
                    "locked_square_planes": dict(Counter(str(int(x.sum())) for x in obs[:, 12])),
                    "value_target_counts": dict(Counter(str(float(x)) for x in data["values"])),
                }
    candidates = []
    reason_counts = Counter()
    for key, rows in sorted(by_state.items()):
        reasons = set()
        loss_rows = [gp for gp in rows if not gp[0]["win"]]
        for g, p in rows:
            if not g["win"]:
                own = by_game[(g["opponent"], g["seed"], g["side"])]
                if p["ply"] >= own[max(0, len(own) - 3)][1]["ply"]:
                    reasons.add("last_three_champion_decisions_before_loss")
                if p["stats"]["value"] >= 0.7:
                    reasons.add("strong_positive_value_in_losing_game")
            if p["stats"]["normalized_entropy"] >= 0.9:
                reasons.add("high_normalized_policy_entropy")
            if p["stats"]["preference_disagreement"] and p["stats"]["policy_visit_tv"] >= 0.5:
                reasons.add("strong_raw_policy_vs_visits_disagreement")
        if len(key_games[key]) >= 3:
            reasons.add("reached_in_at_least_three_losing_games")
        if not reasons:
            continue
        # Prefer a loss occurrence, near termination, while retaining all provenance.
        g, p = max(loss_rows or rows, key=lambda gp: gp[1]["ply"])
        refs = [
            {
                "opponent": gg["opponent"],
                "seed": gg["seed"],
                "side": gg["side"],
                "ply": pp["ply"],
                "game_win": gg["win"],
                "value": pp["stats"]["value"],
            }
            for gg, pp in rows
        ]
        candidates.append((g, p, sorted(reasons), refs))
        reason_counts.update(reasons)
    observations = (
        np.stack([p["obs"] for g, p, r, refs in candidates])
        if candidates
        else np.empty((0, 16, 8, 8), np.float32)
    )
    masks = np.zeros((len(candidates), 4096), bool)
    policies = np.zeros((len(candidates), 4096), np.float32)
    for i, (g, p, r, refs) in enumerate(candidates):
        s = p["stats"]
        masks[i, s["legal_indices"]] = True
        visits = np.asarray(s["visits"], np.float32)
        policies[i, s["legal_indices"]] = visits / visits.sum()
    tactical_arrays = {}
    if (ART / "tactical_leaf_states.npz").exists():
        with np.load(ART / "tactical_leaf_states.npz") as leaves:
            tactical_arrays = {"exact_tactical_" + key: leaves[key] for key in leaves.files}
    np.savez_compressed(
        ART / "hard_states.npz",
        observations=observations,
        legal_masks=masks,
        mcts_policy=policies,
        outcome=np.array([1.0 if g["win"] else -1.0 for g, p, r, refs in candidates], np.float32),
        predicted_value=np.array([p["stats"]["value"] for g, p, r, refs in candidates], np.float32),
        round_number=np.array([p["round"] for g, p, r, refs in candidates], np.int16),
        actions_left=np.array([p["actions_left"] for g, p, r, refs in candidates], np.int8),
        seed=np.array([g["seed"] for g, p, r, refs in candidates], np.int64),
        side=np.array([g["side"] for g, p, r, refs in candidates]),
        selected_action=np.array(
            [p["stats"]["selected"] for g, p, r, refs in candidates], np.int32
        ),
        state_sha256=np.array([p["key"] for g, p, r, refs in candidates]),
        reasons=np.array([json.dumps(r) for g, p, r, refs in candidates]),
        occurrences=np.array([json.dumps(refs) for g, p, r, refs in candidates]),
        empirical_game_win_rate=np.array(
            [np.mean([ref["game_win"] for ref in refs]) for g, p, r, refs in candidates],
            np.float32,
        ),
        occurrence_count=np.array([len(refs) for g, p, r, refs in candidates], np.int32),
        **tactical_arrays,
    )
    hard_obs_keys = {hashlib.sha256(x.tobytes()).hexdigest() for x in observations}
    coverage = len(hard_obs_keys & replay_keys) / len(hard_obs_keys) if hard_obs_keys else None
    near_loss_optimistic = [(g, p) for g, p in immediate if p["stats"]["value"] >= 0.7]
    loss_material_leads = []
    weights = np.array([15, 45, 25, 30, 50, 0], np.float32)
    for g, p in immediate:
        b = p["obs"]
        lead = float(((b[:6].sum((1, 2)) - b[6:12].sum((1, 2))) * weights).sum())
        if lead > 0:
            loss_material_leads.append(
                {
                    "opponent": g["opponent"],
                    "seed": g["seed"],
                    "side": g["side"],
                    "ply": p["ply"],
                    "material_lead": lead,
                    "value": p["stats"]["value"],
                    "root_value": p["stats"]["root_value"],
                }
            )
    diagnostics = {
        "losses": len(losses),
        "category_counts": dict(category_counts),
        "category_note": "Overlapping observations, not causal attribution. Material uses supplied GreedyAgent weights, excluding Kernel.",
        "terminal_loss_counts": dict(Counter(g["terminal_condition"] for g in losses)),
        "loss_round_histogram": dict(Counter(str(g["terminal_action_round"]) for g in losses)),
        "losses_with_capture_in_next_opponent_turn": len(immediate),
        "such_losses_with_last_value_at_least_0_7": len(near_loss_optimistic),
        "such_losses_with_material_lead": len(loss_material_leads),
        "material_lead_capture_examples": loss_material_leads[:12],
        "last_decision_immediate_winning_actions_missed": missed_wins,
        "all_decisions": stat_positions(positions),
        "losing_game_decisions": stat_positions([(g, p) for g, p in positions if not g["win"]]),
        "winning_game_decisions": stat_positions([(g, p) for g, p in positions if g["win"]]),
        "last_losing_decisions": stat_positions(last_losses),
        "mean_game_weighted_brier_win_proxy": float(np.mean(briers)),
        "calibration_bins": calibration,
        "value_interpretation": "(value+1)/2 is a win-probability proxy. Rollout outcomes depend on both policies and later errors; they do not prove minimax state values. Decisions within a game are correlated.",
        "loss_records": "artifacts/games.jsonl; every loss includes full value/entropy/root trajectories, Kernel/guard history, material, terminal branch and last 8 actions",
    }
    evidence = []
    if tactical:
        evidence.append(
            {
                "topic": "exact_tactical_value_errors_and_search_coverage",
                "conclusion": "The clearest actionable signal is tactical value accuracy interacting with the published finite-search/redirect blind spot; not demonstrated lack of network capacity.",
                "measurements": {
                    k: v for k, v in tactical.items() if k not in ("states", "examples")
                },
                "limitation": "This is an audit of observed losing lines, not a controlled intervention proving a unique causal bottleneck.",
            }
        )
    evidence.append(
        {
            "topic": "architecture_capacity",
            "conclusion": "Not established as the bottleneck.",
            "evidence": "Compact evaluator has fixed material, centrality and capture priors; residual CNN does not. Initialization, optimizer, search budget and training distribution also differ. Existing comparisons do not isolate capacity.",
        }
    )
    evidence.append(
        {
            "topic": "value_and_tactical_judgment",
            "conclusion": "Audit last-decision tactical value errors before changing capacity.",
            "measurements": {
                "imminent_capture_losses": len(immediate),
                "optimistic_last_values": len(near_loss_optimistic),
                "positive_material_lead_before_capture": len(loss_material_leads),
            },
            "limitation": "Observed lines prove an available capturing reply, not that every alternative loses or that a loss was forced.",
        }
    )
    evidence.append(
        {
            "topic": "policy_search",
            "conclusion": "Use saved raw priors versus visit distributions to target disagreements, without assuming disagreement means policy failure.",
            "measurements": diagnostics["last_losing_decisions"],
            "limitation": "PUCT is expected to improve raw policy; differences can be beneficial, especially during opening sampling.",
        }
    )
    evidence.append(
        {
            "topic": "exploration_and_data",
            "conclusion": "Current training evidence is narrow; prioritize loss-state coverage and a varied opponent league.",
            "measurements": {
                "historical_replay": replay_coverage,
                "hard_observation_exact_replay_overlap": coverage,
            },
            "limitation": "Exact-state non-overlap is not proof of poor generalization. Historical replay lacks explicit round metadata.",
        }
    )
    changes = [
        {
            "change": "Keep champion_v0 and this fixed benchmark as promotion baseline.",
            "basis": "Immutable artifact, independent paired RNG streams, SHA-deduplicated opponents, pair-level confidence intervals.",
        },
        {
            "change": "Inspect/relabel the saved imminent-Kernel-loss and optimistic hard states using deeper official-engine analysis before any training.",
            "basis": f"{len(immediate)} imminent capture losses; {len(near_loss_optimistic)} had last raw value >= 0.7.",
        },
        {
            "change": "Retain fixed priors/warm-start control when evaluating architecture changes.",
            "basis": "Previous compact-vs-CNN experiments conflate architecture with priors and initialization.",
        },
        {
            "change": "Expand future data/opponent coverage using the hard-state dataset, with explicit round/side/actions_left metadata.",
            "basis": f"{len(candidates)} hard states; exact observation overlap with old replay is {coverage:.1%}.",
        },
        {
            "change": "Measure candidate promotions on fresh paired seeds; report sides separately and keep search settings fixed.",
            "basis": "Prior self-match role swaps reused identical RNG streams and necessarily repeated each actual game.",
        },
    ]
    if tactical:
        changes.insert(
            1,
            {
                "change": "Before future training, use official-engine terminal checks to label the exact winning leaf states, especially post-bodyguard-redirect and two-action threats; then evaluate a controlled compact-value update with unchanged priors and architecture.",
                "basis": f"{tactical['attacker_value_negative_despite_legal_immediate_win']} observed immediate-win leaf checks had negative attacker value; redirect continuations are not retained by the official search.",
            },
        )
    changes.insert(
        1,
        {
            "change": "Use the calibrated historical CNNs as adversarial opponents and stratify promotions by side; do not rely on GreedyAgent or Level 3 alone.",
            "basis": "This benchmark includes calibrated-model matchups where champion point scores are below 50%, despite strong greedy/Level 3 results; intervals and per-side records are retained.",
        },
    )
    # Clear examples, with full details in JSONL and reusable arrays in NPZ.
    examples = []
    for g, p in sorted(near_loss_optimistic, key=lambda gp: -gp[1]["stats"]["value"])[:8]:
        examples.append(
            {
                "opponent": g["opponent"],
                "seed": g["seed"],
                "side": g["side"],
                "ply": p["ply"],
                "round": p["round"],
                "value": p["stats"]["value"],
                "root_value": p["stats"]["root_value"],
                "selected": p["stats"]["selected"],
                "remaining_actions_until_capture": g["game_length"] - p["ply"],
                "last_8_actions": g["last_8_actions"],
            }
        )
    report = {
        "champion": metadata,
        "benchmark": json.loads((ART / "benchmark_config.json").read_text()),
        "functional_duplicate_exclusions": inv.get("functional_aliases", []),
        "exact_tactical_checks": tactical,
        "instrumentation_tests": tests,
        "games": len(games),
        "opponents": strength,
        "historical_pool_excluding_self": summary([g for g in games if g["opponent"] != "self"]),
        "diagnostics": diagnostics,
        "hard_states": {
            "path": "artifacts/hard_states.npz",
            "unique_states": len(candidates),
            "reason_counts": dict(reason_counts),
            "repeated_losing_state_count": sum(len(gs) >= 3 for gs in key_games.values()),
            "exact_observation_replay_overlap_fraction": coverage,
            "historical_replay_coverage": replay_coverage,
            "additional_exact_tactical_states": tactical.get("unique_proven_winning_leaf_states", 0)
            if tactical
            else 0,
            "schema": "observation float32 canonical; legal_masks bool; mcts_policy float32; outcome representative side-to-move result; round/actions_left/side explicit; occurrences contains all sampled outcomes/provenance, including conflicting outcomes.",
        },
        "examples": examples,
        "bottleneck_assessment": evidence,
        "evidence_supported_next_steps": changes,
        "limitations": [
            "No live opponent models or live rating data are available; rank or tournament-wide strength cannot be inferred.",
            "Historical models are a correlated, selection-biased opponent pool, not the tournament field.",
            "40 seeds per opponent: report paired confidence intervals and side uncertainty, not exact latent win probabilities.",
            "Root W/N is an empirical search estimate. Node.leaf_value is not the root network value for normal expanded nodes.",
            "Categories are observational flags; bodyguard sacrifices may be optimal, not protection bugs.",
            "Parallelism is across independent games; each model/search remains CPU-only with one ORT thread. Match wall times under contention are not server resource benchmarks.",
            "No training, export, architecture modification, model replacement, or engine/search source change was performed.",
        ],
        "files": {
            "games": "artifacts/games.jsonl",
            "inventory": "artifacts/repository_inventory.json",
            "hard_states": "artifacts/hard_states.npz",
        },
    }
    (ART / "audit_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    lines = [
        "# Level 4 champion audit",
        "",
        "Audit only: no training, export, architecture change, or submission modification.",
        "",
        f"- Immutable champion: `artifacts/champion_v0.onnx`; SHA256 `{metadata['sha256']}`.",
        f"- Size: {metadata['bytes']:,} bytes; trainable parameters: {metadata['parameter_count']:,}; official validator: **{metadata['validator']}**.",
        "- CPU median latency (batch 1 / 8 / 16): "
        + " / ".join(f"{t['median_ms']:.3f} ms" for t in metadata["latency"])
        + ".",
        f"- {len(games)} primary games; {len(strength)} distinct opponent/configurations; {args.pairs} paired seeds each.",
        "- The raw run completed 1,120 games. An additional 80-game initial-Level-4 control was discovered to be functionally identical to Level 3 (identical base weights, zero added output heads, exact policy/value agreement). It is excluded from primary statistics and future benchmark scheduling; raw records remain in games_all_completed.jsonl.",
        "- Official engine and MCTSConfig(simulations=100), all other settings unchanged. Independent player-role RNG streams are swapped with colours.",
        "- Strength below is measured against local checkpoints, not a live tournament rating.",
        "",
        "| Opponent | Overall | Paired 95% CI | CYAN | MAGENTA | Unique traces |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in strength.items():
        lo, hi = s["paired_bootstrap_95"]
        c = s["sides"]["CYAN"]
        m = s["sides"]["MAGENTA"]
        lines.append(
            f"| {name} | {s['wins']}/{s['games']} ({s['rate']:.1%}) | {lo:.1%}–{hi:.1%} | {c['wins']}/{c['games']} | {m['wins']}/{m['games']} | {s['unique_game_traces']} |"
        )
    lines += [
        "",
        "## Concrete loss evidence",
        "",
        f"{len(losses)} losses across the full local suite (including self-play); categories overlap.",
        "",
    ]
    lines += [f"- {k}: **{v}**." for k, v in category_counts.most_common()]
    lines += [
        "",
        f"- {len(immediate)} losses ended in a Kernel capture within the next opponent turn after the last champion decision.",
        f"- {len(near_loss_optimistic)} of these had last raw value >= 0.7; {len(loss_material_leads)} had a positive non-Kernel material lead.",
        f"- Missed immediate winning actions at the last champion decision: {len(missed_wins)} (enumerated with engine step).",
        "- Terminal reasons are read from the engine execution branch. Bodyguard flags record actual redirects, not inferred causal failures.",
        "- Every loss has seed, side, length, round/stage, terminal material, Kernel/guard history, last 8 actions, value/entropy trajectories and root priors/visits/Q in `games.jsonl`.",
        "",
        "## Hard states",
        "",
        f"`hard_states.npz` contains **{len(candidates)} deduplicated states**; reasons and all game provenance are embedded as non-pickled Unicode JSON arrays.",
        f"Exact observation overlap with historical replay: **{coverage:.1%}**; this is a coverage measure, not a generalization test.",
        "Full round metadata is stored because urgency alone aliases rounds. Repeated states with different outcomes retain every outcome in `occurrences`.",
        "",
        "## Diagnosis and supported improvements",
        "",
        "A capacity bottleneck is **not established**. The compact model has fixed priors and a warm start; the failed CNN does not. Previous results cannot isolate architecture.",
        "The champion is not uniformly dominant over historical CNNs: several calibrated variants have better point scores on these seeds. Their intervals are wide, so this does not establish a globally stronger replacement or a live rank.",
        f"Historical-pool score excluding self (descriptive fixed mix only): {report['historical_pool_excluding_self']['wins']}/{report['historical_pool_excluding_self']['games']}; CYAN {report['historical_pool_excluding_self']['sides']['CYAN']['rate']:.1%}, MAGENTA {report['historical_pool_excluding_self']['sides']['MAGENTA']['rate']:.1%}. The paired side-gap interval is {report['historical_pool_excluding_self']['side_gap_paired_bootstrap_95']}; it includes zero.",
        "Value/search and data coverage warrant controlled follow-up using the measured tactical loss and disagreement states. The audit does not establish a single causal bottleneck or justify replacing the champion.",
        "",
    ]
    lines += [f"{i + 1}. {c['change']} Evidence: {c['basis']}" for i, c in enumerate(changes)]
    lines += [
        "",
        "## Audit findings in the old pipeline",
        "",
        "- Both teams used default_rng(seed). In self-matches swapping labels repeated the same actual game, forcing exactly 50%; this was not an independent self-strength test.",
        "- The compact evaluator adds fixed material/centrality values and capture/movement priors; the residual model learned from scratch. Model size was not the only variable.",
        "- Compact value residual is tanh-limited, but its explicit material term can saturate the output. Measured tactical examples, rather than the formula alone, must guide changes.",
        "- Training used a minimum sampling temperature 0.25 beyond referee warmup; evaluation correctly used the referee schedule. This distribution difference is intentional but must be tracked.",
        "- Existing replay stores observations/outcomes but no explicit round number; urgency is not a unique round identifier.",
        "- The official validator certifies its own contract and 60-simulation resource match, not live Level 4 strength.",
        "",
        "## Limits",
        "",
    ]
    lines += ["- " + s for s in report["limitations"]]
    if tactical:
        lines += [
            "",
            "## Exact tactical checks and the referee-search blind spot",
            "",
            f"- In {tactical['proven_immediate_winning_leaf_states']} sampled terminal-attack positions, the actual winning action was verified by engine step.",
            f"- The champion evaluator gave the attacker a **negative value in {tactical['attacker_value_negative_despite_legal_immediate_win']} cases**, including **{tactical['attacker_value_at_most_minus_0_7']} at or below -0.7**, despite a legal immediate win. These are exact tactical value errors, not merely eventual-outcome calibration errors.",
            "- In the official MCTS, a bodyguard redirect uses `_child(cache=False)`. That continuation is discarded after its leaf evaluation, so revisiting the edge cannot deepen the same continuation. The model must recognize these leaf tactics; increasing model size or merely repeating that redirect search does not by itself fix it.",
            f"- {tactical['winning_reply_preceded_by_bodyguard_redirect']} sampled winning attacks followed a bodyguard redirect; {tactical['negative_value_after_bodyguard_redirect']} such post-redirect leaves were incorrectly assigned negative attacker value.",
            "- Other traced two-action threats were visited only once and left at an incorrect negative attacker value. That supports a combined tactical-value and finite-search-coverage diagnosis. It does not prove that policy alone or capacity is the cause.",
            f"- The hard-state NPZ additionally stores {tactical['unique_proven_winning_leaf_states']} exact winning leaf states under `exact_tactical_*` arrays, with engine-verified value +1, legal masks, winning action and explicit timing/side metadata.",
            "- Representative tree-edge traces and all exact tactical checks are in `tactical_checks.json`. No search code was changed.",
        ]
        for x in tactical["examples"][:3]:
            lines.append(
                f"- Example: {x['opponent']}, seed {x['seed']}, champion {x['champion_side']}, ply {x['ply']}, move {x['last_champion_move']}: raw {x['champion_last_value']:.3f}, root {x['champion_last_root_value']:.3f}; "
                + " then ".join(a["move"] for a in x["winning_line"])
                + "."
            )
    lines += [
        "",
        "Reproduce: `.venv/Scripts/python.exe audit_level4.py --pairs 40 --workers 4 --seed 3100000`.",
        "Use `--resume` to reuse matching completed game cache entries. Use `--report-only` to rebuild reports from the verified engine/scene/configuration cache without new benchmark games. The immutable baseline is never overwritten.",
        "",
    ]
    (ART / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")
