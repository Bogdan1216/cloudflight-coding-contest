"""Replay teachers, exact bounded-turn safety and first-error diagnostics."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from contest_runtime import configure_imports

configure_imports()

from colony_one import constants, mcts
from colony_one.onnx_runner import OnnxEvaluator

from kernel_safety_oracle import Oracle, kernel, key
from replay_dataset import save_rows as save_rows
from replay_reconstruct import ART, IDS, OUT, parse, state_info
from train_data_league import restore


def q(root):
    return float(sum(root.W.values()) / max(1, sum(root.N.values())))


def search(e, ev, budget, seed):
    return mcts.run(
        e.board,
        e.current_team,
        e.actions_left,
        e.round_number,
        ev,
        mcts.MCTSConfig(simulations=budget),
        rng=np.random.default_rng(seed),
    )


def best(root):
    return int(max(root.N, key=root.N.get))


def probs(ev, e):
    logits, value = ev(e.observation()[None])
    mask = e.legal_mask()
    p = np.zeros(4096, np.float32)
    a = logits[0, mask].astype(float)
    a = np.exp(a - a.max())
    p[mask] = a / a.sum()
    return p, float(value[0])


def complete(e, ev, oracle, victim, seed):
    actions = []
    while not e.terminated and e.current_team == victim:
        root = search(e, ev, 400, seed + e.action)
        idx = best(root)
        actions.append(idx)
        e.step(idx)
    if e.terminated:
        return {
            "turn_terminal_loss": e.winner != victim,
            "kernel_dead_within_opponent_turn": kernel(e, victim) is None,
        }, actions
    return oracle.attack(e, victim), actions


def process_game(game):
    ev = OnnxEvaluator(ART / "champion_before_replay_training.onnx")
    oracle = Oracle()
    rows, info = parse(game)
    cyan = [i for i, r in enumerate(rows) if r["meta"]["side"] == "CYAN"]
    selected = set(cyan[-10:] if info["winner"] == "MAGENTA" else cyan[-6:])
    output = []
    critical = []
    counter = []
    regression = []
    firewall = []
    for i, r in enumerate(rows):
        meta = r["meta"]
        e = restore(r["obs"], meta["side"], meta["round"], meta["actions_left"])
        victim = "MAGENTA" if e.current_team == "CYAN" else "CYAN"
        labels = oracle.attack(e, victim)
        labels["victim"] = victim
        labels["kernel_unique_defense"] = None
        # All saved action targets are deep official visit distributions.
        root = search(e, ev, 400, 20000000 + game * 100 + i)
        pi = mcts.policy_target(root)
        idx = best(root)
        p, v = probs(ev, e)
        value = q(root)
        distance = min(
            (rr - e.round_number) * 2 + (1 if e.current_team == "MAGENTA" else 2)
            for rr in constants.SHRINK_ROUNDS
            if rr >= e.round_number
        )
        extra = {
            "oracle_opponent_kernel": labels,
            "teacher_action": idx,
            "teacher_value": value,
            "network_value": v,
            "teacher_simulations": 400,
            "turns_until_firewall": distance,
        }
        output.append(
            {
                "obs": r["obs"],
                "mask": r["mask"],
                "pi": pi,
                "z": meta["outcome"],
                "meta": meta,
                "extra": extra,
            }
        )
        if i in selected:
            played = meta["played_action"]
            rank = sorted(root.N, key=root.N.get, reverse=True)[:4]
            alternatives = list(dict.fromkeys([played, idx] + rank))
            compared = []
            for a in alternatives:
                child = e.clone()
                child.step(a)
                if child.terminated:
                    av = 1.0 if child.winner == e.current_team else -1.0
                    target = None
                else:
                    childroot = search(child, ev, 400, 20100000 + game * 100 + i)
                    av = q(childroot) * (1 if child.current_team == e.current_team else -1)
                    target = mcts.policy_target(childroot)
                safe, continuation = complete(
                    child.clone(), ev, oracle, e.current_team, 20200000 + game * 100 + i
                )
                forced = not oracle.safe_completion(child, e.current_team) if a == played else None
                compared.append(
                    {
                        "action": a,
                        "value": av,
                        "probability": float(p[a]),
                        "safety": safe,
                        "teacher_completion": continuation,
                        "all_own_completions_lose_next_turn": forced,
                    }
                )
                if target is not None:
                    counter.append(
                        {
                            "obs": child.observation(),
                            "mask": child.legal_mask(),
                            "pi": target,
                            "z": float(np.clip(0.5 * av + 0.5 * meta["outcome"], -1, 1))
                            * (1 if child.current_team == e.current_team else -1),
                            "meta": {
                                **state_info(child),
                                "game_id": game,
                                "key": key(child),
                            },
                            "extra": {
                                "parent_ply": meta["ply"],
                                "alternative": a,
                                "is_actual": a == played,
                                "safety": safe,
                                "search_value_parent_perspective": av,
                            },
                        }
                    )
            actual = next(x for x in compared if x["action"] == played)
            safer = [x for x in compared if not x["safety"]["turn_terminal_loss"]]
            better = max(safer or compared, key=lambda x: x["value"])
            delta = better["value"] - actual["value"]
            reason = []
            if actual["all_own_completions_lose_next_turn"] and safer:
                reason.append(
                    "played_action_loses_against_exact_next_turn_reply_and_safe_alternative_exists"
                )
            if delta >= 0.3:
                reason.append("deep_search_value_gap_at_least_0.3")
            record = {
                "game_id": game,
                "ply": meta["ply"],
                "key": meta["key"],
                "played_action": played,
                "best_action": idx,
                "best_safe_alternative": better["action"],
                "value_played": actual["value"],
                "value_best": better["value"],
                "delta": delta,
                "network_value": v,
                "search_value": value,
                "policy_played": float(p[played]),
                "policy_best": float(p[idx]),
                "kernel_safety_labels": actual["safety"],
                "reason": reason,
                "alternatives": compared,
                "teacher_simulations": 400,
                "outcome": meta["outcome"],
            }
            critical.append(record)
            regression.append(
                {
                    "game_id": game,
                    "ply": meta["ply"],
                    "key": meta["key"],
                    "kind": "loss" if info["winner"] == "MAGENTA" else "win",
                    "teacher_action": idx,
                }
            )
        if distance in (1, 2, 3):
            firewall.append(
                {
                    "game_id": game,
                    "ply": meta["ply"],
                    "key": meta["key"],
                    "turns_until_firewall": distance,
                    "kernel_on_next_ring": oracle.firewall(e, e.current_team),
                }
            )
        print("reanalysis", game, i + 1, "/", len(rows), flush=True)
    if info["winner"] == "MAGENTA":
        errors = [r for r in critical if r["reason"]]
        first = min(errors, key=lambda x: x["ply"]) if errors else None
        if first:
            r = rows[first["ply"] - 1]
            e = restore(
                r["obs"],
                r["meta"]["side"],
                r["meta"]["round"],
                r["meta"]["actions_left"],
            )
            # Full exact unique-defense analysis is restricted to critical
            # second-action states; other rows explicitly retain unknown.
            first["exact_defense"] = (
                oracle.defense(e)
                if e.actions_left == 1
                else {
                    "kernel_unique_defense": None,
                    "scope": "not_exhausted_first_action",
                }
            )
            # An independent higher-budget comparison for this critical state.
            deep = search(e, ev, 800, 20300000 + game)
            first["mcts800"] = {"best_action": best(deep), "value": q(deep)}
            for budget in (25, 50, 100, 200, 400, 800):
                root = search(e, ev, budget, 20400000 + game)
                action = best(root)
                child = e.clone()
                child.step(action)
                safety, _ = complete(child, ev, oracle, e.current_team, 20500000 + game)
                first.setdefault("search_diagnosis", []).append(
                    {
                        "simulations": budget,
                        "action": action,
                        "value": q(root),
                        "selected_probability": float(mcts.policy_target(root)[action]),
                        "continuation_survives": not safety["turn_terminal_loss"],
                    }
                )
            first["first_critical_error"] = True
    return {
        "game": info,
        "rows": output,
        "critical": critical,
        "counter": counter,
        "regression": regression,
        "firewall": firewall,
        "oracle_cache_states": len(oracle.cache),
        "oracle_transitions": oracle.transitions,
    }


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(process_game, IDS))
    rows = [r for x in results for r in x["rows"]]
    counter = [r for x in results for r in x["counter"]]
    save_rows(OUT / "teachers.npz", rows)
    save_rows(OUT / "counterfactuals.npz", counter)
    critical = [r for x in results for r in x["critical"]]
    first = [r for r in critical if r.get("first_critical_error")]
    (OUT / "critical_analysis.json").write_text(json.dumps(critical, indent=2))
    (OUT / "regression_states.json").write_text(
        json.dumps([r for x in results for r in x["regression"]], indent=2)
    )
    (ART / "firewall_report.json").write_text(
        json.dumps(
            {
                "curriculum_states": [r for x in results for r in x["firewall"]],
                "definition": "Turns until next firewall includes current turn. Ring danger is stationary projection, not proof of unavoidable death.",
            },
            indent=2,
        )
    )
    (ART / "kernel_safety_report.json").write_text(
        json.dumps(
            {
                "states": len(rows),
                "oracle_cached_states": sum(x["oracle_cache_states"] for x in results),
                "engine_transitions": sum(x["oracle_transitions"] for x in results),
                "immediate_opponent_kernel_capture": sum(
                    r["extra"]["oracle_opponent_kernel"]["kernel_dead_now"] for r in rows
                ),
                "opponent_kernel_capture_within_current_turn": sum(
                    r["extra"]["oracle_opponent_kernel"]["kernel_dead_within_opponent_turn"]
                    for r in rows
                ),
                "bodyguard_break_then_kill": sum(
                    r["extra"]["oracle_opponent_kernel"]["kernel_bodyguard_break_then_dead"]
                    for r in rows
                ),
                "first_critical_errors": first,
                "scope": "Attack labels refer to the nonmoving victim, with no skipped actions. For our turn, candidate completions and exact safe-completion predicates are evaluated separately. Unique defense is exact only where explicitly enumerated; null is unknown.",
            },
            indent=2,
        )
    )
    fields = [
        "game_id",
        "ply",
        "played_action",
        "best_action",
        "best_safe_alternative",
        "value_played",
        "value_best",
        "delta",
        "network_value",
        "search_value",
        "reason",
        "kernel_safety_labels",
        "key",
    ]
    with (ART / "critical_error_table.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in first:
            writer.writerow(
                {k: json.dumps(r[k]) if isinstance(r[k], (list, dict)) else r[k] for k in fields}
            )
    print(
        "COMPLETE teachers",
        len(rows),
        "counterfactuals",
        len(counter),
        "first errors",
        len(first),
        flush=True,
    )


if __name__ == "__main__":
    main()
