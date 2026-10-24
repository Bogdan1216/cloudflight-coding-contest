"""Post-audit tactical verification using only the supplied engine/search."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
from contest_runtime import configure_imports

configure_imports()

from colony_one import ColonyOneEnv, mcts
from colony_one.onnx_runner import OnnxEvaluator

from audit_level4 import ART, CONFIG, assert_baseline, seeds


def restore_before(game, ply):
    env = ColonyOneEnv(seed=game["seed"])
    for event in game["actions"]:
        if event["ply"] >= ply:
            break
        env.step(event["index"])
    return env


def main():
    assert_baseline()
    e = OnnxEvaluator(ART / "champion_v0.onnx")
    rows = []
    examples = []
    leaf_states = {}
    games = [json.loads(line) for line in (ART / "games.jsonl").open(encoding="utf-8")]
    games.sort(key=lambda g: -g["trajectory"][-1]["value"])
    for g in games:
        if g["win"] or g["terminal_condition"] != "kernel_capture":
            continue
        if g["opponent"] == "level4__champion_before_0":
            continue  # zero-residual duplicate of Level 3
        last = g["trajectory"][-1]
        terminal = g["actions"][-1]
        # Direct engine proof: the attacker's last position has a winning action now.
        leaf = restore_before(g, terminal["ply"])
        logits, value = e(leaf.observation()[None])
        value = float(value[0])
        clone = leaf.clone()
        clone.step(terminal["index"])
        assert clone.terminated and clone.winner == leaf.current_team
        previous = g["actions"][-2] if len(g["actions"]) >= 2 else None
        redirect = bool(
            previous and previous["bodyguard_redirect"] and previous["team"] == terminal["team"]
        )
        record = {
            "opponent": g["opponent"],
            "seed": g["seed"],
            "champion_side": g["side"],
            "attacker_side": leaf.current_team,
            "attacker_actions_left": leaf.actions_left,
            "leaf_value_for_attacker": value,
            "known_winning_action": terminal["index"],
            "known_winning_notation": terminal["notation"],
            "preceded_by_bodyguard_redirect": redirect,
            "champion_last_value": last["value"],
            "champion_last_root_value": last["root_value"],
        }
        rows.append(record)
        obs = leaf.observation()
        key = (
            __import__("hashlib")
            .sha256(
                obs.tobytes()
                + f"{leaf.current_team}:{leaf.round_number}:{leaf.actions_left}".encode()
            )
            .hexdigest()
        )
        if key not in leaf_states:
            leaf_states[key] = {
                "obs": obs,
                "mask": leaf.legal_mask(),
                "value": value,
                "round": leaf.round_number,
                "actions_left": leaf.actions_left,
                "side": leaf.current_team,
                "winning_action": terminal["index"],
                "refs": [],
            }
        leaf_states[key]["refs"].append(record)
        if len(examples) < 8 and last["value"] >= 0.7 and last["ply"] > 8:
            env = restore_before(g, last["ply"])
            root = mcts.run(
                env.board,
                env.current_team,
                env.actions_left,
                env.round_number,
                e,
                CONFIG,
                rng=seeds(g["seed"], 0),
            )
            assert (
                root.N[last["selected"]]
                == last["visits"][last["legal_indices"].index(last["selected"])]
            )
            child = root.children.get(last["selected"])
            reply = next(a for a in g["actions"] if a["ply"] == last["ply"] + 1)
            selected_child_stats = None
            if child is not None and reply["index"] in child.P:
                selected_child_stats = {
                    "reply_index": reply["index"],
                    "reply_notation": reply["notation"],
                    "prior": child.P[reply["index"]],
                    "visits": child.N[reply["index"]],
                    "q_for_attacker": child.W[reply["index"]] / child.N[reply["index"]]
                    if child.N[reply["index"]]
                    else None,
                    "reply_child_cached": reply["index"] in child.children,
                    "reply_is_bodyguard_redirect": reply["bodyguard_redirect"],
                }
            examples.append(
                {
                    **record,
                    "ply": last["ply"],
                    "last_champion_move": next(
                        a["notation"] for a in g["actions"] if a["ply"] == last["ply"]
                    ),
                    "winning_line": [
                        {
                            "ply": a["ply"],
                            "team": a["team"],
                            "move": a["notation"],
                            "bodyguard_redirect": a["bodyguard_redirect"],
                            "captured": a["captured"],
                        }
                        for a in g["actions"]
                        if a["ply"] > last["ply"]
                    ],
                    "selected_child_response": selected_child_stats,
                }
            )
    report = {
        "proven_immediate_winning_leaf_states": len(rows),
        "unique_proven_winning_leaf_states": len(leaf_states),
        "unique_winning_leaf_states_with_negative_value": sum(
            s["value"] < 0 for s in leaf_states.values()
        ),
        "unique_winning_leaf_states_with_value_at_most_minus_0_7": sum(
            s["value"] <= -0.7 for s in leaf_states.values()
        ),
        "attacker_value_negative_despite_legal_immediate_win": sum(
            r["leaf_value_for_attacker"] < 0 for r in rows
        ),
        "attacker_value_at_most_minus_0_7": sum(r["leaf_value_for_attacker"] <= -0.7 for r in rows),
        "winning_reply_preceded_by_bodyguard_redirect": sum(
            r["preceded_by_bodyguard_redirect"] for r in rows
        ),
        "negative_value_after_bodyguard_redirect": sum(
            r["preceded_by_bodyguard_redirect"] and r["leaf_value_for_attacker"] < 0 for r in rows
        ),
        "examples": examples,
        "states": rows,
        "search_source_finding": "Official _descend calls _child(cache=False) after a bodyguard redirect. The resulting leaf is evaluated but not retained; repeated visits recreate it, so this particular redirect continuation cannot be deepened at that edge. We do not modify server search.",
        "interpretation": "Winning actions are verified by env.step, so these are exact tactical value checks, unlike statistical calibration against eventual game outcomes. Only sampled actual reply lines are analyzed; no claim that the original position was forced loss.",
    }
    (ART / "tactical_checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    states = list(leaf_states.values())
    np.savez_compressed(
        ART / "tactical_leaf_states.npz",
        observations=np.stack([s["obs"] for s in states]),
        legal_masks=np.stack([s["mask"] for s in states]),
        exact_value=np.ones(len(states), np.float32),
        predicted_value=np.array([s["value"] for s in states], np.float32),
        round_number=np.array([s["round"] for s in states], np.int16),
        actions_left=np.array([s["actions_left"] for s in states], np.int8),
        side=np.array([s["side"] for s in states]),
        winning_action=np.array([s["winning_action"] for s in states], np.int32),
        occurrences=np.array([json.dumps(s["refs"]) for s in states]),
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("states", "examples")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
