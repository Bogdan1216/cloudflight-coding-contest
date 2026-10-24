"""Permanent real-replay fixtures, with bounded-turn safety and teacher agreement."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from contest_runtime import configure_imports

configure_imports()

from colony_one import mcts
from colony_one.onnx_runner import OnnxEvaluator

from kernel_safety_oracle import Oracle, kernel
from replay_reanalysis import ART, OUT, probs, q, restore
from replay_teachers import load


def evaluate(name):
    path = ART / (
        "champion_before_replay_training.onnx" if name == "champion" else f"candidate_{name}.onnx"
    )
    ev = OnnxEvaluator(path)
    oracle = Oracle()
    d = np.load(ART / "tournament_replay_dataset.npz")
    observations = d["observations"]
    actual = {
        json.loads(s)["key"]: (observations[i], json.loads(s)) for i, s in enumerate(d["metadata"])
    }
    fixed = json.loads((OUT / "regression_states.json").read_text())
    teachers = {r["meta"]["key"]: r for r in load(OUT / "teachers.npz")}
    # Corrected teacher keys are canonical after deduplication in training.
    corrected = {r["meta"]["key"]: r for r in load(OUT / "final_teachers.npz")}
    rows = []
    for fixture in fixed:
        obs, meta = actual[fixture["key"]]
        e = restore(obs, meta["side"], meta["round"], meta["actions_left"])
        side = e.current_team
        p, v = probs(ev, e)
        rng = np.random.default_rng(24000000 + meta["game_id"] * 100 + meta["ply"])
        root = mcts.run(
            e.board,
            side,
            e.actions_left,
            e.round_number,
            ev,
            mcts.MCTSConfig(simulations=100),
            rng=rng,
        )
        selected = int(mcts.select_action_index(root, mcts.warmup_temperature(e.action), rng))
        child = e.clone()
        child.step(selected)
        continuation = [selected]
        while not child.terminated and child.current_team == side:
            idx = mcts.search_action(
                child.board,
                side,
                child.actions_left,
                child.round_number,
                ev,
                mcts.MCTSConfig(simulations=100),
                rng=rng,
            )
            continuation.append(
                int(
                    __import__("colony_one.encoding", fromlist=["action_index"]).action_index(
                        idx, side
                    )
                )
            )
            child.step(idx)
        if child.terminated:
            safe = child.winner == side
            death = kernel(child, side) is None
        else:
            labels = oracle.attack(child, side)
            safe = not labels["turn_terminal_loss"]
            death = labels["turn_kernel_death"]
        teacher = corrected[fixture["key"]]
        original = teachers[fixture["key"]]
        top3 = np.argsort(teacher["pi"])[-3:].tolist()
        enemy = "MAGENTA" if side == "CYAN" else "CYAN"
        exact_win = oracle.attack(e, enemy)["turn_terminal_loss"]
        # Positive fixtures with a provable own-turn win require that win.
        # Other positive fixtures use safe continuation AND teacher top-three
        # agreement, explicitly a regression proxy rather than a win proof.
        positive = (
            (child.terminated and child.winner == side)
            if exact_win
            else (safe and selected in top3)
        )
        avoidable = not teacher["extra"]["own_kernel_forced_loss_next_turn"]
        rows.append(
            {
                **fixture,
                "raw_top_k": [
                    {"action": int(i), "probability": float(p[i])} for i in np.argsort(p)[-5:][::-1]
                ],
                "network_value": v,
                "mcts100_action": selected,
                "mcts100_value": q(root),
                "mcts400_original_teacher": int(np.argmax(original["pi"])),
                "mcts400_corrected_teacher": int(np.argmax(teacher["pi"])),
                "deep_search_value": teacher["extra"]["corrected_teacher_value"],
                "selected_continuation": continuation,
                "survives_next_opponent_turn": safe,
                "kernel_death_possible": death,
                "defendable_state": avoidable,
                "proven_own_turn_win_available": exact_win,
                "positive_tactic_retained": bool(positive),
            }
        )
    losses = [r for r in rows if r["kind"] == "loss" and r["defendable_state"]]
    wins = [r for r in rows if r["kind"] == "win"]
    fwlabels = json.loads((OUT / "firewall_defenses.json").read_text())
    # Firewall score is exact safe-completion policy mass, restricted to
    # critical pre-shrink real states (no hand-written inward-move rule).
    firewall = []
    for key, defense in fwlabels.items():
        obs, meta = actual[key]
        e = restore(obs, meta["side"], meta["round"], meta["actions_left"])
        p, v = probs(ev, e)
        mass = float(p[defense["safe_actions"]].sum())
        firewall.append(
            {
                "key": key,
                "game_id": meta["game_id"],
                "ply": meta["ply"],
                "safe_probability_mass": mass,
                "strong_safe_mass": mass >= 0.5,
                "defendable": bool(defense["safe_actions"]),
            }
        )
    scoredfw = [r for r in firewall if r["defendable"]]
    summary = {
        "loss_survival": sum(r["survives_next_opponent_turn"] for r in losses) / len(losses)
        if losses
        else None,
        "loss_fixable_n": len(losses),
        "winning_retention": sum(r["positive_tactic_retained"] for r in wins) / len(wins),
        "winning_n": len(wins),
        "firewall_survival_accuracy": sum(r["strong_safe_mass"] for r in scoredfw) / len(scoredfw)
        if scoredfw
        else None,
        "firewall_fixable_n": len(scoredfw),
        "kernel_safety_test": sum(r["survives_next_opponent_turn"] for r in rows) / len(rows),
    }
    (OUT / f"regression_{name}.json").write_text(
        json.dumps(
            {"model": name, "summary": summary, "states": rows, "firewall": firewall},
            indent=2,
        )
    )
    print("regression", name, summary, flush=True)
    return name, summary


if __name__ == "__main__":
    d = np.load(ART / "tournament_replay_dataset.npz")
    observations = d["observations"]
    actual = {
        json.loads(s)["key"]: (observations[i], json.loads(s)) for i, s in enumerate(d["metadata"])
    }
    fw = json.loads((ART / "firewall_report.json").read_text())["curriculum_states"]
    keys = {r["key"] for r in fw if r["kernel_on_next_ring"]}
    oracle = Oracle()
    labels = {}
    for key in sorted(keys):
        obs, m = actual[key]
        e = restore(obs, m["side"], m["round"], m["actions_left"])
        labels[key] = oracle.defense(e)
    (OUT / "firewall_defenses.json").write_text(json.dumps(labels, indent=2))
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = dict(pool.map(evaluate, ["champion", "A", "B", "C"]))
    baseline = json.loads((OUT / "regression_champion.json").read_text())
    combined = {}
    for name in ["champion", "A", "B", "C"]:
        result = json.loads((OUT / f"regression_{name}.json").read_text())
        base = {r["key"]: r for r in baseline["states"]}
        failures = [
            r
            for r in result["states"]
            if r["kind"] == "loss"
            and r["defendable_state"]
            and not base[r["key"]]["survives_next_opponent_turn"]
        ]
        retained = [
            r
            for r in result["states"]
            if r["kind"] == "win" and base[r["key"]]["positive_tactic_retained"]
        ]
        result["known_losing_states_fixed"] = {
            "fixed": sum(r["survives_next_opponent_turn"] for r in failures),
            "total": len(failures),
        }
        result["known_winning_states_retained"] = {
            "retained": sum(r["positive_tactic_retained"] for r in retained),
            "total": len(retained),
        }
        result["score_definition"] = (
            "Loss: exact no terminal loss in opponent reply after MCTS100 own completion, restricted to defendable fixtures. Win: exact own-turn victory when provable; otherwise safe teacher-top3 regression proxy. Firewall: >=0.5 raw legal policy mass on exact safe-completion actions."
        )
        combined[name] = result
    (ART / "tactical_regression.json").write_text(json.dumps(combined, indent=2))
    print("COMPLETE tactical suite", flush=True)
