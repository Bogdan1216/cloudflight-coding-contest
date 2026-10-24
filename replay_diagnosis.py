"""Check the observed next-turn hypothesis and final loss-state budget curves."""

import json

from contest_runtime import configure_imports

configure_imports()

from colony_one.onnx_runner import OnnxEvaluator

from kernel_safety_oracle import Oracle, kernel
from replay_reanalysis import ART, OUT, best, complete, q, restore, search
from replay_reconstruct import IDS, parse

if __name__ == "__main__":
    ev = OnnxEvaluator(ART / "champion_before_replay_training.onnx")
    oracle = Oracle()
    hypothesis = []
    diagnosis = []
    for game in IDS:
        rows, info = parse(game)
        if info["winner"] != "MAGENTA":
            continue
        row = [r for r in rows if r["meta"]["side"] == "CYAN"][-1]
        m = row["meta"]
        e = restore(row["obs"], "CYAN", m["round"], m["actions_left"])
        child = e.clone()
        child.step(m["played_action"])
        assert child.current_team == "MAGENTA"
        labels = oracle.attack(child, "CYAN")
        witness = labels["capture_witness"]
        if witness:
            proof = child.clone()
            for action in witness:
                proof.step(action)
            assert proof.terminated and proof.winner == "MAGENTA" and kernel(proof, "CYAN") is None
        hypothesis.append(
            {
                "game_id": game,
                "last_cyan_ply": m["ply"],
                "labels": labels,
                "terminal": info["terminal"],
                "witness_engine_verified": bool(witness),
            }
        )
        defense = oracle.defense(e)
        curve = []
        for budget in (25, 50, 100, 200, 400, 800):
            root = search(e, ev, budget, 25200000 + game)
            action = best(root)
            c = e.clone()
            c.step(action)
            safety, _ = complete(c, ev, oracle, "CYAN", 25300000 + game)
            curve.append(
                {
                    "simulations": budget,
                    "selected": action,
                    "value": q(root),
                    "safe_defense": action in defense["safe_actions"],
                    "survives_next_opponent_turn": not safety["turn_terminal_loss"],
                    "visits": root.N[action],
                    "selected_visit_fraction": root.N[action] / sum(root.N.values()),
                }
            )
        diagnosis.append(
            {
                "game_id": game,
                "ply": m["ply"],
                "exact_defense": defense,
                "budget_curve": curve,
            }
        )
    report = json.loads((ART / "kernel_safety_report.json").read_text())
    report["observed_loss_hypothesis"] = hypothesis
    report["hypothesis_summary"] = {
        "losses": len(hypothesis),
        "next_turn_capture_proven": sum(
            r["labels"]["kernel_dead_within_opponent_turn"] for r in hypothesis
        ),
        "firewall_loss": sum(r["terminal"] == "firewall" for r in hypothesis),
        "bodyguard_break_then_kill_proven": sum(
            r["labels"]["kernel_bodyguard_break_then_dead"] for r in hypothesis
        ),
        "limitations": "Small selected corpus; witnesses prove capture existence, not the earliest global cause of defeat.",
    }
    (ART / "kernel_safety_report.json").write_text(json.dumps(report, indent=2))
    (OUT / "search_diagnosis.json").write_text(json.dumps(diagnosis, indent=2))
    print("COMPLETE exact hypothesis and budget curves", flush=True)
