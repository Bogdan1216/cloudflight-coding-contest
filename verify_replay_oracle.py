"""Cross-check optimized oracle against plain exhaustive official env.step."""

import json

import numpy as np

from kernel_safety_oracle import Oracle, kernel
from replay_reanalysis import ART, OUT, restore


def brute(e, victim, attacker):
    if e.terminated:
        return e.winner != victim, kernel(e, victim) is None
    if e.current_team != attacker:
        return False, False
    loss = death = False
    for action in e.legal_actions():
        child = e.clone()
        child.step(action)
        terminal_loss, dataset = brute(child, victim, attacker)
        loss |= terminal_loss
        death |= dataset
        if loss and death:
            break
    return loss, death


if __name__ == "__main__":
    dataset = np.load(ART / "tournament_replay_dataset.npz")
    obs = dataset["observations"]
    meta = [json.loads(s) for s in dataset["metadata"]]
    oracle = Oracle()
    tests = []
    for i in (0, 10, 50, 100, 150, 180, 230, 250, 278):
        m = meta[i]
        e = restore(obs[i], m["side"], m["round"], m["actions_left"])
        victim = "MAGENTA" if e.current_team == "CYAN" else "CYAN"
        result = oracle.attack(e, victim)
        loss, death = brute(e, victim, e.current_team)
        assert loss == result["turn_terminal_loss"] and death == result["turn_kernel_death"], (
            i,
            result,
            loss,
            death,
        )
        if result["capture_witness"]:
            clone = e.clone()
            for a in result["capture_witness"]:
                clone.step(a)
            assert (
                clone.terminated
                and clone.winner == e.current_team
                and kernel(clone, victim) is None
            )
        tests.append({"row": i, "match": m["game_id"], "ply": m["ply"], "passed": True})
    (OUT / "oracle_verification.json").write_text(
        json.dumps(
            {
                "reference": "exhaustive clone + official env.step, no optimized capture probes",
                "tests": tests,
            },
            indent=2,
        )
    )
    print("PASS", len(tests), "oracle/reference comparisons", flush=True)
