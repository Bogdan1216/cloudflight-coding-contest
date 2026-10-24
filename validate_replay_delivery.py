"""Verify delivered replay/training/arena artifacts and immutable bytes."""

import hashlib
import json
from collections import Counter

import numpy as np

from replay_reanalysis import ART, OUT, restore

if __name__ == "__main__":
    required = [
        "tournament_replay_dataset.npz",
        "tournament_replay_analysis.md",
        "critical_error_table.csv",
        "tactical_regression.json",
        "kernel_safety_report.json",
        "firewall_report.json",
        "candidate_A.onnx",
        "candidate_B.onnx",
        "candidate_C.onnx",
        "arena_payoff_matrix.csv",
        "final_candidate_report.md",
    ]
    assert all((ART / f).is_file() for f in required)
    expected = "d8e41cf7bfe16dc1b9565a9ba50b3853bd9f3992eb9c2d1eff7bd367bc403817"
    for f in (
        ART / "champion_v0.onnx",
        ART / "champion_before_replay_training.onnx",
        ART.parent / "model.onnx",
        ART.parent / "level-3/model.onnx",
    ):
        assert hashlib.sha256(f.read_bytes()).hexdigest() == expected
    d = np.load(ART / "tournament_replay_dataset.npz")
    obs = d["observations"]
    masks = d["legal_masks"]
    policies = d["deep_mcts_policies"]
    actions = d["actions"]
    assert obs.shape == (279, 16, 8, 8) and obs.dtype == np.float32
    assert masks.shape == (279, 4096) and masks.dtype == bool
    assert np.all(policies[~masks] == 0) and np.allclose(policies.sum(1), 1)
    assert np.all(masks[np.arange(279), actions])
    for i, s in enumerate(d["metadata"]):
        m = json.loads(s)
        e = restore(obs[i], m["side"], m["round"], m["actions_left"])
        np.testing.assert_array_equal(e.legal_mask(), masks[i])
        e.step(int(actions[i]))
        labels = json.loads(d["oracle_labels"][i])
        assert isinstance(labels["exact_own_defenses"]["kernel_unique_defense"], bool)
    results = json.loads((OUT / "arenas/results.json").read_text())
    matrix = json.loads((OUT / "arenas/payoffs.json").read_text())
    arenas = (
        [r["qualification"] for r in results.values()]
        + [r["holdout"] for r in results.values() if "holdout" in r]
        + [r for row in matrix.values() for r in row.values()]
    )
    for arena in arenas:
        assert sum(r["win"] for r in arena["results"]) == arena["wins"]
        assert len(arena["results"]) == arena["games"]
        pairs = Counter((r["seed"], r["side"]) for r in arena["results"])
        assert max(pairs.values()) == 1
        for seed in {r["seed"] for r in arena["results"]}:
            assert (seed, "CYAN") in pairs and (seed, "MAGENTA") in pairs
    assert sum(a["games"] for a in arenas) == 3140
    for name, r in results.items():
        assert r["validator"] == "ACCEPTED"
        assert "ACCEPTED --" in (OUT / f"arenas/{name}_validation.txt").read_text()
        assert (
            hashlib.sha256((ART / f"candidate_{name}.onnx").read_bytes()).hexdigest() == r["sha256"]
        )
        assert hashlib.sha256((ART.parent / r["filename"]).read_bytes()).hexdigest() == r["sha256"]
    assert "ACCEPTED --" in (OUT / "arenas/selected_final_validation.txt").read_text()
    decision = json.loads((OUT / "arenas/decision.json").read_text())
    assert not decision["promotable"]
    assert not (ART / "tournament_replay_challenger.onnx").exists()
    assert (ART / "final_candidate_report.md").read_text(encoding="utf-8").splitlines()[
        -1
    ] == "DO NOT UPLOAD \u2014 CURRENT CHAMPION REMAINS STRONGER"
    report = {
        "required_artifacts": required,
        "replay_states": 279,
        "fresh_strength_games": 3140,
        "all_masks_and_actions_reconstructed": True,
        "all_teacher_targets_legal_normalized": True,
        "paired_seeds_verified": True,
        "champion_hashes_unchanged": True,
        "all_candidates_accepted": True,
        "upload_performed": False,
        "verification": "PASS",
    }
    (OUT / "delivery_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
