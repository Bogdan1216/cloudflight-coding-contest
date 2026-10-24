"""Restore every saved audit state with the real engine; verify immutable baseline."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
from contest_runtime import configure_imports

configure_imports()

from colony_one import ColonyOneEnv, mcts
from colony_one.board import Board


def main():
    art = ROOT / "artifacts"
    data = np.load(art / "hard_states.npz", allow_pickle=False)
    checks = {}
    for prefix in ("", "exact_tactical_"):
        observations = data[prefix + "observations"]
        masks = data[prefix + "legal_masks"]
        assert observations.shape[1:] == (16, 8, 8) and masks.shape == (
            len(observations),
            4096,
        )
        for i, obs in enumerate(observations):
            env = ColonyOneEnv()
            team = str(data[prefix + "side"][i])
            env.board = Board.from_observation(obs, team=team)
            env.current_team = team
            env.round_number = int(data[prefix + "round_number"][i])
            env.actions_left = int(data[prefix + "actions_left"][i])
            env.action = mcts.move_number(team, env.actions_left, env.round_number)
            assert np.array_equal(env.observation(), obs)
            assert np.array_equal(env.legal_mask(), masks[i])
            if prefix:
                env.step(int(data[prefix + "winning_action"][i]))
                assert env.terminated and env.winner == team
            else:
                assert masks[i, int(data["selected_action"][i])]
        checks[prefix or "observed"] = {
            "states_restored": len(observations),
            "observations_exact": True,
            "legal_masks_exact": True,
        }
    assert np.all(data["mcts_policy"][~data["legal_masks"]] == 0)
    np.testing.assert_allclose(data["mcts_policy"].sum(1), 1, atol=1e-6)
    report = json.loads((art / "audit_report.json").read_text())
    sha = hashlib.sha256((ROOT / "model.onnx").read_bytes()).hexdigest()
    assert (
        sha
        == hashlib.sha256((art / "champion_v0.onnx").read_bytes()).hexdigest()
        == report["champion"]["sha256"]
    )
    assert sum(s["games"] for s in report["opponents"].values()) == report["games"]
    checks["champion_sha256_unchanged"] = sha
    report["artifact_validation"] = checks
    (art / "dataset_validation.json").write_text(json.dumps(checks, indent=2))
    (art / "audit_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
