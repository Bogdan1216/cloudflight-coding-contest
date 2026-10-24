"""Frozen before-refactor games protect search defaults, RNG and public results."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from colony_one import ColonyOneEnv, encoding, mcts
from colony_one.onnx_runner import OnnxEvaluator

from league_arena import match, paired_tasks

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((Path(__file__).parent / "official_search_baseline.json").read_text())


@pytest.fixture(scope="module")
def evaluator():
    return OnnxEvaluator(ROOT / "model.onnx")


def test_champion_bytes_unchanged():
    for relative in ("model.onnx", "artifacts/champion_v0.onnx"):
        assert (
            hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == BASELINE["model_sha256"]
        )


@pytest.mark.parametrize("case", BASELINE["search"])
def test_official_search_reproduces_pre_refactor_trace(case, evaluator):
    environment = ColonyOneEnv(seed=case["seed"])
    rng = np.random.default_rng(case["seed"])
    actions = []
    while not environment.terminated and len(actions) < 12:
        action = mcts.search_action(
            environment.board,
            environment.current_team,
            environment.actions_left,
            environment.round_number,
            evaluator,
            mcts.MCTSConfig(simulations=100),
            rng=rng,
        )
        actions.append(int(encoding.action_index(action, environment.current_team)))
        environment.step(action)
    assert actions == case["actions"]
    assert (
        hashlib.sha256(environment.observation().tobytes()).hexdigest()
        == case["observation_sha256"]
    )


@pytest.mark.parametrize("expected", BASELINE["matches"])
def test_arena_reproduces_pre_refactor_game(expected):
    assert (
        match((str(ROOT / "model.onnx"), "greedy", expected["seed"], expected["side"])) == expected
    )


def test_paired_seeds_cover_both_sides():
    assert paired_tasks("a", "b", 2, 42) == [
        ("a", "b", 42, "CYAN"),
        ("a", "b", 42, "MAGENTA"),
        ("a", "b", 43, "CYAN"),
        ("a", "b", 43, "MAGENTA"),
    ]
    with pytest.raises(ValueError, match="seed pair"):
        paired_tasks("a", "b", 0, 42)
