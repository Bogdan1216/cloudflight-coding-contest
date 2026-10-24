import numpy as np
import pytest
from colony_one import ColonyOneEnv

from kernel_safety_oracle import Oracle, key
from tournament_statistics import wilson_interval
from train_data_league import restore


def test_oracle_query_restores_input_board_and_turn():
    environment = ColonyOneEnv(seed=321)
    environment.step(environment.legal_actions()[0])
    victim = "MAGENTA" if environment.current_team == "CYAN" else "CYAN"
    before = environment.observation().copy()
    legal_before = environment.legal_mask().copy()
    identity_before = key(environment)
    oracle = Oracle()
    result = oracle.attack(environment, victim)
    np.testing.assert_array_equal(environment.observation(), before)
    np.testing.assert_array_equal(environment.legal_mask(), legal_before)
    assert key(environment) == identity_before
    transitions = oracle.transitions
    assert oracle.attack(environment, victim) == result
    assert oracle.transitions == transitions


def test_restored_observation_has_same_official_legal_mask():
    environment = ColonyOneEnv(seed=322)
    for _ in range(3):
        environment.step(environment.legal_actions()[0])
    restored = restore(
        environment.observation(),
        environment.current_team,
        environment.round_number,
        environment.actions_left,
    )
    np.testing.assert_array_equal(restored.observation(), environment.observation())
    np.testing.assert_array_equal(restored.legal_mask(), environment.legal_mask())
    assert restored.action == environment.action


def test_wilson_interval_matches_recorded_promotion_example():
    lower, upper = wilson_interval(180, 300)
    assert lower == pytest.approx(0.5436355502609683)
    assert upper == pytest.approx(0.6538357637394846)
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)
