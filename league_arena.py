"""Paired, role-independent arena using exactly the official Level 4 search."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from contest_runtime import configure_imports

configure_imports()

from colony_one import ColonyOneEnv, mcts
from colony_one.baselines import GreedyAgent
from colony_one.onnx_runner import OnnxEvaluator

_models = {}


def model(path):
    if path not in _models:
        _models[path] = OnnxEvaluator(path)
    return _models[path]


TEAMS = ("CYAN", "MAGENTA")
SEARCH_SIMULATIONS = 100
OPENING_ACTIONS = 8


def paired_tasks(candidate, opponent, pairs, seed):
    """Assign identical seed pairs and retain candidate-role RNG streams."""
    if pairs < 1:
        raise ValueError("An arena requires at least one seed pair")
    return [
        (str(candidate), str(opponent), seed + offset, side)
        for offset in range(pairs)
        for side in TEAMS
    ]


def select_action(environment, agent, config, rng):
    if isinstance(agent, GreedyAgent):
        action = agent.select(
            environment.board,
            environment.current_team,
            environment.actions_left,
            environment.round_number,
        )
    else:
        action = mcts.search_action(
            environment.board,
            environment.current_team,
            environment.actions_left,
            environment.round_number,
            agent,
            config,
            rng=rng,
        )
    if action is None:
        raise RuntimeError("The official agent returned no action in a live game")
    return action


def match(task):
    candidate, opponent, seed, side = task
    if side not in TEAMS:
        raise ValueError(f"Unknown candidate side: {side}")
    other = "MAGENTA" if side == "CYAN" else "CYAN"
    random_generators = {
        side: np.random.default_rng(np.random.SeedSequence([seed, 0, 2026])),
        other: np.random.default_rng(np.random.SeedSequence([seed, 1, 2026])),
    }
    agents = {
        side: model(candidate),
        other: GreedyAgent() if opponent == "greedy" else model(opponent),
    }
    if opponent == "greedy":
        agents[other].rng = random_generators[other]
    environment = ColonyOneEnv(seed=seed)
    # All remaining parameters, noise and warmup come from the official defaults.
    config = mcts.MCTSConfig(simulations=SEARCH_SIMULATIONS)
    opening = []
    while not environment.terminated:
        team = environment.current_team
        action = select_action(environment, agents[team], config, random_generators[team])
        if environment.action <= OPENING_ACTIONS:
            opening.append(team + ":" + environment.format_action(action))
        environment.step(action)
    return {
        "seed": seed,
        "side": side,
        "win": environment.winner == side,
        "actions": environment.action - 1,
        "opening": hashlib.sha256("|".join(opening).encode()).hexdigest(),
    }


def summarize_matches(rows, pairs):
    wins = sum(row["win"] for row in rows)
    return {
        "wins": wins,
        "games": len(rows),
        "rate": wins / len(rows),
        "sides": {
            side: {
                "wins": sum(row["win"] for row in rows if row["side"] == side),
                "games": pairs,
            }
            for side in TEAMS
        },
        "results": rows,
    }


def arena(candidate, opponent, pairs, seed, workers=4):
    tasks = paired_tasks(candidate, opponent, pairs, seed)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(match, tasks))
    return summarize_matches(rows, pairs)
