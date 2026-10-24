"""Engine-only game generation and bootstrap evaluation; no game rules duplicated."""

import numpy as np
from colony_one import ColonyOneEnv, encoding, mcts
from colony_one.baselines import GreedyAgent

Y, X = np.indices((8, 8))
CENTER = np.minimum.reduce([Y, X, 7 - Y, 7 - X]).astype(np.float32).reshape(64)
MATERIAL = np.array([0.6, 1.4, 1.0, 1.0, 1.5, 0.0], np.float32)
HEURISTIC = {
    "material": 1.0,
    "center": 0.25,
    "capture": 1.5,
    "piece_center": 0.6,
    "kernel_center": 1.2,
}


def teacher(obs):
    """Position heuristics, not rules: material, centrality and capture preference."""
    b = obs.reshape(-1, 16, 64)
    own, enemy = b[:, :6], b[:, 6:12]
    mat = ((own.sum(2) - enemy.sum(2)) * MATERIAL).sum(1)
    central = ((own[:, 5] - enemy[:, 5]) * CENTER).sum(1)
    value = np.tanh(HEURISTIC["material"] * mat + HEURISTIC["center"] * central).astype(np.float32)
    # A prior over source/destination pairs; legality is exclusively engine-masked.
    capture = (enemy * np.array([1.0, 2.0, 1.7, 1.5, 2.5, 5.0], np.float32)[None, :, None]).sum(1)
    kernel = own[:, 5]
    delta = CENTER[None, None, :] - CENTER[None, :, None]
    policy = (
        HEURISTIC["capture"] * capture[:, None, :]
        + (HEURISTIC["piece_center"] + HEURISTIC["kernel_center"] * kernel[:, :, None]) * delta
    )
    return policy.reshape(-1, 4096).astype(np.float32), value


def play(evaluator, seed, collect=False):
    env = ColonyOneEnv(seed=seed)
    greedy = GreedyAgent(seed=seed)
    rng = np.random.default_rng(seed)
    config = mcts.MCTSConfig(simulations=60)
    records = []
    while not env.terminated:
        if env.current_team == "CYAN":
            if collect:
                obs = env.observation()
                mask = env.legal_mask()
                root = mcts.run(
                    env.board,
                    env.current_team,
                    env.actions_left,
                    env.round_number,
                    evaluator,
                    config,
                    rng=rng,
                )
                target = mcts.policy_target(root)
                temperature = mcts.warmup_temperature(
                    mcts.move_number(env.current_team, env.actions_left, env.round_number)
                )
                idx = mcts.select_action_index(root, temperature, rng)
                action = encoding.decode_action(idx, env.current_team, env.board)
                records.append((obs, mask, target, root.leaf_value))
            else:
                action = mcts.search_action(
                    env.board,
                    env.current_team,
                    env.actions_left,
                    env.round_number,
                    evaluator,
                    config,
                    rng=rng,
                )
        else:
            action = greedy.select(env.board, env.current_team, env.actions_left, env.round_number)
            if collect:
                obs = env.observation()
                mask = env.legal_mask()
                logits, _ = teacher(obs[None])
                target = np.zeros(4096, np.float32)
                legal_logits = logits[0, mask]
                probs = np.exp(legal_logits - legal_logits.max())
                target[mask] = probs / probs.sum()
                records.append((obs, mask, target, 0.0))
        if action is None:
            raise RuntimeError("Unexpected no legal actions")
        env.step(action)
    outcome = env.result_for("CYAN")
    return (
        outcome,
        [(o, m, p, outcome if o[15, 0, 0] == 0 else -outcome) for o, m, p, v in records],
        env.action - 1,
    )
