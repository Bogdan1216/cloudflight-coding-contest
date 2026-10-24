"""Engine-proven winning leaf correction for TRAINING teachers only.

Never imported by tournament inference or exported into the neural network.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from contest_runtime import configure_imports

configure_imports()

from colony_one import encoding
from colony_one.board import Board
from colony_one.onnx_runner import OnnxEvaluator
from colony_one.pieces import PieceType
from colony_one.rules import legal_actions_for_team

from kernel_safety_oracle import Oracle
from replay_dataset import load_rows
from replay_reanalysis import ART, OUT, best, q, restore, save_rows, search


class TrainingTeacher:
    def __init__(self):
        self.model = OnnxEvaluator(ART / "champion_before_replay_training.onnx")
        self.cache = {}
        self.corrected = 0

    def __call__(self, obs):
        policy, value = self.model(obs)
        value = value.copy()
        for i, x in enumerate(obs):
            cachekey = x.tobytes()
            if cachekey not in self.cache:
                side = "MAGENTA" if x[encoding.SIDE_TO_MOVE_PLANE, 0, 0] > 0.5 else "CYAN"
                board = Board.from_observation(x, team=side)
                winning = False
                for action in legal_actions_for_team(board, side):
                    record = board.apply_action(action)
                    captured = record.captured_piece
                    winning = bool(captured and captured.piece_type is PieceType.KERNEL)
                    board.undo_action(record)
                    if winning:
                        break
                self.cache[cachekey] = winning
            if self.cache[cachekey]:
                value[i] = 1.0
                self.corrected += 1
        return policy, value


load = load_rows


def chunk(task):
    part, rows = task
    teacher = TrainingTeacher()
    oracle = Oracle()
    for i, r in enumerate(rows):
        meta = r["meta"]
        e = restore(r["obs"], meta["side"], meta["round"], meta["actions_left"])
        root = search(e, teacher, 400, 20600000 + part * 1000 + i)
        r["extra"].update(
            original_teacher_action=int(np.argmax(r["pi"])),
            original_teacher_value=r["extra"].get("teacher_value"),
            corrected_teacher_action=best(root),
            corrected_teacher_value=q(root),
            teacher_type="MCTS400, engine-proven immediate Kernel capture leaf values",
            own_kernel_forced_loss_next_turn=not oracle.safe_completion(e, e.current_team),
        )
        r["pi"] = __import__("colony_one.mcts", fromlist=["policy_target"]).policy_target(root)
        # A legal winning own-turn continuation proves +1 despite an actual
        # eventual loss caused by declining that continuation.
        victim = "MAGENTA" if e.current_team == "CYAN" else "CYAN"
        own_win = oracle.attack(e, victim)["turn_terminal_loss"]
        if own_win:
            r["z"] = 1.0
            r["extra"]["exact_value_override"] = "engine-proven winning current-turn continuation"
        elif r["extra"]["own_kernel_forced_loss_next_turn"]:
            r["z"] = -1.0
            r["extra"]["exact_value_override"] = (
                "all own turn completions permit opponent terminal win"
            )
        if i % 10 == 0:
            print("corrected teacher", part, i, "/", len(rows), flush=True)
    return rows, teacher.corrected


def main():
    rows = load(OUT / "teachers.npz") + load(OUT / "counterfactuals.npz")
    # Deduplicate before expensive exact labels and deep search.
    unique = {r["meta"]["key"]: r for r in rows}
    rows = list(unique.values())
    groups = [rows[i::4] for i in range(4)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(chunk, enumerate(groups)))
    rows = [r for rs, _ in result for r in rs]
    save_rows(OUT / "corrected_teachers.npz", rows)
    (OUT / "corrected_teacher_report.json").write_text(
        json.dumps(
            {
                "states": len(rows),
                "winning_leaf_value_corrections": sum(n for _, n in result),
                "engine_proven_winning_states": sum(
                    r["extra"].get("exact_value_override", "").startswith("engine-proven")
                    for r in rows
                ),
                "exact_own_kernel_danger_states": sum(
                    r["extra"]["own_kernel_forced_loss_next_turn"] for r in rows
                ),
                "inference": "Unchanged neural evaluator. Oracle exists only in dataset generation.",
            },
            indent=2,
        )
    )
    print("COMPLETE corrected teachers", len(rows), flush=True)


if __name__ == "__main__":
    main()
