"""Training/analysis only: exact, bounded-turn predicates using official transitions.

An attack label is existential over the attacking side's remaining actions.
Defense is existential over our legal turn completions and universal over the
opponent's complete next turn. No geometry, piece movement or encoding is
implemented here. A terminal win without capturing a Kernel is recorded apart.
"""

import hashlib

from contest_runtime import configure_imports

configure_imports()

from colony_one import constants, encoding
from colony_one.pieces import PieceType


def key(e):
    return hashlib.sha256(
        e.observation().tobytes()
        + f"{e.current_team}:{e.round_number}:{e.actions_left}:{e.terminated}:{e.winner}".encode()
    ).hexdigest()


def kernel(e, team):
    return next(
        (
            (r, c)
            for r, row in enumerate(e.board.grid)
            for c, p in enumerate(row)
            if p and p.team == team and p.piece_type is PieceType.KERNEL
        ),
        None,
    )


class Oracle:
    def __init__(self):
        self.cache = {}
        self.defense_cache = {}
        self.transitions = 0

    def firewall(self, e, victim):
        """Stationary projection at the next shrink, NOT unavoidable death."""
        board = e.clone().board
        record = board.apply_firewall_shrink()
        return bool(
            record
            and any(
                p.team == victim and p.piece_type is PieceType.KERNEL for _, _, p in record.killed
            )
        )

    def attack(self, e, victim):
        assert e.current_team != victim or e.terminated, (
            "Attack oracle cannot skip a defending action"
        )
        cachekey = (key(e), victim)
        if cachekey in self.cache:
            return self.cache[cachekey]
        result = {
            "kernel_dead_now": False,
            "kernel_dead_within_opponent_turn": False,
            "kernel_bodyguard_break_then_dead": False,
            "kernel_firewall_danger": self.firewall(e, victim),
            "turn_terminal_loss": e.terminated and e.winner != victim,
            "turn_kernel_death": kernel(e, victim) is None,
            "capture_witness": None,
            "bodyguard_witness": None,
        }
        if e.terminated:
            result["kernel_dead_now"] = result["kernel_dead_within_opponent_turn"] = (
                kernel(e, victim) is None
            )
            self.cache[cachekey] = result
            return result
        victim_pos = kernel(e, victim)
        guard = e.board._pick_guard(victim_pos, victim) if victim_pos else None
        for a in e.legal_actions():
            ai = int(encoding.action_index(a, e.current_team))
            probe = e.board.apply_action(a)
            direct = bool(
                probe.captured_piece
                and probe.captured_piece.team == victim
                and probe.captured_piece.piece_type is PieceType.KERNEL
            )
            # A guard can be removed either by a redirected Kernel attack OR
            # by directly capturing that guard. Query official guard selection
            # on the resulting board instead of encoding adjacency/type rules.
            guard_broken = bool(
                guard is not None
                and probe.captured_piece
                and probe.captured_piece.team == victim
                and probe.captured_piece.piece_type is not PieceType.KERNEL
                and e.board._pick_guard(victim_pos, victim) is None
            )
            e.board.undo_action(probe)
            if direct:
                result.update(
                    kernel_dead_now=True,
                    kernel_dead_within_opponent_turn=True,
                    turn_terminal_loss=True,
                    turn_kernel_death=True,
                    capture_witness=[ai],
                )
            if result["kernel_dead_within_opponent_turn"] and (
                guard is None or result["kernel_bodyguard_break_then_dead"]
            ):
                # Still scan first actions for the separate one-action label.
                continue
            child = e.clone()
            child.step(a)
            self.transitions += 1
            if child.terminated:
                result["turn_terminal_loss"] |= child.winner != victim
                result["turn_kernel_death"] |= kernel(child, victim) is None
            elif child.current_team == e.current_team:
                for b in child.legal_actions():
                    bi = int(encoding.action_index(b, child.current_team))
                    record = child.board.apply_action(b)
                    self.transitions += 1
                    dead = bool(
                        record.captured_piece
                        and record.captured_piece.team == victim
                        and record.captured_piece.piece_type is PieceType.KERNEL
                    )
                    boundary = child.board.only_kernels_remain() or (
                        child.current_team == constants.MAGENTA
                        and child.round_number in constants.SHRINK_ROUNDS
                    )
                    child.board.undo_action(record)
                    if dead:
                        result["kernel_dead_within_opponent_turn"] = True
                        result["turn_terminal_loss"] = True
                        result["turn_kernel_death"] = True
                        if result["capture_witness"] is None:
                            result["capture_witness"] = [ai, bi]
                        if guard_broken:
                            result["kernel_bodyguard_break_then_dead"] = True
                            result["bodyguard_witness"] = [ai, bi]
                    elif boundary:
                        terminal = child.clone()
                        terminal.step(b)
                        result["turn_terminal_loss"] |= (
                            terminal.terminated and terminal.winner != victim
                        )
                        result["turn_kernel_death"] |= kernel(terminal, victim) is None
            # Existence established; no need to enumerate redundant witnesses.
            if result["kernel_dead_now"] and (
                guard is None or result["kernel_bodyguard_break_then_dead"]
            ):
                break
        self.cache[cachekey] = result
        return result

    def safe_completion(self, e, victim, kernel_only=False):
        if e.terminated:
            return kernel(e, victim) is not None if kernel_only else e.winner == victim
        if e.current_team != victim:
            return not self.attack(e, victim)[
                "turn_kernel_death" if kernel_only else "turn_terminal_loss"
            ]
        for action in e.legal_actions():
            child = e.clone()
            child.step(action)
            if self.safe_completion(child, victim, kernel_only):
                return True
        return False

    def defense(self, e):
        cachekey = key(e)
        if cachekey in self.defense_cache:
            return self.defense_cache[cachekey]
        victim = e.current_team
        safe = []
        for action in e.legal_actions():
            child = e.clone()
            child.step(action)
            if self.safe_completion(child, victim):
                safe.append(int(encoding.action_index(action, victim)))
        result = {
            "safe_actions": safe,
            "kernel_unique_defense": len(safe) == 1,
            "no_safe_turn_completion": not safe,
            "quantifier": "exists own completion; all legal opponent-turn continuations",
        }
        self.defense_cache[cachekey] = result
        return result
