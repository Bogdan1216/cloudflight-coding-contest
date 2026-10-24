"""Strict tournament-log reconstruction through the unmodified official engine."""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
from contest_runtime import configure_imports

configure_imports()

from colony_one import ColonyOneEnv, encoding
from colony_one.pieces import PieceType

ART = ROOT / "artifacts"
OUT = ART / "replay_training"
OUT.mkdir(exist_ok=True)
IDS = (10476, 11000, 11397, 11647, 11732, 11899, 12400, 13028, 13155, 13480)


def coord(pos):
    return chr(65 + pos[1]) + str(8 - pos[0])


def square(s):
    return 8 - int(s[1]), ord(s[0]) - 65


def pieces(board):
    return [
        {"team": p.team, "type": p.abbr, "position": coord((r, c))}
        for r, row in enumerate(board.grid)
        for c, p in enumerate(row)
        if p
    ]


def state_info(e):
    ps = pieces(e.board)
    kernels = {p["team"]: p["position"] for p in ps if p["type"] == "KE"}
    return {
        "side": e.current_team,
        "round": e.round_number,
        "actions_left": e.actions_left,
        "turn_action": 3 - e.actions_left,
        "ply": e.action,
        "pieces": ps,
        "kernels": kernels,
        "protection": {
            t: coord(g) if (g := e.board._pick_guard(square(pos), t)) else None
            for t, pos in kernels.items()
        },
        "material": {
            t: {
                pt.abbr: sum(p["team"] == t and p["type"] == pt.abbr for p in ps)
                for pt in PieceType
            }
            for t in ("CYAN", "MAGENTA")
        },
        "firewall_stage": e.board.next_open_ring(),
        "remaining_pieces": len(ps),
    }


def parse(game):
    replay_dir = Path(os.environ.get("COLONY_REPLAY_DIR", str(Path.home() / "Downloads")))
    path = replay_dir / f"match-{game}.txt"
    text = path.read_text(encoding="utf-8-sig")
    e = ColonyOneEnv()
    rows = []
    pending_wall = None
    bare = False
    terminal = re.findall(r"\*\*\* (CYAN|MAGENTA) WINS \*\*\*", text)
    assert len(terminal) == 1, f"{game}: missing/ambiguous winner"
    for line in text.splitlines():
        match = re.match(
            r"\s*(\d+)\.\s+(CYAN|MAGENTA)\s+(\w{2})\s+([A-H][1-8]) -> ([A-H][1-8])\s+(MOVE|SHOOT)(.*)",
            line,
        )
        if match:
            ply, side, abbr, src, dst, kind, tail = match.groups()
            ply = int(ply)
            assert not e.terminated and ply == e.action and side == e.current_team, (
                game,
                line,
                "turn mismatch",
            )
            actions = [
                a
                for a in e.legal_actions()
                if a.from_pos == square(src) and a.to_pos == square(dst)
            ]
            assert len(actions) == 1, (game, line, "not uniquely legal")
            a = actions[0]
            assert e.board.grid[a.from_pos[0]][a.from_pos[1]].abbr == abbr, (
                game,
                line,
                "piece mismatch",
            )
            preview = e.clone()
            rec = preview.board.apply_action(a)
            # Tournament notation calls a redirected nonmoving attack SHOOT,
            # including move-type attacks by Exploit/Ice. Coordinates identify
            # the unique official action; record.moved verifies the log label.
            assert kind == ("MOVE" if rec.moved else "SHOOT"), (
                game,
                line,
                "movement result mismatch",
            )
            captures = re.findall(r"x(\w{2})(?:\s*\(([A-H][1-8])\))?", tail)
            assert len(captures) == int(rec.captured_piece is not None), (
                game,
                line,
                "capture count mismatch",
            )
            if captures:
                typ, pos = captures[0]
                assert typ == rec.captured_piece.abbr, (
                    game,
                    line,
                    "captured type mismatch",
                )
                assert coord(rec.actual_target_pos) == (pos or dst), (
                    game,
                    line,
                    "captured square mismatch",
                )
            info = state_info(e)
            info.update(
                game_id=game,
                played_action=int(encoding.action_index(a, side)),
                notation=line.strip(),
                final_winner=terminal[0],
                outcome=1.0 if terminal[0] == side else -1.0,
                post_action_pieces=pieces(preview.board),
                capture={
                    "team": rec.captured_piece.team,
                    "type": rec.captured_piece.abbr,
                    "position": coord(rec.actual_target_pos),
                }
                if rec.captured_piece
                else None,
            )
            available = []
            for legal in e.legal_actions():
                probe = e.board.apply_action(legal)
                if probe.captured_piece:
                    available.append(
                        {
                            "action": int(encoding.action_index(legal, side)),
                            "type": probe.captured_piece.abbr,
                            "position": coord(probe.actual_target_pos),
                            "redirect": probe.actual_target_pos != legal.to_pos,
                        }
                    )
                e.board.undo_action(probe)
            info["captures_available"] = available
            obs = e.observation()
            mask = e.legal_mask()
            assert mask[info["played_action"]]
            key = hashlib.sha256(
                obs.tobytes() + f"{side}:{e.round_number}:{e.actions_left}".encode()
            ).hexdigest()
            info["key"] = key
            rows.append({"obs": obs, "mask": mask, "meta": info})
            old_round = e.round_number
            e.step(a)
            before = {(p["team"], p["type"], p["position"]) for p in pieces(preview.board)}
            after = {(p["team"], p["type"], p["position"]) for p in pieces(e.board)}
            pending_wall = (
                (old_round, before - after) if preview.board.locked != e.board.locked else None
            )
            bare = e.board.only_kernels_remain()
        elif "FIREWALL ROUND" in line:
            assert pending_wall is not None, (game, line, "unexpected firewall")
            round_number = int(re.search(r"ROUND (\d+)", line).group(1))
            removed = set(re.findall(r"(CYAN|MAGENTA)x(\w{2}) \(([A-H][1-8])\)", line))
            assert (round_number, removed) == pending_wall, (
                game,
                line,
                pending_wall,
                "firewall mismatch",
            )
            rows[-1]["meta"]["firewall_removed"] = [list(p) for p in sorted(removed)]
            pending_wall = None
        elif "BARE KERNEL RULE" in line:
            assert bare and e.terminated, (game, line, "bare-kernel mismatch")
        elif " WINS " in line:
            assert e.terminated and e.winner == terminal[0], (
                game,
                line,
                "terminal mismatch",
            )
        elif line.strip() and not line.startswith("#"):
            raise AssertionError((game, line, "unrecognized log line"))
    assert e.terminated and e.winner == terminal[0] and pending_wall is None, (
        game,
        "incomplete reconstruction",
    )
    return rows, {
        "game_id": game,
        "winner": e.winner,
        "actions": len(rows),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "terminal": "bare_kernel"
        if bare
        else "firewall"
        if rows[-1]["meta"].get("firewall_removed")
        else "kernel_capture",
    }


def main():
    all_rows = []
    games = []
    try:
        for game in IDS:
            rows, info = parse(game)
            all_rows.extend(rows)
            games.append(info)
            print(info, flush=True)
    except Exception as exc:
        (OUT / "reconstruction_error.json").write_text(
            json.dumps({"error": str(exc), "completed_games": games}, indent=2)
        )
        raise
    np.savez_compressed(
        ART / "tournament_replay_dataset.npz",
        observations=np.stack([r["obs"] for r in all_rows]),
        legal_masks=np.stack([r["mask"] for r in all_rows]),
        actions=np.array([r["meta"]["played_action"] for r in all_rows], np.int32),
        outcomes=np.array([r["meta"]["outcome"] for r in all_rows], np.float32),
        metadata=np.array([json.dumps(r["meta"]) for r in all_rows]),
    )
    (OUT / "reconstruction.json").write_text(
        json.dumps({"games": games, "states": len(all_rows), "verified": True}, indent=2)
    )
    print("VERIFIED", len(games), "games", len(all_rows), "states")


if __name__ == "__main__":
    main()
