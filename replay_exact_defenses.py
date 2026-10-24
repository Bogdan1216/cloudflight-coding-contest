"""Exhaust all legal own-turn completions and opponent-turn replies per replay state."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from kernel_safety_oracle import Oracle
from replay_reanalysis import ART, OUT, restore


def chunk(rows):
    oracle = Oracle()
    out = {}
    for i, (obs, m) in enumerate(rows):
        e = restore(obs, m["side"], m["round"], m["actions_left"])
        out[m["key"]] = oracle.defense(e)
        if i % 5 == 0:
            print("exact defenses", m["game_id"], m["ply"], i, "/", len(rows), flush=True)
    return out


if __name__ == "__main__":
    d = np.load(ART / "tournament_replay_dataset.npz")
    obs = d["observations"]
    rows = [(obs[i], json.loads(s)) for i, s in enumerate(d["metadata"])]
    with ProcessPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(chunk, [rows[i::4] for i in range(4)]))
    result = {k: v for p in parts for k, v in p.items()}
    (OUT / "exact_replay_defenses.json").write_text(json.dumps(result, indent=2))
    print("COMPLETE exact defenses", len(result), flush=True)
