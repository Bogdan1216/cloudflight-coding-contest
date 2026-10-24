"""Enrich completed promotion arenas without changing models or decisions."""

import collections
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx

from contest_runtime import configure_imports

configure_imports()

from colony_one.mcts import MCTSConfig

from promotion_arena import ci

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "promotion"


def diagnostics(arena):
    rows = arena["results"]
    sides = {}
    for side in ("CYAN", "MAGENTA"):
        subset = [r for r in rows if r["side"] == side]
        wins = sum(r["win"] for r in subset)
        sides[side] = dict(
            wins=wins,
            games=len(subset),
            rate=wins / len(subset),
            wilson95=ci(wins, len(subset)),
        )
    seeds = sorted({r["seed"] for r in rows})
    paired = np.array([sum(r["win"] for r in rows if r["seed"] == seed) / 2 for seed in seeds])
    rng = np.random.default_rng(20261023)
    bootstrap = paired[rng.integers(len(paired), size=(10000, len(paired)))].mean(1)
    blocks = []
    for block in np.array_split(seeds, 4):
        subset = [r for r in rows if r["seed"] in block]
        blocks.append(
            dict(
                first_seed=int(block[0]),
                last_seed=int(block[-1]),
                games=len(subset),
                rate=sum(r["win"] for r in subset) / len(subset),
            )
        )
    openings = collections.defaultdict(list)
    for r in rows:
        openings[r.get("opening", "not_recorded")].append(r["win"])
    return dict(
        sides=sides,
        overall_wilson95=ci(sum(r["win"] for r in rows), len(rows)),
        paired_seed_bootstrap95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        seed_blocks=blocks,
        unique_openings=len(openings),
        largest_opening_share=max(map(len, openings.values())) / len(rows),
        repeated_openings=[
            dict(hash=k, games=len(v), wins=sum(v)) for k, v in openings.items() if len(v) > 1
        ],
    )


def main():
    results = json.loads((OUT / "results.json").read_text())
    matrix = json.loads((OUT / "payoff_matrix.json").read_text())
    tracked = [
        "level-3/colony_one/scene.json",
        "level-3/colony_one/mcts.py",
        "level-3/colony_one/env.py",
        "level-3/colony_one/rules.py",
        "level-3/colony_one/encoding.py",
        "league_arena.py",
        "promotion_arena.py",
        "promotion_extension.py",
    ]
    data = {
        "candidates": {},
        "league": {},
        "search_config": dataclasses.asdict(MCTSConfig(simulations=100)),
        "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in tracked},
        "seed_schedule": {
            "discovery": [11000000, 11000099],
            "league": [12000000, 12000039],
            "holdout": [13000000, 13000049],
            "extension": [14000000, 14000099],
        },
        "role_rng": "SeedSequence([seed, candidate_role_0_or_opponent_role_1, 2026])",
        "confidence_note": "Wilson intervals are nominal binomial intervals. Paired-seed bootstrap resamples whole two-game pairs to account for within-seed dependence.",
    }
    replay = np.load(ROOT / "artifacts/data_league/replay.npz")
    game_ids = {json.loads(x)["game_id"] for x in replay["metadata"]}
    training_seeds = {int(g.rsplit(":", 1)[-1]) for g in game_ids if g.rsplit(":", 1)[-1].isdigit()}
    evaluation_seeds = (
        set(range(11000000, 11000100))
        | set(range(12000000, 12000040))
        | set(range(13000000, 13000050))
        | set(range(14000000, 14000100))
    )
    assert not training_seeds & evaluation_seeds
    data["training_seed_overlap_check"] = {
        "parsed_game_seeds": sorted(training_seeds),
        "overlap": [],
        "non_numeric_hard_state_game_ids": sorted(
            game_ids - {g for g in game_ids if g.rsplit(":", 1)[-1].isdigit()}
        ),
    }
    for name, result in results.items():
        path = ROOT / "artifacts" / f"candidate_{name}.onnx"
        graph = onnx.load(path)

        def signature(tensor):
            typ = tensor.type.tensor_type
            return dict(
                name=tensor.name,
                dtype=onnx.TensorProto.DataType.Name(typ.elem_type),
                shape=[d.dim_param if d.dim_param else d.dim_value for d in typ.shape.dim],
            )

        stages = {
            stage: diagnostics(result[stage])
            for stage in ("v0", "final_holdout")
            if stage in result
        }
        extra = OUT / f"{name}_extension.json"
        if extra.exists():
            extension = json.loads(extra.read_text())
            stages["extension"] = diagnostics(extension)
            stages["combined_v0"] = diagnostics(
                {"results": result["v0"]["results"] + extension["results"]}
            )
        if "final_holdout" in result:
            pooled = result["v0"]["results"] + result["final_holdout"]["results"]
            if extra.exists():
                pooled += extension["results"]
            stages["all_v0_including_holdout"] = diagnostics({"results": pooled})
        data["candidates"][name] = dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            inputs=[signature(t) for t in graph.graph.input],
            outputs=[signature(t) for t in graph.graph.output],
            embedded_weights=all(not t.external_data for t in graph.graph.initializer),
            operators=sorted({n.op_type for n in graph.graph.node}),
            **stages,
        )
    for name, row in matrix.items():
        data["league"][name] = {opponent: diagnostics(result) for opponent, result in row.items()}
    (OUT / "diagnostics.json").write_text(json.dumps(data, indent=2))
    print("Wrote promotion/diagnostics.json")


if __name__ == "__main__":
    main()
