"""Three controlled compact warm-start candidates; training-only auxiliary head."""

import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from contest_runtime import configure_imports

configure_imports()

from colony_one import constants
from colony_one.onnx_runner import OnnxEvaluator
from torch import nn
from train_level3 import export

from kernel_safety_oracle import Oracle
from replay_dataset import state_digest
from replay_learning import EPOCHS, TRAINING_SEED, ReplaySampler, split_by_state, train_epoch
from replay_reanalysis import ART, OUT, restore, save_rows
from replay_teachers import load
from train_data_league import game, initial, metrics


def canonical(row):
    metadata = row["meta"]
    return state_digest(row["obs"], metadata["side"], metadata["round"], metadata["actions_left"])


def aux_chunk(rows):
    oracle = Oracle()
    for r in rows:
        m = r["meta"]
        e = restore(r["obs"], m["side"], m["round"], m["actions_left"])
        # A game-safe completion implies Kernel survival except where a
        # Magenta firewall tiebreak can win while burning both Kernels.
        if not r["extra"]["own_kernel_forced_loss_next_turn"] and not (
            e.current_team == "MAGENTA" and e.round_number in constants.SHRINK_ROUNDS
        ):
            danger = False
        else:
            danger = not oracle.safe_completion(e, e.current_team, kernel_only=True)
        r["extra"]["aux_kernel_death"] = bool(danger)
        r["meta"]["key"] = canonical(r)
    return rows


def selfplay(seed):
    ev = OnnxEvaluator(ART / "champion_before_replay_training.onnx")
    return game(ev, ev, seed, "standard")


def build():
    if (OUT / "final_teachers.npz").exists():
        rows = load(OUT / "final_teachers.npz")
    else:
        rows = load(OUT / "corrected_teachers.npz")
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = [r for part in pool.map(aux_chunk, [rows[i::4] for i in range(4)]) for r in part]
        # Deduplicate actual positions, not metadata namespaces.
        rows = list({canonical(r): r for r in rows}.values())
        save_rows(OUT / "final_teachers.npz", rows)
    raw = np.load(ART / "tournament_replay_dataset.npz")
    known = {json.loads(s)["key"]: json.loads(s) for s in raw["metadata"]}
    first = json.loads((ART / "kernel_safety_report.json").read_text())["first_critical_errors"]
    firstkeys = {r["key"] for r in first}
    training = []
    for r in rows:
        k = canonical(r)
        original = known.get(k)
        m = r["meta"]
        x = r["extra"]
        source = (
            ("loss" if original["final_winner"] == "MAGENTA" else "win")
            if original
            else "counterfactual"
        )
        danger = bool(x["aux_kernel_death"])
        fw = False
        if original and original["round"] in (7, 8):
            env = restore(r["obs"], m["side"], m["round"], m["actions_left"])
            fw = Oracle().firewall(env, env.current_team)
        training.append(
            {
                "obs": r["obs"],
                "mask": r["mask"],
                "pi": r["pi"],
                "z": r["z"],
                "key": k,
                "side": m["side"],
                "source": source,
                "danger": danger,
                "aux": float(danger),
                "weight": 2.0 if danger or k in firstkeys or fw else 1.0,
            }
        )
    with ProcessPoolExecutor(max_workers=4) as pool:
        games = list(pool.map(selfplay, range(22000000, 22000016)))
    for rows in games:
        for r in rows:
            training.append(
                {k: r[k] for k in ("obs", "mask", "pi", "z", "key", "side")}
                | {"source": "standard", "danger": False, "aux": None, "weight": 1.0}
            )
    old = np.load(ART / "data_league/replay.npz")
    rng = np.random.default_rng(27000)
    oldobs = old["observations"]
    oldmask = old["masks"]
    oldpi = old["policies"]
    oldz = old["outcomes"]
    oldmeta = old["metadata"]
    eligible = [
        i
        for i, s in enumerate(oldmeta)
        if json.loads(s)["source"] in ("historical", "basic", "champion")
    ]
    for i in rng.choice(eligible, min(700, len(eligible)), replace=False):
        meta = json.loads(oldmeta[i])
        training.append(
            {
                "obs": oldobs[i],
                "mask": oldmask[i],
                "pi": oldpi[i],
                "z": float(oldz[i]),
                "key": meta["key"],
                "side": meta["side"],
                "source": "retention",
                "danger": False,
                "aux": None,
                "weight": 1.0,
            }
        )
    # Earlier replay components take precedence over generic retention rows.
    unique = {}
    for r in training:
        unique.setdefault(r["key"], r)
    training = list(unique.values())
    np.savez_compressed(
        OUT / "training_corpus.npz",
        observations=np.stack([r["obs"] for r in training]),
        masks=np.stack([r["mask"] for r in training]),
        policies=np.stack([r["pi"] for r in training]),
        outcomes=np.array([r["z"] for r in training], np.float32),
        metadata=np.array(
            [
                json.dumps({k: v for k, v in r.items() if k not in ("obs", "mask", "pi", "z")})
                for r in training
            ]
        ),
    )
    return training


def metric(model, rows):
    # Existing held-out metric helper expects only observation/mask/pi/z.
    base = metrics(model, rows)
    model.eval()
    with torch.no_grad():
        p, v = model(torch.from_numpy(np.stack([r["obs"] for r in rows])))
        mask = torch.from_numpy(np.stack([r["mask"] for r in rows]))
        pi = torch.from_numpy(np.stack([r["pi"] for r in rows]))
        z = torch.tensor([r["z"] for r in rows])
        ranked = p.masked_fill(~mask, -1e4).topk(3, 1).indices
        base["top3_teacher_agreement"] = float(
            (ranked == pi.argmax(1)[:, None]).any(1).float().mean()
        )
        base["value_mse"] = float(((v - z) ** 2).mean())
        ids = [i for i, r in enumerate(rows) if r["danger"]]
        base["kernel_danger_calibration"] = {
            "n": len(ids),
            "mean_value": float(v[ids].mean()) if ids else None,
            "mean_target": float(z[ids].mean()) if ids else None,
        }
    return base


def fit(name, rows):
    torch.manual_seed(TRAINING_SEED)
    np.random.seed(TRAINING_SEED)
    model = initial(TRAINING_SEED)
    initial_model = initial(TRAINING_SEED)
    x = np.load(ART / "hard_states.npz")["observations"][:16]
    ev = OnnxEvaluator(ART / "champion_before_replay_training.onnx")
    with torch.no_grad():
        p, v = initial_model(torch.from_numpy(x))
    po, vo = ev(x)
    np.testing.assert_allclose(p.numpy(), po, atol=1e-5)
    np.testing.assert_allclose(v.numpy(), vo, atol=1e-5)
    assert sum(p.numel() for p in model.parameters()) == 709506
    aux = nn.Linear(128, 1) if name == "C" else None
    train, valid = split_by_state(rows)
    opt = torch.optim.AdamW(
        list(model.parameters()) + (list(aux.parameters()) if aux else []),
        lr=1e-4,
        weight_decay=1e-4,
    )
    sampler = ReplaySampler(train, name)
    logs = []
    for epoch in range(EPOCHS):
        losses = train_epoch(model, aux, opt, sampler)
        logs.append({"epoch": epoch + 1, **losses})
        print("train", name, logs[-1], flush=True)
    report = {
        "candidate": name,
        "initial_sha256": hashlib.sha256(
            (ART / "champion_before_replay_training.onnx").read_bytes()
        ).hexdigest(),
        "parameters": 709506,
        "architecture": "unchanged TournamentNet",
        "epochs": logs,
        "sampling_counts": dict(sampler.counts),
        "source_counts": dict(Counter(r["source"] for r in rows)),
        "heldout": metric(model, valid),
        "heldout_rule": "canonical state hash modulo ten, disjoint exact states",
        "auxiliary_exported": False,
        "controls": "same initial weights, optimizer, update budget and source mixture; B/C weight dangerous loss samples; C adds 0.2 auxiliary BCE",
    }
    save_candidate(name, model, report)
    return report


def save_candidate(name, model, report):
    """Archive previous bytes before exporting a newly trained candidate."""
    archive = OUT / "previous_candidates"
    archive.mkdir(exist_ok=True)
    path = ART / f"candidate_{name}.onnx"
    if path.exists():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        saved = archive / f"candidate_{name}_{digest[:12]}.onnx"
        if not saved.exists():
            shutil.copyfile(path, saved)
        else:
            assert saved.read_bytes() == path.read_bytes()
    export(model, path)
    torch.save(model.state_dict(), OUT / f"candidate_{name}.pt")
    report["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / f"candidate_{name}_training.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    rows = build()
    # Correct the distinction between trainable parameters and exported
    # initializer elements (the latter includes fixed buffers/constants).
    p = ART / "champion_before_replay_training.json"
    frozen = json.loads(p.read_text())
    frozen["initializer_elements"] = frozen.pop("parameter_count")
    frozen["parameter_count"] = 709506
    p.write_text(json.dumps(frozen, indent=2))
    for name in "ABC":
        fit(name, rows)
    print("COMPLETE three controlled replay candidates", flush=True)
