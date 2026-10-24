"""Read and write the shared teacher dataset without importing training code."""

import hashlib
import json

import numpy as np


def state_digest(observation, side, round_number, actions_left):
    """Historical training identity; intentionally excludes oracle terminal flags."""
    context = f"{side}:{round_number}:{actions_left}".encode()
    return hashlib.sha256(observation.tobytes() + context).hexdigest()


def load_rows(path):
    with np.load(path, allow_pickle=False) as dataset:
        rows = []
        for index, encoded_metadata in enumerate(dataset["metadata"]):
            metadata = json.loads(str(encoded_metadata))
            rows.append(
                {
                    "obs": dataset["observations"][index],
                    "mask": dataset["legal_masks"][index],
                    "pi": dataset["policies"][index],
                    "z": float(dataset["outcomes"][index]),
                    "meta": metadata["meta"],
                    "extra": metadata["extra"],
                }
            )
    return rows


def save_rows(path, rows):
    np.savez_compressed(
        path,
        observations=np.stack([row["obs"] for row in rows]),
        legal_masks=np.stack([row["mask"] for row in rows]),
        policies=np.stack([row["pi"] for row in rows]),
        outcomes=np.array([row["z"] for row in rows], np.float32),
        metadata=np.array(
            [json.dumps({"meta": row["meta"], "extra": row["extra"]}) for row in rows]
        ),
    )
