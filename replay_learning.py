"""Replay sampling and losses, independent of game simulation and model export."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

TRAINING_SEED = 27001
BATCH_SIZE = 128
EPOCHS = 12
STEPS_PER_EPOCH = 24
AUXILIARY_WEIGHT = 0.2
SOURCES = ("standard", "loss", "counterfactual", "win", "retention")
SOURCE_PROBABILITIES = np.array([0.30, 0.25, 0.20, 0.15, 0.10])


def split_by_state(rows):
    """Keep the historical hash split so existing held-out states remain held out."""
    training, validation = [], []
    for row in rows:
        destination = validation if int(row["key"][:8], 16) % 10 == 0 else training
        destination.append(row)
    if not training or not validation:
        raise ValueError("Replay training requires nonempty training and validation sets")
    return training, validation


class ReplaySampler:
    """Preserve source mixture, alternating side preference and seeded draw order."""

    def __init__(self, rows, candidate, seed=TRAINING_SEED):
        self.rows = rows
        self.candidate = candidate
        self.rng = np.random.default_rng(seed)
        self.counts = Counter()
        self.groups = defaultdict(list)
        for index, row in enumerate(rows):
            self.groups[row["source"], row["side"]].append(index)
        missing = [source for source in SOURCES if not any(s == source for s, _ in self.groups)]
        if missing:
            raise ValueError(f"Missing replay sources: {', '.join(missing)}")

    def sample(self, size=BATCH_SIZE):
        batch = []
        for position in range(size):
            source = self.rng.choice(SOURCES, p=SOURCE_PROBABILITIES)
            side = ("CYAN", "MAGENTA")[position % 2]
            other = "MAGENTA" if side == "CYAN" else "CYAN"
            group = self.groups.get((source, side)) or self.groups[source, other]
            weights = np.array(
                [
                    self.rows[index]["weight"]
                    if self.candidate != "A" and source == "loss"
                    else 1.0
                    for index in group
                ]
            )
            weights /= weights.sum()
            row = self.rows[int(self.rng.choice(group, p=weights))]
            batch.append(row)
            self.counts[f"{source}:{row['side']}"] += 1
        return batch


@dataclass(frozen=True)
class Losses:
    policy: torch.Tensor
    value: torch.Tensor
    auxiliary: torch.Tensor

    @property
    def total(self):
        return self.policy + self.value + AUXILIARY_WEIGHT * self.auxiliary


def batch_losses(model, auxiliary_head, batch):
    observations = torch.from_numpy(np.stack([row["obs"] for row in batch]))
    legal_mask = torch.from_numpy(np.stack([row["mask"] for row in batch]))
    target_policy = torch.from_numpy(np.stack([row["pi"] for row in batch]))
    target_value = torch.tensor([row["z"] for row in batch], dtype=torch.float32)
    logits, values = model(observations)
    log_policy = torch.log_softmax(logits.masked_fill(~legal_mask, -1e4), 1)
    policy_loss = -(target_policy * log_policy).sum(1).mean()
    value_loss = ((values - target_value) ** 2).mean()
    auxiliary_loss = torch.tensor(0.0)
    if auxiliary_head is not None:
        known = [index for index, row in enumerate(batch) if row["aux"] is not None]
        if known:
            features = torch.cat(
                [model.trunk(observations[known]), model.spatial(observations[known])], 1
            )
            auxiliary_loss = nn.functional.binary_cross_entropy_with_logits(
                auxiliary_head(features).squeeze(1),
                torch.tensor([batch[index]["aux"] for index in known]),
            )
    return Losses(policy_loss, value_loss, auxiliary_loss)


def train_epoch(model, auxiliary_head, optimizer, sampler, steps=STEPS_PER_EPOCH):
    model.train()
    totals = np.zeros(3)
    for _ in range(steps):
        losses = batch_losses(model, auxiliary_head, sampler.sample())
        optimizer.zero_grad()
        losses.total.backward()
        # Preserve the experiment's clipping scope: auxiliary parameters are excluded.
        nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()
        totals += [losses.policy.item(), losses.value.item(), losses.auxiliary.item()]
    return {
        name: float(value)
        for name, value in zip(("policy_loss", "value_loss", "aux_loss"), totals / steps)
    }
