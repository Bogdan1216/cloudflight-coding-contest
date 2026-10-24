import numpy as np
import pytest
import torch
from torch import nn

from replay_dataset import load_rows, save_rows, state_digest
from replay_learning import ReplaySampler, batch_losses, split_by_state


def test_teacher_roundtrip_preserves_targets_and_metadata(tmp_path):
    observation = np.zeros((16, 8, 8), dtype=np.float32)
    mask = np.zeros(4096, dtype=bool)
    mask[17] = True
    policy = mask.astype(np.float32)
    original = {
        "obs": observation,
        "mask": mask,
        "pi": policy,
        "z": -1.0,
        "meta": {"side": "MAGENTA", "round": 8, "actions_left": 1},
        "extra": {"aux_kernel_death": True},
    }
    path = tmp_path / "teachers.npz"
    save_rows(path, [original])
    (restored,) = load_rows(path)
    for key in ("obs", "mask", "pi"):
        np.testing.assert_array_equal(restored[key], original[key])
        assert restored[key].dtype == original[key].dtype
    for key in ("z", "meta", "extra"):
        assert restored[key] == original[key]


def test_state_identity_and_split_keep_exact_duplicate_states_together():
    observation = np.zeros((16, 8, 8), dtype=np.float32)
    digest = state_digest(observation, "CYAN", 1, 2)
    assert digest != state_digest(observation, "MAGENTA", 1, 2)
    assert digest != state_digest(observation, "CYAN", 1, 1)
    rows = [{"key": f"{index:08x}"} for index in range(20)]
    rows.append(rows[0].copy())
    training, validation = split_by_state(rows)
    assert {row["key"] for row in training}.isdisjoint(row["key"] for row in validation)
    assert len(validation) == 3
    with pytest.raises(ValueError, match="nonempty"):
        split_by_state([rows[0]])


def test_sampler_alternates_sides_when_each_source_has_both():
    rows = [
        {"source": source, "side": side, "weight": 1.0}
        for source in ("standard", "loss", "counterfactual", "win", "retention")
        for side in ("CYAN", "MAGENTA")
    ]
    sampler = ReplaySampler(rows, "A")
    batch = sampler.sample(128)
    assert [row["side"] for row in batch] == ["CYAN", "MAGENTA"] * 64
    assert sum(sampler.counts.values()) == 128
    with pytest.raises(ValueError, match="Missing replay sources"):
        ReplaySampler(rows[:2], "A")


class FixedEvaluator(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([[0.0, 1.0, 1000.0]]))
        self.value = nn.Parameter(torch.tensor([0.25]))

    def forward(self, observations):
        return self.logits, self.value


def test_illegal_logits_receive_no_policy_gradient():
    model = FixedEvaluator()
    row = {
        "obs": np.zeros((16, 8, 8), np.float32),
        "mask": np.array([True, True, False]),
        "pi": np.array([0.0, 1.0, 0.0], np.float32),
        "z": -1.0,
        "aux": None,
    }
    losses = batch_losses(model, None, [row])
    assert losses.policy.item() == pytest.approx(0.31326166)
    assert losses.value.item() == pytest.approx(1.5625)
    assert losses.auxiliary.item() == 0
    losses.total.backward()
    assert model.logits.grad[0, 2].item() == 0
    assert model.logits.grad[0, 1].item() < 0
