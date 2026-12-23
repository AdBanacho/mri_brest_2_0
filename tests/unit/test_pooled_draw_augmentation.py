"""``augmentation=light`` of repeated draws: a study drawn several times in one epoch is augmented differently each
time, and every draw is a function of (seed, epoch, item, draw) only. CPU, tiny arrays."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from mribreast import cli
from mribreast.contracts import FoldData
from mribreast.imaging.pooled_input import augment_light
from mribreast.models.multitask import CropDataset, FeatureDataset
from mribreast.models.samplers import BalancedGroupBatchSampler, EpochBatchSampler
from mribreast.protocol import splits
from tests.pooled_world import world_cfg, write_world

SEED = 11
GROUPS = ["DUKE"] * 20 + ["ISPY2"] * 9 + ["NACT"] * 3
#: first epoch of ``balanced()`` at commit a843708, before draws were counted
PINNED = [[22, 29, 13, 30, 28, 25, 15, 18], [12, 29, 4, 7, 30, 31, 20, 21],
          [31, 27, 30, 2, 31, 24, 6, 23], [26, 0, 28, 31, 27, 17, 16, 29]]


class ArraySource:
    """Stands in for ``PooledStudyInput``: 4 channels and a mask of a small random crop per item."""

    def __init__(self, image_dim="3d", slices=0):
        self.settings = SimpleNamespace(image_dim=image_dim)
        self.shape = (5, 4, 4, 4) if image_dim == "3d" else (5, 4, 4) + ((slices,) if slices else ())

    def load(self, item):
        return np.random.default_rng(item.number).random(self.shape, dtype=np.float32) + 0.5


def dataset(n=len(GROUPS), *, augment=True, image_dim="3d", per_slice=0, seed=SEED):
    items = [SimpleNamespace(number=i, mask_source="manual") for i in range(n)]
    return CropDataset(ArraySource(image_dim, per_slice), items, range(n), np.zeros((n, 1)), per_slice=per_slice,
                       augment=augment, seed=seed)


def balanced(seed=SEED):
    return BalancedGroupBatchSampler(GROUPS, batch_size=8, seed=seed)


def passes(loader, epochs):
    """Per epoch the list of ``(study, planes)`` in the order of the draws."""
    return [[(int(s), torch.cat([x, m]).numpy()) for b in loader for s, x, m in zip(b["study"], b["x"], b["mask"])]
            for _ in range(epochs)]


def assert_same(a, b):
    assert [[s for s, _ in e] for e in a] == [[s for s, _ in e] for e in b]
    for one, two in zip(a, b):
        for (_, x), (_, y) in zip(one, two):
            np.testing.assert_array_equal(x, y)


def by_study(epoch):
    out = defaultdict(list)
    for study, x in epoch:
        out[study].append(x)
    return out


def old_rule(ds, index, epoch):
    """The augmentation before draws were counted: seeded with (seed, epoch, item)."""
    position, which = divmod(index, max(1, ds.per_slice))
    data = ds.source.load(ds.items[position])
    data = data[..., which] if ds.per_slice else data
    axes = (1, 2) if ds.source.settings.image_dim == "2d" else (1, 2, 3)
    return augment_light(data, np.random.default_rng([ds.seed, epoch, index]), axes)


def test_repeated_draws_differ_and_the_first_is_unchanged():
    ds = dataset()
    epochs = passes(DataLoader(ds, batch_sampler=balanced()), 2)
    for number, epoch in enumerate(epochs):
        draws = by_study(epoch)
        assert min(len(draws[s]) for s in (29, 30, 31)) >= 3, "the small collection must be repeated in this test"
        for study, crops in draws.items():
            np.testing.assert_array_equal(crops[0], old_rule(ds, study, number))
            assert len({c.tobytes() for c in crops}) == len(crops), f"study {study}: identical repeats"
    assert not np.array_equal(by_study(epochs[0])[30][1], by_study(epochs[1])[30][1]), "epochs differ too"


def test_repeated_slices_of_the_2d_network_differ():
    ds = dataset(4, image_dim="2d", per_slice=3)
    sampler = BalancedGroupBatchSampler(np.repeat(["A", "A", "A", "B"], 3), batch_size=4, seed=SEED)
    drawn = [entry for batch in sampler for entry in batch]
    crops = defaultdict(list)
    for entry in drawn:
        out = ds[entry]
        crops[entry[0]].append(torch.cat([out["x"], out["mask"]]).numpy())
    assert max(map(len, crops.values())) > 1
    for index, values in crops.items():
        np.testing.assert_array_equal(values[0], old_rule(ds, index, 0))
        assert len({v.tobytes() for v in values}) == len(values)


def test_sampling_without_repeats_is_unchanged():
    ds = dataset(9)
    epochs = passes(DataLoader(ds, batch_sampler=EpochBatchSampler(9, 3, SEED)), 2)
    for number, epoch in enumerate(epochs):
        assert sorted(s for s, _ in epoch) == list(range(9))
        for study, crop in epoch:
            np.testing.assert_array_equal(crop, old_rule(ds, study, number))


def test_workers_and_prefetching_do_not_change_the_draws():
    reference = passes(DataLoader(dataset(), batch_sampler=balanced(), num_workers=0), 2)
    for prefetch in (1, 4):
        loader = DataLoader(dataset(), batch_sampler=balanced(), num_workers=2, prefetch_factor=prefetch)
        assert_same(reference, passes(loader, 2))


def test_restart_after_an_interruption_repeats_the_same_draws():
    """There is no mid-fit resume: an interrupted fold or ensemble member starts again at epoch 0 with new objects."""
    reference = passes(DataLoader(dataset(), batch_sampler=balanced()), 3)
    interrupted = DataLoader(dataset(), batch_sampler=balanced())
    passes(interrupted, 1)
    next(iter(interrupted))                                         # stopped inside the second epoch
    assert_same(reference, passes(DataLoader(dataset(), batch_sampler=balanced()), 3))
    later = balanced()
    later.epoch = 2                                                 # the draws of an epoch need no earlier epoch
    assert_same(reference[2:], passes(DataLoader(dataset(), batch_sampler=later), 1))


def test_fit_restarted_after_an_interruption_equals_an_uninterrupted_one(tmp_path, monkeypatch):
    """The real trainer, stopped in its second epoch and started again in the same directory."""
    cfg = world_cfg(write_world(tmp_path / "world"), epoch="2", augmentation="light",
                    batch_sampling="balanced_collection")
    cohort = cli.build_cohort(cfg)
    plan = splits.make_split_plan(cohort.frame, cfg)

    def fit(name):
        data = FoldData(1, splits.role_frame(plan, cohort.frame, 1, ("fit",)),
                        splits.role_frame(plan, cohort.frame, 1, ("calibration",)), 1, tmp_path / name)
        cli.build_trainers(cfg, cohort)["image"].fit(data)
        return torch.load(tmp_path / name / "best.ckpt", weights_only=True)["state_dict"], pd.read_csv(
            tmp_path / name / "history.csv")

    seen = []
    original = CropDataset.__getitem__

    def recording(self, index):
        if isinstance(index, tuple):
            seen.append(index)
        return original(self, index)

    def stopping(self, index):
        if isinstance(index, tuple) and index[1] == 1:
            raise RuntimeError("job killed")
        return original(self, index)

    monkeypatch.setattr(CropDataset, "__getitem__", recording)
    weights, history = fit("whole")
    assert {epoch for _, epoch, _ in seen} == {0, 1} and max(draw for *_, draw in seen) > 0
    monkeypatch.setattr(CropDataset, "__getitem__", stopping)
    with pytest.raises(RuntimeError, match="job killed"):
        fit("restarted")
    monkeypatch.setattr(CropDataset, "__getitem__", original)
    again, history_again = fit("restarted")
    pd.testing.assert_frame_equal(history, history_again)
    assert weights.keys() == again.keys() and all(torch.equal(weights[k], again[k]) for k in weights)


def test_choice_of_patients_is_pinned():
    """Item order of the balanced sampler as it was before draws were counted."""
    assert [[entry[0] for entry in b] for b in balanced()] == PINNED


def test_datasets_without_augmentation_ignore_the_draw():
    plain = dataset(3, augment=False)
    features = FeatureDataset(np.eye(3), range(3), np.zeros((3, 1)))
    for ds in (plain, features):
        torch.testing.assert_close(ds[1]["x"], ds[(1, 4, 2)]["x"], rtol=0, atol=0)
