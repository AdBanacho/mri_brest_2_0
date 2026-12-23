"""Seeded training batches: shuffled, or balanced over collections (``batch_sampling``)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterator, Sequence

import numpy as np
from torch.utils.data import Sampler


def _rng(seed: int, *parts: int) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, *(int(p) for p in parts)])


class EpochBatchSampler(Sampler):
    """Yields batches of ``(item index, epoch, draw)``; ``draw`` counts the earlier draws of the item in this epoch
    (0 = first). The dataset can thus seed its augmentation per item, epoch and draw in any DataLoader worker: the
    triples are made in the main process. The epoch advances with every pass."""

    def __init__(self, n_items: int, batch_size: int, seed: int):
        if n_items < 1 or batch_size < 1:
            raise ValueError("a batch sampler needs items and a positive batch size")
        self.n_items, self.batch_size, self.seed = int(n_items), int(batch_size), int(seed)
        self.epoch = 0

    def batches(self, epoch: int) -> list[list[int]]:
        order = _rng(self.seed, epoch).permutation(self.n_items).tolist()
        out = [order[i:i + self.batch_size] for i in range(0, self.n_items, self.batch_size)]
        if len(out) > 1 and len(out[-1]) == 1 and self.batch_size > 1:
            out.pop()      # one sample cannot pass BatchNorm in training mode (same rule as the legacy branch)
        return out

    def __iter__(self) -> Iterator[list[tuple[int, int, int]]]:
        epoch, self.epoch = self.epoch, self.epoch + 1
        drawn: Counter[int] = Counter()
        for batch in self.batches(epoch):
            entries = []
            for i in batch:
                entries.append((i, epoch, drawn[i]))
                drawn[i] += 1
            yield entries

    def __len__(self) -> int:
        return len(self.batches(0))

    def describe(self) -> dict[str, Any]:
        return {"mode": "shuffle", "batch_size": self.batch_size, "batches_per_epoch": len(self)}


class BalancedGroupBatchSampler(EpochBatchSampler):
    """Every batch draws its slots from the groups in equal proportion.

    ``batch_size // G`` slots per group; the remaining slots rotate over the groups, so over any ``G`` consecutive
    batches every group gets the same number. Inside a group the items are drawn from reshuffled passes (without
    replacement inside a pass): small groups are repeated within an epoch, large ones are subsampled. An epoch has
    ``ceil(n_items / batch_size)`` full batches."""

    def __init__(self, groups: Sequence[str], batch_size: int, seed: int):
        super().__init__(len(groups), batch_size, seed)
        values = np.asarray(groups).astype(str)
        self.names = sorted(set(values))
        self.members = {g: np.flatnonzero(values == g) for g in self.names}

    def batches(self, epoch: int) -> list[list[int]]:
        g = len(self.names)
        rngs = [_rng(self.seed, epoch, 1 + k) for k in range(g)]
        streams: list[list[int]] = [[] for _ in range(g)]
        order_rng = _rng(self.seed, epoch)
        start = int(order_rng.integers(g))
        base, rest = divmod(self.batch_size, g)
        out = []
        for _ in range(-(-self.n_items // self.batch_size)):
            slots = np.full(g, base)
            slots[(start + np.arange(rest)) % g] += 1
            start = (start + rest) % g
            batch: list[int] = []
            for k, name in enumerate(self.names):
                for _ in range(int(slots[k])):
                    if not streams[k]:
                        streams[k] = rngs[k].permutation(self.members[name]).tolist()
                    batch.append(streams[k].pop())
            out.append([batch[i] for i in order_rng.permutation(len(batch))])
        return out

    def describe(self) -> dict[str, Any]:
        """Counts, share and relative weight of every group (weight 1 = as often as under plain shuffling)."""
        n, g = self.n_items, len(self.names)
        return {"mode": "balanced", "batch_size": self.batch_size, "batches_per_epoch": len(self),
                "groups": {name: {"items": int(len(m)), "share_of_items": round(len(m) / n, 6),
                                  "share_of_draws": round(1 / g, 6), "sampling_weight": round(n / (g * len(m)), 6),
                                  "draws_per_item_and_epoch": round(len(self) * self.batch_size / (g * len(m)), 6)}
                           for name, m in self.members.items()}}


__all__ = ["BalancedGroupBatchSampler", "EpochBatchSampler"]
