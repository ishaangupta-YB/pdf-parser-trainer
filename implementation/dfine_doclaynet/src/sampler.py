"""Class-balancing samplers.

AuthorRepeatSampler  [FROM_VIDEO] repeat a page 3x if it contains any class in RARE.
    On-screen code: RARE = {Footnote, Formula, Title, Table}; HF model card text: Footnote, Formula, Title.
    The card text is what produced the released weights, so it is our default for reproduction.
RepeatFactorSampler  LVIS repeat-factor sampling (Gupta et al. 2019, arXiv 1908.03195, §3/Eq. 1):
    f_c = fraction of images containing class c
    r_c = max(1, sqrt(t / f_c))
    r_i = max_{c in image i} r_c, with stochastic rounding each epoch.
    [ASSUMPTION] t ~ 0.1-0.3 for an 11-class dataset (LVIS uses 0.001 for 1,203 classes);
    print the resulting epoch size and per-class exposure before training.
"""
from __future__ import annotations

import math
import random
from collections import Counter

from torch.utils.data import Sampler

from common import CLASS_NAMES


class AuthorRepeatSampler(Sampler[int]):
    def __init__(self, classes_per_image, rare_names=("Footnote", "Formula", "Title"), repeat=3, seed=0):
        rare = {CLASS_NAMES.index(n) for n in rare_names}
        self.indices = [i for i, cs in enumerate(classes_per_image) for _ in range(repeat if cs & rare else 1)]
        self.seed, self.epoch = seed, 0

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        idx = list(self.indices)
        random.Random(self.seed + self.epoch).shuffle(idx)
        return iter(idx)

    def __len__(self):
        return len(self.indices)


class RepeatFactorSampler(Sampler[int]):
    def __init__(self, classes_per_image, t=0.2, seed=0):
        n = len(classes_per_image)
        freq = Counter(c for cs in classes_per_image for c in cs)
        r_c = {c: max(1.0, math.sqrt(t / (freq[c] / n))) for c in freq}
        self.r = [max((r_c[c] for c in cs), default=1.0) for cs in classes_per_image]
        self.seed, self.epoch = seed, 0
        self.class_factors = {CLASS_NAMES[c]: round(v, 3) for c, v in sorted(r_c.items())}

    def set_epoch(self, e):
        self.epoch = e

    def _epoch_indices(self):
        rng = random.Random(self.seed + self.epoch)
        idx = []
        for i, r in enumerate(self.r):
            k = int(math.floor(r)) + (1 if rng.random() < r - math.floor(r) else 0)
            idx += [i] * k
        rng.shuffle(idx)
        return idx

    def __iter__(self):
        return iter(self._epoch_indices())

    def __len__(self):
        return int(round(sum(self.r)))


def describe(sampler, classes_per_image) -> str:
    """Per-class exposure per epoch (number of times a page with class c is seen)."""
    idx = list(iter(sampler))
    seen = Counter(c for i in idx for c in classes_per_image[i])
    base = Counter(c for cs in classes_per_image for c in cs)
    lines = [f"epoch size {len(idx)} (dataset {len(classes_per_image)})"]
    for c, name in enumerate(CLASS_NAMES):
        if base[c]:
            lines.append(f"  {name:15s} pages {base[c]:6d} -> seen {seen[c]:6d} ({seen[c] / base[c]:.2f}x)")
    return "\n".join(lines)
