"""Check local controlled motion across changes to integer observation codes."""

from dataclasses import astuple, dataclass
from itertools import permutations
from math import gcd

import numpy as np

from wide_transfer import trailer_coordinate_development as plain


MODULUS_WINDOW, SHORTLIST = 192, 16
SEARCH_TRIGGER = .03


@dataclass(frozen=True)
class Affine:
    origin: int = 0
    inverse: int = 1
    modulus: int = 0

    def decode(self, values):
        return (values - self.origin) * self.inverse % self.modulus if self.modulus else values


@dataclass(frozen=True)
class Chart:
    radix: int
    seam: int
    encoding: Affine = Affine()

    def decode(self, values):
        return plain.Coordinates(self.radix, self.seam).decode(self.encoding.decode(values))

    def specification(self):
        return self.radix, self.seam, astuple(self.encoding)


def candidates(folds, cues, settlement):
    yield Affine()
    if len(cues) < 3:
        return
    cues = np.asarray(cues, dtype=np.int64)
    references = np.arange(len(cues))
    observed = np.unique(np.concatenate(tuple(fold[1][i] for fold in folds[:2] for i in (0, 2))))
    maximum = max(int(observed.max()), int(cues.max()), settlement)
    proposed = []
    for modulus in range(maximum + 1, maximum + 1 + MODULUS_WINDOW):
        for first, second in permutations(cues.tolist(), 2):
            step = (second - first) % modulus
            if gcd(step, modulus) != 1:
                continue
            encoding = Affine(first, pow(step, -1, modulus), modulus)
            if np.any(np.sort(encoding.decode(cues)) != references):
                continue
            lo, middle, hi = np.quantile(encoding.decode(observed), (.03, .50, .97))
            if middle < .5 * modulus:
                proposed.append(((hi - lo) / modulus, modulus, first, encoding))
    for *_, encoding in sorted(proposed, key=lambda item: item[:3])[:SHORTLIST]:
        yield encoding


def translated(folds, encoding):
    return [{h: (encoding.decode(before), actions, encoding.decode(after))
             for h, (before, actions, after) in fold.items()} for fold in folds]


def error(chart, folds, commands):
    errors = []
    for train, validation in (folds[:2], reversed(folds[:2])):
        model = plain.fit(chart, train[1], len(commands))
        if model is None:
            return float('inf')
        forecast, _, persistence = plain.diagnose(chart, model, validation[4], len(commands))
        errors.append(forecast / max(persistence, 1e-8))
    return max(errors)


def select(folds, commands, cues, settlement):
    options = []
    for encoding in candidates(folds, cues, settlement):
        chart = plain.search(translated(folds[:2], encoding), commands)
        if chart:
            joint = Chart(chart.radix, chart.seam, encoding)
            score = error(joint, folds, commands)
            if not encoding.modulus and score <= SEARCH_TRIGGER:
                return joint
            options.append((score, encoding.modulus, joint))
    return min(options, key=lambda item: item[:2])[-1] if options else None
