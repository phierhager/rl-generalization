"""Measure when a current reference bound makes paired harm evidence more efficient."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import beta

from confirmatory.study import write_csv


SEED, REPEATS = 2310360, 8192
ALLOCATIONS = 128, 256, 512, 1024, 2048, 4096, 8192
TAIL, LIMIT = .05, .05


@dataclass(frozen=True)
class World:
    shared_harm: float
    candidate_only: float
    reference_only: float
    archived_cap: float
    current_cap: float | None

    @property
    def categories(self):
        hazards = self.shared_harm, self.candidate_only, self.reference_only
        return (*hazards, 1. - sum(hazards))


WORLDS = {
    'shared_ordinary': World(.04, .0, .0, .04, .04),
    'small_extra_harm': World(.04, .004, .0, .04, .04),
    'avoids_known_reference_harm': World(.038, .0, .025, .063, .063),
    'independent_harm': World(.0016, .0384, .0384, .04, .04),
    'unverified_shared_shift': World(.072, .0, .0, .04, None),
    'candidate_only_shift': World(.04, .032, .0, .04, .04),
}


def cp_upper(events, total, tail):
    total = np.broadcast_to(total, events.shape)
    bound = np.ones(events.shape)
    active = events < total
    bound[active] = beta.ppf(1.-tail, events[active]+1, total[active]-events[active])
    return bound


def cp_lower(events, total, tail):
    return 1.-cp_upper(np.broadcast_to(total, events.shape)-events, total, tail)


def signed_upper(candidate_only, reference_only, pairs, tail):
    """Bound discordance frequency and the sign distribution among discordances."""
    discordance = candidate_only + reference_only
    allocation = tail/3.
    frequency_low = cp_lower(discordance, pairs, allocation)
    frequency_high = cp_upper(discordance, pairs, allocation)
    positive_high = cp_upper(candidate_only, discordance, allocation)
    factor = 2.*positive_high - 1.
    return np.where(factor >= 0., frequency_high, frequency_low)*factor


def audits(world, random):
    pairs, candidate_extra = 0, np.zeros(REPEATS, dtype=int)
    counts = np.zeros((REPEATS, 4), dtype=int)
    true_harm = world.shared_harm + world.candidate_only
    for allocation in ALLOCATIONS:
        added = allocation//2 - pairs
        counts += random.multinomial(added, world.categories, size=REPEATS)
        candidate_extra += random.binomial(added, true_harm, size=REPEATS)
        pairs += added
        yield allocation, pairs, counts, candidate_extra


def world_results(world, random):
    true_harm = world.shared_harm + world.candidate_only
    for allocation, pairs, counts, candidate_extra in audits(world, random):
        common, excess, avoided, _ = counts.T
        direct = cp_upper(common+excess+candidate_extra, allocation, TAIL)
        signed = signed_upper(excess, avoided, pairs, TAIL)
        cached = world.archived_cap + signed
        if world.current_cap is None:
            supported = direct
            positive_only = direct
        else:
            supported = world.current_cap + signed
            positive_only = world.current_cap + cp_upper(excess, pairs, TAIL)
        estimated = cp_upper(common+avoided, pairs, TAIL/2) + signed_upper(excess, avoided, pairs, TAIL/2)
        for method, bound in (('direct', direct), ('cached_cap', cached), ('fresh_cap_added_harm', positive_only),
                              ('fresh_cap_signed', supported), ('estimate_current_reference', estimated)):
            released = int(np.count_nonzero(bound <= LIMIT))
            yield dict(method=method, rollouts=allocation, pairs=pairs, repeats=REPEATS,
                       true_reference_harm=world.shared_harm + world.reference_only,
                       true_candidate_harm=true_harm, archived_cap=world.archived_cap, current_cap=world.current_cap,
                       released=released, false_releases=released if true_harm > LIMIT else 0,
                       median_upper=float(np.median(np.clip(bound, 0., 1.))),
                       average_discordances=float(np.mean(excess+avoided)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    write_csv(args.output, [dict(world=name, **row) for name, world in WORLDS.items() for row in world_results(world, rng)])
