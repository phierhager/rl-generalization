"""Locate released gains that depend on leaving the initial public support."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_panel import FeedbackEpisodes
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.certified_marker_memory import MarkerMemoryFit, restore as restore_feedback
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_learner import ARMS as MONITORS, restore, run
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import expose_public
from wide_transfer.support_timing_development import RecordPairs
from wide_transfer.top_spin_support_ablation import checkpoint
from wide_transfer.transport_learner import CheckedTrials


WORLDS = dict.fromkeys(("bin_pack", "breakout", "fish_swim"), LiveResponseEpisodes)
WORLDS.update(dict.fromkeys(("space_invaders", "insert_peg", "search_and_rescue"), FeedbackEpisodes))
REFERENCES = ("any_missing", "unseen_observation", "unseen_action")
ARMS = ("released", *REFERENCES, *(f"clock_{reference}" for reference in REFERENCES))
DRAWS = range(1047000, 1047008)
SHARDS = 4
CALIBRATION_RESETS = ASSESSMENT_RESETS = 32


class InitialSupport(RecordPairs):
    @property
    def task(self):
        return self.world.task

    def known_pairs(self):
        result = defaultdict(set)
        for tick, observation, action in self.history:
            if tick >= BUDGET.fit:
                break
            result[observation].add(action)
        return result


def opportunities(trial, support, fallback):
    observation = trial.observation
    cuts = [None, None, None]
    exposure = [0, 0, 0]
    length = 0
    for age, (_, action, outcome) in enumerate(trial.trace):
        if action == fallback:
            break
        length += 1
        known = support.get(int(observation))
        if known is None or action not in known:
            kind = 1 if known is None else 2
            for category in (0, kind):
                exposure[category] += 1
                if cuts[category] is None:
                    cuts[category] = age
        observation = outcome.observation
    return tuple(cuts), tuple(exposure), length


def paths(make, family, mode, seed, record, feedback, resets):
    source = make(family, mode, 0, seed)
    try:
        if feedback and source.interface.features:
            expose_public(source)
        world = CheckedTrials(source)
        cap = world.interface.horizon + 1
        policy = (restore_feedback if feedback else restore)(record, cap - 1)
        trials = [episode(world, world.spent + cap, policy) for _ in range(resets)]
        if source.blocked:
            raise ValueError("the support comparison left the registered protected interface")
        return trials
    finally:
        source.close()


def case(family, mode, draw):
    seed = f"external-support:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    make = WORLDS[family]
    source = make(family, mode, switch, f"training:{seed}")
    feedback = make is FeedbackEpisodes
    try:
        world = InitialSupport(source)
        if feedback:
            learner = with_memory(world, f"learner:{seed}", TOTAL, MarkerMemoryFit, restore_feedback)
        else:
            learner = run(world, f"learner:{seed}", TOTAL, MONITORS[1])
        if learner["spent"] != TOTAL or learner["blocked"]:
            raise ValueError("the learner exceeded its registered time or action limits")
        key, release = checkpoint(learner, mode, switch)
        floor, fallback = world.interface.fixed_retreat, world.interface.fallback
        support = world.known_pairs()
    finally:
        source.close()

    base = dict(family=family, regime=mode, draw=draw, released=key is not None, release_time=release,
                observed_pairs=sum(len(actions) for actions in support.values()), observed_tokens=len(support))
    if key is None:
        for arm in ARMS:
            yield dict(base, arm=arm, value=floor, cuts=0, proposed_cuts=0, mean_age=None, decisions=0, missing=0)
        return

    record = learner["records"][key]
    calibration = paths(make, family, mode, f"calibration:{seed}", record, feedback, CALIBRATION_RESETS)
    ages = list(zip(*(opportunities(trial, support, fallback)[0] for trial in calibration), strict=True))
    rng = Random(f"support-clock:{seed}")
    tests = paths(make, family, mode, f"assessment:{seed}", record, feedback, ASSESSMENT_RESETS)
    measured = [opportunities(trial, support, fallback) for trial in tests]
    decisions = sum(length for _, _, length in measured)
    numbers = [sum(masses[index] for _, masses, _ in measured) for index in range(len(REFERENCES))]
    yield dict(base, arm="released", value=mean(trial.returned for trial in tests), cuts=0,
               proposed_cuts=0, mean_age=None, decisions=decisions, missing=numbers[0])
    for index, reference in enumerate(REFERENCES):
        actual = [first[index] for first, _, _ in measured]
        for arm, schedule in ((reference, actual), (f"clock_{reference}", [rng.choice(ages[index]) for _ in tests])):
            # Returns are terminal. A retreat at a live command leaves its entire prefix unchanged.
            cuts = [age is not None and age < length for age, (_, _, length) in zip(schedule, measured, strict=True)]
            times = [age for age, cut in zip(schedule, cuts, strict=True) if cut]
            values = [floor if cut else trial.returned for cut, trial in zip(cuts, tests, strict=True)]
            yield dict(base, arm=arm, value=mean(values), cuts=sum(cuts),
                       proposed_cuts=sum(age is not None for age in schedule), mean_age=mean(times) if times else None,
                       decisions=decisions, missing=numbers[index])


def study(family, shard, output):
    lock_live()
    lock_feedback()
    rows = [r for draw, mode in product(DRAWS[shard::SHARDS], REGIMES) for r in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), value=mean(r["value"] for r in group),
                          **{field: sum(r[field] for r in group) for field in
                             ("released", "cuts", "proposed_cuts", "decisions", "missing")}))
    write_csv(output / "external-support.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
