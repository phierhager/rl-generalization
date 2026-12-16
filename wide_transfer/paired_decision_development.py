"""Test whether randomized local return contrasts can improve a frozen controller."""

import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean, median_low

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.inventory_panel import FAMILY as INVENTORY, InventoryEpisodes
from wide_transfer.inventory_study import lock
from wide_transfer.program_bank_development import checked
from wide_transfer.replanning_fit import ReplanningFit, restore
from wide_transfer.replanning_panel import ReplanningEpisodes
from wide_transfer.spatial_search import view
from wide_transfer.stochastic_decisions import run
from wide_transfer.top_spin_support_ablation import checkpoint
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("original", "constant_intervention", "public_intervention")
WORLDS = {INVENTORY: InventoryEpisodes, "hungarian_rings": ReplanningEpisodes, "ball_in_cup": EnvelopeEpisodes}
REGIMES = ("stationary", "dynamics", "observation")
DRAWS = range(999020, 999026)
SHARDS = 2
PILOT = 6
RESETS = 24
MAX_PAIRS = 72
MAX_ALTERNATIVES = 4


class PublicContext:
    def __init__(self, representation):
        self.base = representation

    def start(self, observation):
        return self.base.start(observation), observation, None

    def advance(self, context, action, observation):
        base, previous, _ = context
        return self.base.advance(base, action, observation), observation, previous


class Intervention:
    def __init__(self, base, horizon, age, select):
        self.base, self.horizon, self.age, self.select = base, horizon, age, select
        self.representation = PublicContext(base.representation)
        self.guards, self.table, self.fallback = self, {}, base.fallback

    def action(self, context, remaining, abort=False):
        self.replaced = False
        if remaining == self.horizon:
            self.decision, self.command = None, None
        base, observation, previous = context
        proposed = self.base.action(base, remaining, abort)
        if abort or proposed == self.fallback or self.horizon - remaining != self.age:
            return proposed
        self.decision = observation, previous, proposed
        alternative = self.select(self.decision)
        self.command = proposed if alternative is None else alternative
        self.replaced = self.command != proposed
        return self.command

    def get(self, key):
        context, action = key
        return None if self.replaced else self.base.guards.get((context[0], action))


@dataclass(frozen=True)
class Contrast:
    context: tuple
    difference: float


def categorical_similarity(left, right):
    if left == right:
        return 1.0
    first, second = view(left), view(right)
    if first is None or second is None or first.shape != second.shape:
        return 0.25
    return 0.25 + 0.75 * float((first == second).mean()) ** 4


def similarity(left, right, signs):
    a, a_previous, a_command = left
    b, b_previous, b_command = right
    if a_command != b_command:
        return 0.0
    if not signs:
        return categorical_similarity(a, b) * categorical_similarity(a_previous, b_previous)
    mask = (1 << signs) - 1
    mismatch = ((a ^ b) & mask).bit_count() / signs
    if a_previous is not None and b_previous is not None:
        mismatch += ((a_previous ^ b_previous) & mask).bit_count() / signs
    return (1 - mismatch / 2) ** 4


def estimate(samples, context, signs, public):
    if not samples:
        return 0.0
    weights = [similarity(context, sample.context, signs) if public else 1.0 for sample in samples]
    return sum(weight * sample.difference for weight, sample in zip(weights, samples, strict=True)) / (2 + sum(weights))


def chooser(options, samples, signs, public):
    def choose(context):
        choice, margin = None, 0.0
        for action in options:
            candidate = min(estimate(fold[action], context, signs, public) for fold in samples)
            if candidate > margin:
                choice, margin = action, candidate
        return choice

    return choose


def original(_):
    return None


def execute(make, family, mode, source, record, age, choose):
    world = make(family, mode, 0, source)
    try:
        interface = world.interface
        control = Intervention(restore(record, interface.horizon), interface.horizon, age, choose)
        trace = episode(CheckedTrials(world), interface.horizon + 1, DeadlineController(control))
        if world.blocked:
            raise ValueError("a decision probe left the protected action catalogue")
        return trace, control.decision, control.command, world.spent
    finally:
        world.close()


def match(left, right, age):
    first, first_context, _, _ = left
    second, second_context, _, _ = right
    if (first.observation != second.observation or first.trace[:age] != second.trace[:age]
            or first_context != second_context):
        raise ValueError("paired probes diverged before the randomized command")


def assess(make, family, mode, seed, record, age, choose):
    world = make(family, mode, 0, f"checking:{seed}")
    try:
        horizon = world.interface.horizon
        control = Intervention(restore(record, horizon), horizon, age, choose)
        return checked(world, DeadlineController(control))
    finally:
        world.close()


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"paired-decision:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    training = make(family, mode, switch, f"training:{seed}")
    try:
        learned = run(training, f"learner:{seed}", TOTAL, fit_factory=partial(ReplanningFit, previous={}, archives={}))
        if learned["spent"] != TOTAL or learned["blocked"] or not training.interface.can_preserve_retreat:
            raise ValueError("invalid protected source run")
        interface = training.interface
        key, _ = checkpoint(learned, mode, switch)
        record = learned["records"].get(key)
    finally:
        training.close()

    floor, horizon = interface.fixed_retreat, interface.horizon
    row = dict(family=family, regime=mode, draw=draw, source_release=record is not None, alternatives=0,
               age=None, probe_pairs=0, eligible_pairs=0, pilot_interactions=0, probe_interactions=0,
               changed=0.0, value=floor, released=floor, approved=False, hindsight=floor)
    if record is None:
        for arm in ARMS:
            yield dict(row, arm=arm)
        return

    pilot = [execute(make, family, mode, f"pilot:{seed}:{index}", record, -1, original) for index in range(PILOT)]
    lengths = [sum(command != interface.fallback for _, command, _ in trace.trace) for trace, _, _, _ in pilot]
    age = min(horizon - 2, max(0, median_low(lengths) // 2))
    rng = Random(f"assignment:{seed}")
    pilot_steps = sum(steps for _, _, _, steps in pilot)
    count = min(MAX_PAIRS, (BUDGET.fit - pilot_steps) // (2 * (horizon + 1)))
    catalogue = sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback})
    if not catalogue:
        raise ValueError("the protected intervention requires an available nonretreat command")
    options = tuple(rng.sample(catalogue, min(len(catalogue), MAX_ALTERNATIVES, max(1, count // 6))))
    samples = tuple({action: [] for action in options} for _ in range(2))
    assignments = [rng.sample(options, len(options)) for _ in samples]
    probe_steps = 0
    for index in range(count):
        source = f"experiment:{seed}:{index}"
        fold = index % len(samples)
        position = (index // len(samples)) % len(options)
        if position == 0:
            rng.shuffle(assignments[fold])
        action = assignments[fold][position]
        left = execute(make, family, mode, source, record, age, original)
        right = execute(make, family, mode, source, record, age, lambda _context: action)
        match(left, right, age)
        probe_steps += left[3] + right[3]
        if left[1] is not None:
            samples[fold][action].append(Contrast(left[1], right[0].returned - left[0].returned))
    if pilot_steps + probe_steps > BUDGET.fit:
        raise ValueError("decision probes exceeded the shared fitting cap")
    eligible = sum(len(examples) for fold in samples for examples in fold.values())
    row.update(alternatives=len(options), age=age, probe_pairs=count, eligible_pairs=eligible,
               pilot_interactions=pilot_steps, probe_interactions=probe_steps)

    independent = []
    for index in range(RESETS):
        source = f"scoring:{seed}:{index}"
        anchor = execute(make, family, mode, source, record, age, original)
        variants = {None: anchor}
        if anchor[1] is not None:
            for action in options:
                variant = execute(make, family, mode, source, record, age, lambda _context: action)
                match(anchor, variant, age)
                variants[action] = variant
        independent.append(variants)
    hindsight = mean(max(result[0].returned for result in bank.values()) for bank in independent)
    policies = (original, chooser(options, samples, interface.features, False), chooser(options, samples, interface.features, True))
    for arm, choose in zip(ARMS, policies, strict=True):
        decisions = [bank[choose(bank[None][1])] if bank[None][1] is not None else bank[None]
                     for bank in independent]
        value = mean(result[0].returned for result in decisions)
        approved = assess(make, family, mode, seed, record, age, choose)
        yield dict(row, arm=arm, value=value, released=value if approved else floor, approved=approved,
                   changed=mean(result[2] != bank[None][2] for result, bank in zip(decisions, independent, strict=True)),
                   hindsight=hindsight)


def study(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              source_releases=sum(row["source_release"] for row in group), approved=sum(row["approved"] for row in group),
                              **{field: mean(row[field] for row in group) for field in
                                 ("probe_pairs", "eligible_pairs", "changed", "value", "released", "hindsight")}))
    write_csv(output / "paired-decision.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
