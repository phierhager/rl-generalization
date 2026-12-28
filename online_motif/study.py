"""Discover repeated plans and test frozen composition with fresh rollouts."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.learning import Controller, PairedAudit, Representation, signature
from online_study.worlds import FAMILIES, ProtectedEpisodes, State, make_world


HORIZONS = (64, 128)
SEEDS = range(61000, 61256)
SMOKE_SEEDS = range(71000, 71001)
PROBE_BUDGET = AUDIT_BUDGET = 2048
REGIMES = ("stationary", "repeat_shift")
METHODS = ("original", "augmented")


class RepeatedShift:
    def __init__(self, base):
        self.base = base
        self.shifted = replace(base, flipped=True)
        self.interface = base.interface

    def observe(self, state):
        return self.base.observe(state)

    def advance(self, state, action, remaining):
        world = self.shifted if state.deliveries else self.base
        return world.advance(state, action, remaining)


@dataclass(frozen=True)
class Motif:
    anchor: int
    fallback: int
    first: int
    recipes: tuple

    def record(self):
        return dict(anchor=self.anchor, fallback=self.fallback, first=self.first, recipes=self.recipes)

    @classmethod
    def restore(cls, record):
        return cls(record["anchor"], record["fallback"], record["first"],
                   tuple((cue, tuple((action, tuple(outcome)) for action, outcome in segment))
                         for cue, segment in record["recipes"]))


def archive(episodes, interface, reference):
    """Use only completed, productive returns to the observed episode anchor."""
    evidence = defaultdict(Counter)
    shortest = defaultdict(dict)
    for episode in episodes:
        start = episode["observation"]
        segment = []
        for _, executed, outcome, _ in episode["steps"]:
            if executed == interface.fallback:
                break
            result = signature(outcome)
            segment.append((executed, result))
            first, opening = segment[0]
            key, cue = (start, first), opening[0]
            if len(segment) == 1:
                evidence[key][cue] += 1
            if outcome.reward > 0 and outcome.observation == start:
                previous = shortest[key].get(cue)
                if previous is None or len(segment) < len(previous):
                    shortest[key][cue] = tuple(segment)
                segment = []
    candidates = []
    for (anchor, first), recipes in shortest.items():
        counts = evidence[anchor, first]
        estimated = 0.0
        for cue, count in counts.items():
            script = recipes.get(cue)
            if script is None:
                value = reference
            else:
                value = min(1.0, interface.horizon // len(script) * script[-1][1][1])
            estimated += count * value / counts.total()
        candidates.append((Motif(anchor, interface.fallback, first, tuple(sorted(recipes.items()))), estimated))
    return max(candidates, key=lambda row: row[1], default=(None, reference))


def play(plan, observation, horizon, transition):
    """Use the same guarded executable plan in protected audits and exact scoring."""
    total = 0.0
    if isinstance(plan, Controller):
        context = plan.representation.start(observation)
        abort = False
        for remaining in range(horizon, 0, -1):
            action = plan.action(context, remaining, abort)
            outcome = transition(action, remaining)
            total += outcome.reward
            if outcome.done:
                break
            abort = abort or plan.contradiction(context, action, outcome)
            context = plan.representation.advance(context, action, outcome.observation)
    else:
        recipes = dict(plan.recipes)
        script = None
        position = 0
        abort = observation != plan.anchor
        minimum = min(map(len, recipes.values()))
        for remaining in range(horizon, 0, -1):
            new_segment = script is None
            if abort or (new_segment and remaining < minimum):
                action = plan.fallback
            else:
                action = plan.first if new_segment else script[position][0]
            outcome = transition(action, remaining)
            total += outcome.reward
            if outcome.done:
                break
            if new_segment:
                script = recipes.get(outcome.observation)
                position = 0
            if script is None or signature(outcome) != script[position][1] or len(script) - position > remaining:
                abort = True
                continue
            position += 1
            if position == len(script):
                script = None
    return min(total, 1.0)


def audit(plan, world, seed, budget):
    environment = ProtectedEpisodes(world, seed)
    reference = environment.interface.fallback
    horizon = environment.interface.horizon
    bank = PairedAudit(1)
    observations = []
    lower = 0.0
    while environment.spent + horizon + 3 <= budget:
        initial = environment.reset()
        candidate = play(plan, initial, horizon, lambda action, _: environment.step(action)[1])
        environment.reset()
        fallback = environment.step(reference)[1].reward
        bank.add(candidate, fallback)
        observations.append((candidate, fallback, environment.spent))
        lower = bank.positive_bound()
        if lower > 0:
            break
    return dict(bound=lower, pairs=observations, spent=environment.spent,
                blocked=environment.blocked, violations=environment.violations)


def freeze_case(family, horizon, seed, smoke):
    base = make_world(family, horizon, seed)
    root = f"motif-search:{family}:{horizon}:{seed}"
    protected = ProtectedEpisodes(base, f"probe:{root}")
    episodes = []
    learner = Interaction(protected, root, UNINFORMATIVE, "directed", episodes.append)
    learner.episode(2, "reference", learner.reference)
    learner.probe(192 if smoke else PROBE_BUDGET)
    nominal, forecast = learner.propose()
    motif, estimate = archive(episodes, protected.interface, learner.learner.reference)
    proposals = {"original": nominal.record()}
    forecasts = {"original": forecast["gain"] + learner.learner.reference}
    if motif is not None:
        proposals["motif"] = motif.record()
        forecasts["motif"] = estimate
    offered = {"original": "original", "augmented": max(forecasts, key=forecasts.get)}
    audits = {}
    for regime in REGIMES:
        world = base if regime == "stationary" else RepeatedShift(base)
        trial = {}
        for name in set(offered.values()):
            plan = nominal if name == "original" else motif
            trial[name] = audit(plan, world, f"audit:{root}", 384 if smoke else AUDIT_BUDGET)
        audits[regime] = trial
    return dict(family=family, horizon=horizon, seed=seed, probes=protected.spent,
                proposals=proposals, proposal_shas={name: identifier(data) for name, data in proposals.items()},
                forecasts=forecasts, offered=offered, audits=audits)


def exact_value(plan, world):
    values = []
    for mode in (0, 1):
        state = State(mode=mode)

        def transition(action, remaining):
            nonlocal state
            state, outcome = world.advance(state, action, remaining)
            return outcome

        values.append(play(plan, world.observe(state), world.interface.horizon, transition))
    return sum(values) / 2
