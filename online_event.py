"""Compare protected exploration before and after a productive event."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from random import Random

from online_interventions import probe_episode
from online_motif.study import FAMILIES, HORIZONS, Motif, archive, play
from online_study.experiment import PROBE_REFRESH, Interaction, UNINFORMATIVE, identifier
from online_study.learning import Controller, PairedAudit, PlanningModel, signature
from online_study.worlds import ProtectedEpisodes, State, make_world


SEEDS = range(101000, 101256)
SMOKE_SEEDS = range(111000, 111001)
METHODS = ("continued", "after_event")
REGIMES = ("stationary", "response_change", "twin_good", "twin_bad")


@dataclass(frozen=True)
class EventWorld:
    base: object
    after: int

    @cached_property
    def shifted(self):
        return replace(self.base, flipped=True)

    @property
    def quota(self):
        return self.base.quota

    @property
    def horizon(self):
        return self.base.horizon

    @property
    def interface(self):
        return self.base.interface

    def observe(self, state):
        return self.base.observe(state)

    def advance(self, state, action, remaining):
        plant = self.shifted if state.deliveries >= self.after else self.base
        return plant.advance(state, action, remaining)


@lru_cache(maxsize=4)
def early_changes(family, horizon):
    rng = Random(f"event-study-strata:{family}:{horizon}")
    return frozenset(rng.sample(list(SEEDS), len(SEEDS) // 2))


def task(family, horizon, seed, regime):
    scenario = regime if regime.startswith("twin_") else "stationary"
    base = make_world(family, horizon, seed, scenario)
    if regime != "response_change":
        return base
    return EventWorld(base, 1 if seed in early_changes(family, horizon) else 3)


def event_segments(episodes, fallback):
    """Split observations at the events visible to both exploration rules."""
    segments = defaultdict(list)
    counters = defaultdict(Counter)
    for episode in episodes:
        if episode["role"] != "probe":
            continue
        phase = 0
        anchor = episode["observation"]
        steps = []
        for item in episode["steps"]:
            _, action, outcome, _ = item
            if action == fallback:
                break
            if not steps:
                counters[phase][anchor, action] += 1
            steps.append(item)
            if outcome.reward > 0:
                segments[phase].append(dict(observation=anchor, steps=steps))
                phase += 1
                anchor = outcome.observation
                steps = []
        if steps:
            segments[phase].append(dict(observation=anchor, steps=steps))
    return segments, counters


@dataclass(frozen=True)
class PhasePlan:
    fallback: int
    pooled: Motif
    by_phase: tuple[tuple[int, Motif], ...]

    def record(self):
        return dict(fallback=self.fallback, pooled=self.pooled.record(),
                    by_phase=[(phase, motif.record()) for phase, motif in self.by_phase])

    @classmethod
    def restore(cls, data):
        return cls(data["fallback"], Motif.restore(data["pooled"]),
                   tuple((phase, Motif.restore(motif)) for phase, motif in data["by_phase"]))


class Playback:
    def __init__(self, plan):
        self.plan = plan
        self.phase = 0
        self.recipe = None
        self.motif = None
        self.position = 0
        self.abort = False

    def action(self, observation, remaining):
        if self.abort:
            return self.plan.fallback
        if self.recipe is not None:
            return self.recipe[self.position][0]
        self.motif = next((motif for phase, motif in reversed(self.plan.by_phase) if phase <= self.phase),
                          self.plan.pooled)
        if observation != self.motif.anchor or remaining < min(len(script) for _, script in self.motif.recipes):
            self.abort = True
            return self.plan.fallback
        return self.motif.first

    def observe(self, outcome, remaining):
        if self.abort:
            return
        if self.recipe is None:
            self.recipe = dict(self.motif.recipes).get(outcome.observation)
            self.position = 0
        if (self.recipe is None or signature(outcome) != self.recipe[self.position][1]
                or len(self.recipe) - self.position > remaining):
            self.abort = True
            return
        self.position += 1
        if self.position == len(self.recipe):
            self.recipe = None
            self.phase += 1


def plans(episodes, interface, reference):
    pooled, estimate = archive(episodes, interface, reference)
    segments, counters = event_segments(episodes, interface.fallback)
    if pooled is None:
        return None, reference, counters
    by_phase = []
    forecast = []
    for phase, rows in sorted(segments.items()):
        separated, value = archive(rows, interface, reference)
        if separated is not None:
            by_phase.append((phase, separated))
            forecast.append(value)
    return PhasePlan(interface.fallback, pooled, tuple(by_phase)), min([estimate, *forecast]), counters


def phase_probe(learner, plan, target, counts, budget):
    environment = learner.environment
    interface = environment.interface
    if learner.probe_policy is None or environment.spent - learner.plan_epoch >= PROBE_REFRESH:
        model = PlanningModel(learner.learner.ranked()[0], learner.learner)
        learner.probe_policy = model.plan(probe="directed")
        learner.plan_epoch = environment.spent
    controller = learner.probe_policy
    start_budget = environment.spent
    start = observation = environment.reset()
    context = controller.representation.start(start)
    playback = Playback(plan)
    interventions = 0
    steps = []
    for remaining in range(interface.horizon, 0, -1):
        if environment.spent >= budget:
            break
        if playback.phase < target and not playback.abort:
            action = playback.action(observation, remaining)
        elif not playback.abort and not interventions:
            action = min(learner.active_actions, key=lambda a: counts[target][observation, a])
            interventions += 1
        else:
            action = controller.action(context, remaining)
        if action == interface.fallback:
            action = learner.rng.choice(learner.active_actions)
        executed, outcome = environment.step(action)
        steps.append((remaining, executed, outcome))
        if playback.phase < target:
            playback.observe(outcome, remaining)
        if outcome.done:
            break
        observation = outcome.observation
        context = controller.representation.advance(context, executed, observation)
    environment.truncate()
    learner.learner.learn(start, steps)
    learner.trace(dict(role="probe", observation=start, start_budget=start_budget,
                       steps=[(action, action, outcome, None) for _, action, outcome in steps]))
    return interventions


def execute(plan, observation, horizon, transition):
    if isinstance(plan, Controller):
        return play(plan, observation, horizon, transition)
    cursor = Playback(plan)
    reward = 0.0
    for remaining in range(horizon, 0, -1):
        outcome = transition(cursor.action(observation, remaining), remaining)
        reward += outcome.reward
        if outcome.done:
            break
        cursor.observe(outcome, remaining)
        observation = outcome.observation
    return min(reward, 1.0)


def audit(plan, world, seed, budget):
    environment = ProtectedEpisodes(world, seed)
    horizon = environment.interface.horizon
    bank = PairedAudit(1)
    pairs = []
    lower = 0.0
    while environment.spent + horizon + 3 <= budget:
        observation = environment.reset()
        value = execute(plan, observation, horizon, lambda action, _: environment.step(action)[1])
        environment.reset()
        reference = environment.step(environment.interface.fallback)[1].reward
        pairs.append((value, reference, environment.spent))
        bank.add(value, reference)
        lower = bank.positive_bound()
        if lower > 0:
            break
    return dict(bound=lower, pairs=pairs, spent=environment.spent, violations=environment.violations)


def collect(world, family, horizon, seed, method, smoke):
    initial, budget, confirm = (128, 256, 384) if smoke else (1024, 2048, 2048)
    root = f"event-study:{family}:{horizon}:{seed}"
    environment = ProtectedEpisodes(world, f"probe:{root}")
    episodes = []
    learner = Interaction(environment, root, UNINFORMATIVE, "directed", episodes.append)
    learner.episode(2, "reference", learner.reference)
    learner.probe(initial)
    shared = identifier(episodes)
    dedicated = 0
    if method == "continued":
        learner.probe(budget)
    else:
        while environment.spent < budget:
            plan, _, counts = plans(episodes, world.interface, learner.learner.reference)
            possible = []
            if plan is not None:
                by_phase = dict(plan.by_phase)
                cost = 0
                for phase in range(min(world.quota - 1, 4)):
                    supported = by_phase.get(phase)
                    if supported is None:
                        break
                    cost += min(len(script) for _, script in supported.recipes)
                    trials = sum(counts[phase + 1].values())
                    possible.append((1 / ((1 + trials) * (1 + cost / horizon)), phase + 1))
            if possible:
                _, target = max(possible)
                dedicated += phase_probe(learner, plan, target, counts, budget)
            else:
                probe_episode(learner, budget)
    model, forecast = learner.propose()
    phased, estimate, counts = plans(episodes, world.interface, learner.learner.reference)
    candidates = {"ordinary": model}
    scores = {"ordinary": forecast["gain"] + learner.learner.reference}
    if phased is not None:
        candidates["phased"] = phased
        scores["phased"] = estimate
    selected = max(scores, key=scores.get)
    records = {name: candidate.record() for name, candidate in candidates.items()}
    first_productive = next((item["start_budget"] + t + 2 for item in episodes if item["role"] == "probe"
                             for t, (_, _, outcome, _) in enumerate(item["steps"]) if outcome.reward > 0), None)
    return dict(prefix_sha=shared, candidates=records,
                candidate_sha={name: identifier(data) for name, data in records.items()},
                selected=selected, probe_steps=environment.spent, dedicated=dedicated,
                first_productive=first_productive,
                post_event=sum(sum(column.values()) for phase, column in counts.items() if phase > 0),
                contested=sorted(set(world.interface.deployment) - set(world.interface.protected)),
                audit=audit(candidates[selected], world, f"audit:{root}", confirm))


def freeze_case(family, horizon, seed, regime, smoke):
    world = task(family, horizon, seed, regime)
    arms = {method: collect(world, family, horizon, seed, method, smoke) for method in METHODS}
    if len({arm["prefix_sha"] for arm in arms.values()}) != 1:
        raise ValueError("methods received different protected prefixes")
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, arms=arms)


def exact_evaluation(controller, world):
    returns = []
    used = set()
    for mode in (0, 1):
        state = State(mode=mode)

        def transition(action, remaining):
            nonlocal state
            if action not in world.interface.deployment:
                raise ValueError("frozen policy exceeds its deployment envelope")
            used.add(action)
            state, outcome = world.advance(state, action, remaining)
            return outcome

        returns.append(execute(controller, world.observe(state), world.interface.horizon, transition))
    return sum(returns) / 2, used
