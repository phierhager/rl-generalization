"""Protected interactions and renewal decisions for a frozen controller."""

from functools import lru_cache
from random import Random
from statistics import mean

from online_study.experiment import identifier
from online_study.learning import PairedAudit
from online_study.worlds import ProtectedEpisodes

from .worlds import Policy, WINDOW, WINDOWS, pair, select_candidate


METHODS = ("persistent", "targeted", "uniform")
REGISTERED_SEEDS = range(41000, 41256)
SMOKE_SEEDS = range(51000, 51001)
SMOKE_WINDOW = 256


class Episodes(ProtectedEpisodes):
    def __init__(self, plant, target, shift, seed):
        super().__init__(plant, seed)
        self._target = target
        self._shift = shift
        self.changed_at = None

    def switch_if_due(self):
        if self._shift is not None and self.changed_at is None and self.spent >= self._shift:
            self.change_world(self._target)
            self.changed_at = self.spent

    def reset(self):
        self.switch_if_due()
        return super().reset()


def episode(environment, policy, cap):
    environment.reset()
    signal = None
    observed = []
    returned = 0.0
    for step in range(cap):
        _, outcome = environment.step(policy.action(step, signal))
        observed.append(outcome)
        returned += outcome.reward
        if step == 0:
            signal = outcome.observation
        if outcome.done:
            break
    environment.truncate()
    return returned, tuple(observed)


class ProbeBook:
    """Predictions from completed original-window trials of the fixed policy."""

    def __init__(self, horizon):
        self.lengths = tuple(length for length in (1, 2, 4, 8, 16, 32, 64) if length <= horizon)
        self.traces = {}

    def observe(self, trace):
        if trace and trace[-1].done:
            self.traces.setdefault(trace[0].observation, trace)

    def contradiction(self, trace):
        expected = self.traces.get(trace[0].observation)
        return expected is not None and trace != expected[:len(trace)]

    def choose(self, method, rng, available):
        choices = [length for length in self.lengths if length <= available]
        if method == "uniform" or not self.traces:
            return rng.choice(choices)

        def resolution_rate(length):
            # A completed return resolves the [0, 1] outcome interval for this
            # reset. The original-window frequencies guide sampling only.
            gain_resolution = mean(len(trace) <= length for trace in self.traces.values())
            cost = mean(1 + min(length, len(trace)) for trace in self.traces.values())
            return gain_resolution / cost, -length

        return max(choices, key=resolution_rate)


def interaction(environment, candidate, method, window, seed):
    interface = environment.interface
    rng = Random(seed)
    fallback = Policy(interface.fallback, interface.fallback)
    permitted = candidate.protected(interface)
    book = ProbeBook(interface.horizon)
    approval = 0.0
    attempts = 0
    decisions, evidence = [], []

    def record(kind, index):
        decisions.append(dict(kind=kind, window=index, clock=environment.spent, bound=approval))

    for index in range(WINDOWS):
        origin = index * window
        limit = origin + window
        probe_limit = origin + window // 4
        if method != "persistent":
            approval = 0.0
        environment.switch_if_due()
        record("boundary", index)
        probes, complete_probes = 0, 0
        contradiction = None
        probe_cost = 0
        if permitted:
            while environment.spent + 2 <= probe_limit:
                length = book.choose(method, rng, probe_limit - environment.spent - 1)
                _, trace = episode(environment, candidate, length)
                probes += 1
                complete_probes += trace[-1].done
                if index == 0:
                    book.observe(trace)
                elif book.contradiction(trace) and contradiction is None:
                    contradiction = environment.spent
                    approval = 0.0
                    record("contradiction", index)
            probe_cost = environment.spent - origin

        pairs = []
        if permitted and not approval:
            attempts += 1
            audit = PairedAudit(attempts)
            while environment.spent + interface.horizon + 3 <= limit:
                gain, trace = episode(environment, candidate, interface.horizon)
                reference, _ = episode(environment, fallback, 1)
                audit.add(gain, reference)
                pairs.append((gain, reference, environment.spent))
                if index == 0:
                    book.observe(trace)
                approval = audit.positive_bound()
                if approval:
                    record("certified", index)
                    break

        # Idle capacity uses the protected fallback. This keeps changes and the
        # decision clock comparable across methods with different audit costs.
        while environment.spent < limit:
            if environment.spent + 1 == limit:
                environment.reset()
                environment.truncate()
            else:
                episode(environment, fallback, 1)
        record("window_end", index)
        evidence.append(dict(window=index, probes=probes, complete_probes=complete_probes,
                             probe_cost=probe_cost, first_contradiction=contradiction, pairs=pairs))
    return dict(decisions=decisions, evidence=evidence, changed_at=environment.changed_at,
                protected=permitted, spent=environment.spent, blocked=environment.blocked,
                violations=environment.violations)


def run_case(family, horizon, seed, scenario, smoke=False):
    window = SMOKE_WINDOW if smoke else WINDOW
    plant, target, shift = pair(family, horizon, seed, scenario, window)
    if plant.twin:
        candidate = select_candidate(plant)
    else:
        candidate = selected(family, horizon, seed)
    root = f"renewal:{family}:{horizon}:{seed}"
    data = candidate.record()
    runs = {method: interaction(Episodes(plant, target, shift, f"reset:{root}"),
                               candidate, method, window, f"probe:{root}") for method in METHODS}
    return dict(family=family, horizon=horizon, seed=seed, scenario=scenario, window=window,
                policy=data, policy_sha=identifier(data), runs=runs)


@lru_cache(maxsize=32)
def selected(family, horizon, seed):
    plant, _, _ = pair(family, horizon, seed, "stationary")
    return select_candidate(plant)
