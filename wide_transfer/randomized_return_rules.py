"""Nominate complete policies from randomized action contrasts on public histories."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from random import Random
from statistics import mean

from wide_transfer import evidence_selected_control as evidence
from wide_transfer.envelope_learner import DeadlineController


TAG = 'randomized_return_rules'
FITTING_RESETS, ENCODER_RESETS, SCREEN_RESETS, MIN_SUPPORT = 96, 16, 8, 6
WINDOW = 8
MIN_CONTRAST = 1. / 64
CLOCK, HISTORY = 'clock_contrasts', 'history_contrasts'
SHADOW = 'history_candidate_only'
ARMS = CLOCK, HISTORY, SHADOW
PROFILES = (
    ('constant',),
    ('constant', 'window'),
    ('constant', 'window', 'clock'),
    ('constant', 'window', 'clock', 'observation_bin', 'observation'),
    ('constant', 'window', 'clock', 'observation_bin', 'observation', 'initial', 'recent', 'context'),
)
ROSTERS = {CLOCK: (0, 1, 2), HISTORY: (2, 3, 4)}


@dataclass(frozen=True)
class History:
    age: int
    initial: int
    current: int
    recent: tuple = ()

    def advance(self, token, rare):
        past = self.recent
        if self.current in rare and (not past or past[-1] != self.current):
            past = (*past[-1:], self.current)
        return History(self.age + 1, self.initial, token, past)

    def keys(self, cuts):
        age = self.age // WINDOW
        return ((), (age,), (self.age,), (age, bisect_right(cuts, self.current)),
                (self.current,), (age, self.initial), (self.current, *self.recent),
                (self.current, self.initial, *self.recent))


FEATURES = PROFILES[-1]


class Scout:
    guards, table = {}, {}

    def __init__(self, fallback, commands, seed):
        self.fallback, self.commands = fallback, commands
        self.representation = self
        self.random = Random(f'protected-randomized-actions:{seed}')

    def start(self, _observation):
        return None

    def advance(self, _state, _action, _observation):
        return None

    def action(self, _state, _remaining, abort=False):
        return self.fallback if abort else self.random.choice(self.commands)


class Rules:
    guards, table = {}, {}

    def __init__(self, reference, profile, tables, rare, cuts, recorded):
        self.reference, self.fallback = reference, reference.fallback
        self.tables = {feature: dict(rows) for feature, rows in tables}
        self.profile, self.rare, self.cuts = profile, frozenset(rare), cuts
        self.recorded, self.representation = recorded, self

    def token(self, observation):
        return observation[0] if self.recorded else observation

    def start(self, observation):
        token = self.token(observation)
        return History(0, token, token), self.reference.representation.start(token)

    def advance(self, context, action, observation):
        history, base = context
        token = self.token(observation)
        return history.advance(token, self.rare), self.reference.representation.advance(base, action, token)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        history, base = context
        keys = dict(zip(FEATURES, history.keys(self.cuts), strict=True))
        for feature in reversed(self.profile):
            selected = self.tables[feature].get(keys[feature])
            if selected is not None:
                return selected
        return self.reference.action(base, remaining)


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, profile, tables, rare, cuts), _ = rules[0]
    if tag != TAG:
        raise ValueError('expected a randomized return rule')
    return DeadlineController(Rules(reference, profile, tables, rare, cuts, evidence))


def encoders(samples):
    readings = sorted(token for words, _, _ in samples for token in words[:-1])
    if not readings or any(type(token) is not int for token in readings):
        return (), ()
    rare = tuple(token for token, frequency in sorted(Counter(readings).items())
                 if 8 <= frequency <= len(readings) // 16)
    cuts = tuple(sorted({readings[len(readings) * octile // 8] for octile in range(1, 8)}))
    return rare, cuts


@dataclass
class ReturnTotals:
    resets: int = 0
    decisions: int = 0
    payoff_sum: float = 0.

    def add(self, count, payoff):
        self.resets += 1
        self.decisions += count
        self.payoff_sum += count * payoff

    @property
    def average(self):
        return self.payoff_sum / self.decisions


def contrast_tables(samples, commands, idle, rare, cuts):
    """Compare assigned actions at the same public feature before they were drawn."""
    totals = {feature: defaultdict(lambda: defaultdict(ReturnTotals)) for feature in FEATURES}
    rare = set(rare)
    for words, actions, payoff in samples:
        if len(words) != len(actions) + 1:
            raise ValueError('each assigned action needs a preceding reading and a successor')
        history = History(0, words[0], words[0])
        counts = Counter()
        for action, successor in zip(actions, words[1:], strict=True):
            counts.update((feature, key, action) for feature, key in zip(FEATURES, history.keys(cuts), strict=True))
            history = history.advance(successor, rare)
        for (feature, key, action), count in counts.items():
            totals[feature][key][action].add(count, payoff)

    output = {}
    for feature, keys in totals.items():
        decisions = []
        for key, options in sorted(keys.items()):
            if any(options[action].resets < MIN_SUPPORT for action in commands):
                continue
            best = max(commands, key=lambda action: (options[action].average, action == idle, -action))
            alternatives = (options[action].average for action in commands if action != best)
            if options[best].average - max(alternatives) >= MIN_CONTRAST:
                decisions.append((key, best))
        output[feature] = tuple(decisions)
    return output


def fit(world, reference, capability, deadline, seed, floor, score):
    trials = evidence.Trials(world, capability, deadline, floor, score)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    selected = dict.fromkeys(ARMS, ())
    details = dict(status='budget_or_actions', charge=0, fit_trials=0, screen_trials=0,
                   bank_size=0, support={}, fit_mean=None, screened={}, selections={})
    if len(commands) < 2 or trials.available() < 1 + FITTING_RESETS + len(PROFILES) * SCREEN_RESETS:
        return selected, details

    baseline = trials.sample(DeadlineController(reference), 'initial_reference')
    idle = baseline[0].trace[0][1] if baseline and baseline[0].trace else reference.fallback
    actor = DeadlineController(Scout(reference.fallback, commands, seed))
    samples = []
    for trial, payoff in trials.gather(actor, FITTING_RESETS, 'randomized_action'):
        words, actions = evidence.words_and_commands(trial, include_terminal=True)
        if actions and actions[-1] == reference.fallback:
            words, actions = words[:-1], actions[:-1]
        samples.append((words, actions, payoff - floor))
    if len(samples) == FITTING_RESETS and all(type(token) is int for words, _, _ in samples for token in words):
        rare, cuts = encoders(samples[:ENCODER_RESETS])
        tables = contrast_tables(samples[ENCODER_RESETS:], commands, idle, rare, cuts)
        programs = tuple((((TAG, profile, tuple((name, tables[name]) for name in profile), rare, cuts), ()),)
                         if any(tables[name] for name in profile) else () for profile in PROFILES)
        actors = tuple(restore(reference, trials.span - 1, rules, evidence=True) if rules
                       else DeadlineController(reference) for rules in programs)
        schedule = [index for index in range(len(programs)) for _ in range(SCREEN_RESETS)]
        Random(f'randomized-return-screen:{seed}').shuffle(schedule)
        returns = defaultdict(list)
        for index in schedule:
            result = trials.sample(actors[index], 'frozen_rule_screen')
            if result is None:
                break
            returns[index].append(result[1] - floor)
        if trials.clean:
            averages = {index: mean(values) for index, values in returns.items()}
            for arm, roster in ROSTERS.items():
                best = max(roster, key=lambda index: (averages[index], -index))
                if programs[best] and averages[best] > 0.:
                    selected[arm] = programs[best]
                    details['selections'][arm] = best
            selected[SHADOW] = selected[HISTORY]
            details.update(bank_size=sum(bool(program) for program in programs),
                           support={key: len(value) for key, value in tables.items()}, screened=averages)
    charge = world.spent - trials.start
    if charge != sum(row[2] for row in trials.receipts):
        raise ValueError('charge each exploration and screening reset exactly once')
    details.update(status=('invalid_reset' if any(not row[3] for row in trials.receipts)
                           else 'protected_loss' if not trials.clean else 'complete'), charge=charge,
                   fit_trials=sum(row[0] == 'randomized_action' for row in trials.receipts),
                   screen_trials=sum(row[0] == 'frozen_rule_screen' for row in trials.receipts),
                   fit_mean=mean(row[2] for row in samples) if samples else None,
                   fitting_sha256=sha256(repr((samples, trials.receipts)).encode()).hexdigest())
    return selected, details
