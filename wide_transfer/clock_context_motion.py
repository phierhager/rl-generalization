"""Separate invariant context from controlled motion in coded public readings."""

from dataclasses import astuple, dataclass
from hashlib import sha256
from random import Random
from statistics import mean

import numpy as np

from wide_transfer import evidence_selected_control as evidence
from wide_transfer import history_conditioned_control as motion
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.projected_delayed_control import ridge_fit


TAG = 'clock_context_motion'
POOLED, CONDITIONED = 'common_setpoint', 'contextual_setpoint'
ARMS = POOLED, CONDITIONED
SURVEY, REPEATS = 40, 4
CONTEXT_MAX, CLOCK_MAX, FACTOR_MAX = 12, 64, 32
TRAIN, SELECT, CHECK = slice(None, None, 3), slice(1, None, 3), slice(2, None, 3)
RIDGE, MAX_MOTION_ERROR, MIN_COMMAND_LIFT = .003, .25, .025


@dataclass(frozen=True)
class Roles:
    period: int
    offset: int
    contexts: int


def clock(words):
    time = np.arange(words.shape[1])
    upper = min(CLOCK_MAX, words.shape[1] // 3)
    for period in range(upper, 3, -1):
        offsets = (words[TRAIN] - time) % period
        if np.all(offsets == offsets[0, 0]):
            return period, int(offsets[0, 0])
    return None


def valid_context(values, inside):
    if np.unique(values).size < 2:
        return False
    changes = values[:, 1:] != values[:, :-1]
    return np.mean(changes[:, inside]) <= .01 and np.mean(changes[:, ~inside]) >= .10


def roles(words):
    chosen = clock(words)
    if chosen is None:
        return None
    period, offset = chosen
    times = np.arange(words.shape[1])
    if not np.all((words[SELECT] - times) % period == offset) or not np.all((words[CHECK] - times) % period == offset):
        return None
    inside = (times[:-1] + offset) % period != period - 1
    quotient = words // period
    for contexts in range(2, CONTEXT_MAX + 1):
        values = quotient % contexts
        if all(valid_context(values[fold], inside) for fold in (TRAIN, SELECT, CHECK)):
            return Roles(period, offset, contexts)
    return None


def state_features(primary, secondary):
    return np.stack((np.ones_like(primary), primary, secondary, primary ** 2, secondary ** 2,
                     primary * secondary), axis=-1)


def action_features(state, indicator):
    return np.concatenate((state, indicator, state[..., 1, None] * indicator,
                           state[..., 2, None] * indicator), axis=-1)


def estimate(features, response):
    width = features.shape[-1]
    return ridge_fit(features[TRAIN].reshape(-1, width), response[TRAIN].reshape(-1), RIDGE)


def residual(features, results, weights, fold):
    return float(np.square(features[fold] @ weights - results[fold]).mean())


def fit_factor(quotient, indicators, factor):
    primary, secondary = np.divmod(quotient, factor)
    if np.unique(primary[TRAIN]).size < 8:
        return None
    means = float(primary[TRAIN].mean()), float(secondary[TRAIN].mean())
    scales = max(.5, float(primary[TRAIN].std())), max(.5, float(secondary[TRAIN].std()))
    primary = (primary - means[0]) / scales[0]
    secondary = (secondary - means[1]) / scales[1]
    readings = state_features(primary[:, :-1], secondary[:, :-1])
    combined = action_features(readings, indicators)
    target = primary[:, 1:]
    blind, controlled = estimate(readings, target), estimate(combined, target)
    limits = tuple(float(value) for value in np.quantile(primary[TRAIN], (.02, .98)))
    return dict(factor=factor, means=means, scales=scales, controlled=tuple(controlled), limits=limits,
                selection=residual(combined, target, controlled, SELECT),
                final=residual(combined, target, controlled, CHECK),
                blind_final=residual(readings, target, blind, CHECK))


def model(words, actions, commands):
    detected = roles(words)
    if detected is None:
        return None, dict(status='unresolved_roles')
    quotient = words // detected.period // detected.contexts
    assigned = (actions[:, :, None] == np.asarray(commands)).astype(float)
    candidates = [value for factor in range(1, FACTOR_MAX + 1)
                  if (value := fit_factor(quotient, assigned, factor)) is not None]
    if not candidates:
        return None, dict(status='unresolved_control', roles=astuple(detected))
    selected = min(candidates, key=lambda item: (item['selection'], item['factor']))
    proof = {name: selected[name] for name in ('factor', 'final', 'blind_final', 'limits')}
    proof['roles'] = astuple(detected)
    if selected['final'] > MAX_MOTION_ERROR or selected['blind_final'] - selected['final'] < MIN_COMMAND_LIFT:
        return None, dict(proof, status='unverified_action_effect')
    spec = (astuple(detected), selected['factor'], tuple(commands), selected['means'],
            selected['scales'], tuple(float(value) for value in selected['controlled']), selected['limits'])
    return spec, dict(proof, status='validated')


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, spec, setpoint, recorded):
        rolespec, self.factor, self.commands, self.means, self.scales, weights, limits = spec
        self.role, self.weights, self.eye = Roles(*rolespec), np.asarray(weights), np.eye(len(self.commands))
        middle, amplitude = (limits[1] + limits[0]) / 2, (limits[1] - limits[0]) / 2
        drift, response = setpoint
        relative = np.linspace(-1., 1., self.role.contexts)
        self.setpoints = middle + amplitude * (drift + response * relative)
        self.reference, self.fallback, self.representation = reference, reference.fallback, self
        self.recorded = recorded
        self.cache = {}

    def word(self, observation):
        return observation[0] if self.recorded else observation

    def start(self, observation):
        word = self.word(observation)
        return 0, word, self.reference.representation.start(word)

    def advance(self, context, action, observation):
        age, _, earlier = context
        word = self.word(observation)
        return age + 1, word, self.reference.representation.advance(earlier, action, word)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        age, word, base = context
        if type(word) is not int or word % self.role.period != (age + self.role.offset) % self.role.period:
            return self.reference.action(base, remaining)
        if word not in self.cache:
            quotient, target = divmod(word // self.role.period, self.role.contexts)
            principal, subsidiary = divmod(quotient, self.factor)
            x = (principal - self.means[0]) / self.scales[0]
            z = (subsidiary - self.means[1]) / self.scales[1]
            if abs(x) > 12. or abs(z) > 12.:
                return self.reference.action(base, remaining)
            state = np.broadcast_to(state_features(x, z), (len(self.commands), 6))
            estimated = action_features(state, self.eye) @ self.weights
            self.cache[word] = self.commands[int(np.argmin(np.abs(estimated - self.setpoints[target])))]
        return self.cache[word]


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, spec, setpoint), _ = rules[0]
    if tag != TAG:
        raise ValueError('expected a checked clock, context and motion program')
    return DeadlineController(Policy(reference, spec, setpoint, evidence))


def nominate(world, reference, capability, cutoff, seed):
    floor = world.baseline
    trials = evidence.Trials(world, capability, cutoff, floor, lambda _: world.raw)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    choices = dict.fromkeys(ARMS, ())
    details = dict(status='fit_budget', charge=0, candidates={}, screened={})
    pooled = tuple((float(value), 0.) for value in np.linspace(-1., 1., 8))
    conditioned = tuple((0., sign * magnitude) for sign in (1., -1.)
                        for magnitude in (.375, .625, .875, 1.125))
    goals = {POOLED: pooled, CONDITIONED: conditioned}
    if trials.available() < SURVEY + REPEATS * sum(map(len, goals.values())) or len(commands) < 2:
        return choices, details
    actor = DeadlineController(motion.Burst(commands, f'coded-motion:{seed}', reference.fallback))
    samples = []
    for trial, _ in trials.gather(actor, SURVEY, 'motion_role_survey'):
        words, actions = evidence.words_and_commands(trial, include_terminal=True)
        samples.append((words[:-1], actions[:-1]))
    if len(samples) == SURVEY and len({len(words) for words, _ in samples}) == 1:
        observations, actions = map(np.asarray, zip(*samples, strict=True))
        if observations.dtype.kind in 'iu' and observations.min() >= 0:
            spec, model_details = model(observations, actions, commands)
            details.update(model_details)
        else:
            spec = None
            details['status'] = 'unresolved_roles'
        if spec:
            options = {(arm, goal): (((TAG, spec, goal), ()),) for arm, bank in goals.items() for goal in bank}
            actors = {key: restore(reference, trials.span - 1, rules, evidence=True) for key, rules in options.items()}
            schedule = list(actors) * REPEATS
            Random(f'coded-motion-screen:{seed}').shuffle(schedule)
            returns = {key: [] for key in schedule}
            for key in schedule:
                sample = trials.sample(actors[key], 'whole_policy_screen')
                if sample is None:
                    break
                returns[key].append(sample[1])
            if trials.clean:
                for arm, bank in goals.items():
                    best = max(bank, key=lambda goal: mean(returns[arm, goal]))
                    score = mean(returns[arm, best])
                    details['screened'][arm] = score - floor
                    details['candidates'][arm] = len(bank)
                    if score > floor:
                        choices[arm] = options[arm, best]
    if not trials.clean:
        details['status'] = 'invalid_reset' if any(not item[3] for item in trials.receipts) else 'protected_loss'
    if trials.clean and (len(samples) < SURVEY or len({len(words) for words, _ in samples}) > 1):
        details['status'] = 'unresolved_roles'
    charged = world.spent - trials.start
    if charged != sum(item[2] for item in trials.receipts):
        raise ValueError('charge each protected motion survey and whole-policy screen')
    details.update(charge=charged, fitting_sha256=sha256(repr((samples, trials.receipts)).encode()).hexdigest())
    return choices, details
