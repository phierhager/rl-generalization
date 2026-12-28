"""Compile local feedback on observed renewal events with variable durations."""

from collections import Counter
from dataclasses import astuple

from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion as periods
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import trailer_feedback_development as feedback


TAG = 'compiled_event_segmented_feedback'


def segments(histories, cues):
    for words, commands in histories:
        boundaries = [time for time, word in enumerate(words) if word in cues]
        if not boundaries or boundaries[0] != 0:
            yield ()
            continue
        stops = (*boundaries[1:], len(words))
        yield tuple((words[start:stop], commands[start:stop - 1]) for start, stop in zip(boundaries, stops, strict=True))


def identify(histories, commands, *, verify_cues=False):
    if len(histories) < 12:
        return None
    origins = tuple({words[0] for words, _ in histories[fold::2]} for fold in (0, 1))
    cues = set.union(*origins) if verify_cues else origins[0] & origins[1]
    if (not verify_cues and origins[0] != origins[1]) or not 3 <= len(cues) <= fragments.MAX_CUES:
        return None
    episodes = tuple(segments(histories, cues))
    counts = {len(episode) for episode in episodes}
    if len(counts) != 1:
        return None
    blocks = counts.pop()
    if blocks < 3 or any(len(words) < 8 for episode in episodes for words, _ in episode):
        return None
    if verify_cues:
        cue_counts = [Counter(words[0] for episode in episodes[fold::2] for words, _ in episode) for fold in (0, 1)]
        if any(min(counter[cue] for cue in cues) < 2 for counter in cue_counts):
            return None
    maximum = 1 + max(len(words) for episode in episodes for words, _ in episode)
    folds = [tuple((words[1:], actions[1:]) for episode in episodes[fold::2] for words, actions in episode) for fold in (0, 1)]
    actions = periods.collapse(folds[0], maximum, commands) & periods.collapse(folds[1], maximum, commands)
    if len(actions) != 1:
        return None
    latch, settled = actions.pop()
    return periods.Calendar(tuple(sorted(cues)), maximum, settled, latch), blocks


def fit(plan, count, histories, commands):
    episodes = tuple(segments(histories, plan.cues))
    if any(len(episode) != count or any(len(words) >= plan.period + 3 for words, _ in episode) for episode in episodes):
        return None, None
    longest = max((len(words) for episode in episodes for words, _ in episode), default=0)
    plan = periods.Calendar(plan.cues, max(plan.period, longest + 1), plan.settled, plan.latch)
    # Keep fragments from each episode in the same estimation or validation fold.
    folds = [tuple(fragment for episode in episodes[index::3] for fragment in episode) for index in range(3)]
    if len({len(fold) for fold in folds}) != 1:
        return None, None
    ordered = tuple(fragment for batch in zip(*folds, strict=True) for fragment in batch)
    motion = feedback.fit_motion(plan, ordered, commands, affine=True)
    return plan, motion


class Controller(feedback.Controller):
    def advance(self, context, action, observation):
        age, baseline, _, target = context
        word = self.read(observation)
        current = self.reference.representation.advance(baseline, action, word)
        return (0, current, word, self.select(word)) if word in self.plan.cues else (age + 1, current, word, target)

    def action(self, context, remaining, abort=False):
        age, baseline, _, _ = context
        if not abort and age >= self.plan.period:
            return self.reference.action(baseline, remaining)
        return super().action(context, remaining, abort)


def restore(reference, _horizon, rules, *, evidence=False):
    boundary, parameters, assignments = rules[0][0][2]
    return discovery.base.DeadlineController(Controller(reference, periods.Calendar(*boundary), parameters,
                                                       assignments, evidence))


def goals(trials, reference, plan, count, parameters, seed, *, controller=Controller, tag=TAG):
    actor = controller(reference, plan, parameters, (), True, seed=f'{seed}:event-goal')
    policy = discovery.base.DeadlineController(actor)
    evidence, returns = [], []
    for _ in range(feedback.TRAIN + feedback.CHECK):
        sample = trials.sample(policy, 'event_goal_credit')
        if sample is None or len(actor.assignments) != count:
            return (), None
        evidence.append(tuple(actor.assignments))
        returns.append((sample[1] - trials.floor) / (1. - trials.floor))
    fitted, error = fragments.fit(evidence, returns, plan, feedback.OPTIONS, contextual=True, training=feedback.TRAIN)
    _, bindings = fitted[0][0][2]
    return (((tag, 'cue', (astuple(plan), parameters, bindings)), ()),), error
