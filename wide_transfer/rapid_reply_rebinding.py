"""Test a small protected survey using an archived reply frame and command roles."""

from collections import Counter, defaultdict
from itertools import combinations
from random import Random

from wide_transfer import cyclic_motion as periods
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import event_segmented_feedback as events


EPISODES = 4


class Survey:
    guards, table = {}, {}

    def __init__(self, reference, drives, latch, period, seed):
        self.reference, self.drives, self.latch, self.period = reference, drives, latch, period
        self.random = Random(seed)
        self.representation, self.fallback = self, reference.fallback

    def start(self, word):
        return 0, self.reference.representation.start(word[0]), self.random.randrange(2)

    def advance(self, context, command, word):
        age, baseline, phase = context
        return age + 1, self.reference.representation.advance(baseline, command, word[0]), phase

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        age, baseline, role = context
        portion = age % self.period
        if portion == self.period - 6:
            return self.latch
        if portion < self.period - 8 and portion % 4 == 1:
            return self.drives[(age // 4 + role) % 2]
        return self.reference.action(baseline, remaining)


def collapsed(fragments, latch):
    changes = Counter()
    for words, actions in fragments:
        for index, command in enumerate(actions):
            right = words[index + 1:index + 4]
            if command == latch and len(right) == 3 and words[index] != right[0] and len(set(right)) == 1:
                changes[right[0]] += 1
    return next(iter(changes)) if len(changes) == 1 and changes.total() >= 4 else None


def reply_symbols(fragments, plan, drives, *, partial=False):
    counts, timed = Counter(), defaultdict(list)
    for words, issued in fragments:
        for age, word in enumerate(words):
            if word in (*plan.cues, plan.settled):
                continue
            counts[word] += 1
            likelihood = [(lag, issued[age - lag]) for lag in (1, 2) if age >= lag and issued[age - lag] in drives]
            timed[word].append(likelihood[0] if len(likelihood) == 1 else None)
    if len(counts) not in ((3, 4, 5) if partial else (3, 5)):
        return None
    idle = counts.most_common(1)[0][0]
    reports = tuple(sorted(counts.keys() - {idle}))
    supported = tuple(word for word in reports if counts[word] >= 2 and None not in timed[word])
    if supported != reports and (not partial or len(reports) == 2):
        return None
    lags = tuple(sorted({lag for word in supported for lag, _ in timed[word]}))
    owners = {word: {command for _, command in timed[word]} for word in supported}
    if len(reports) == 2:
        return reports, lags
    sided = tuple(tuple(word for word in supported if owners[word] == {command}) for command in drives)
    return (sided, lags) if all(1 <= len(group) <= 2 if partial else len(group) == 2 for group in sided) else None


def layouts(logs, previous, count):
    openings = {words[0] for words, _ in logs}
    observed = {word for words, _ in logs for word in words}
    required = len(previous.cues) - len(openings)
    if required not in (0, 1) or len(observed) > 12 or len(previous.cues) > 3:
        return
    for extras in combinations(sorted(observed - openings), required):
        cues = tuple(sorted(openings | set(extras)))
        episodes = tuple(events.segments(logs, cues))
        if any(len(episode) != count for episode in episodes):
            continue
        longest = max(len(words) for episode in episodes for words, _ in episode)
        if any(not 8 <= len(words) <= previous.period + 3 for episode in episodes for words, _ in episode):
            continue
        folds = tuple(tuple(part for episode in episodes[index::2] for part in episode) for index in (0, 1))
        first, second = (collapsed(fold, previous.latch) for fold in folds)
        if first is not None and first == second:
            yield periods.Calendar(cues, longest + 1, first, previous.latch), folds


def fit(trials, reference, previous, count, drives, seed, *, partial=False):
    if not trials.clean or trials.available() < EPISODES + 6:
        return None
    period = (trials.span - 1) // count
    if period <= 16:
        return None
    actor = Survey(reference, drives, previous.latch, period, f'{seed}:rapid-reply-scaffold')
    logs = cycle.interventions.histories(trials, actor, EPISODES, 'rapid_reply_scaffold')
    if len(logs) != EPISODES:
        return None
    proposals = []
    for plan, folds in layouts(logs, previous, count):
        left, right = (reply_symbols(fold, plan, drives, partial=partial) for fold in folds)
        if left is None or right is None or left[1] != right[1]:
            continue
        if partial and isinstance(left[0][0], tuple) and isinstance(right[0][0], tuple):
            shared = tuple(tuple(sorted(set(a) & set(b))) for a, b in zip(left[0], right[0], strict=True))
            if all(shared):
                proposals.append((plan, tuple(group if len(group) == 2 else (*group, None) for group in shared), left[1]))
        elif left == right:
            proposals.append((plan, left[0], left[1]))
    return proposals[0] if len(proposals) == 1 else None
