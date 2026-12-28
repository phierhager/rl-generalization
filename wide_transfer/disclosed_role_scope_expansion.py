"""Check whether paid exploration can recover public role support lost by a new policy."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import disclosed_ordered_roles_development as roles
from wide_transfer import disclosed_role_conditioned_credit as credit
from wide_transfer.scope_monitor_tasks import KEEP


NAMESPACE = 'disclosed-role-scope-expansion'
RESERVE, DRAWS = 2326599, range(2326600, 2326612)
ARMS = 'original_readings', 'verified_role_expansion'


class OrdinalLogger(credit.Logger):
    """Use tentative roles inside the logged protected interventions."""

    def advance(self, state, command, observation):
        word = roles.collection.unwrap(observation)
        if word == self.pattern.idle or word in self.phases or not state.expected or state.head is None:
            return super().advance(state, command, observation)
        opening = command if state.role == 0 else state.opening
        phase = state.expected
        return credit.State(phase, (phase + 1) % len(self.pattern.words), state.head, state.word, word, opening)


def observations(tape):
    words, actions, _ = tape
    return tuple(map(roles.collection.unwrap, words[:len(actions)]))


def hypotheses(pattern, histories):
    lookup = {word: phase for phase, words in enumerate(pattern.words) for word in words}
    inferred = defaultdict(Counter)
    for history in histories:
        events = pattern.events(observations(history))
        for index, (_, word) in enumerate(events):
            expected = index % len(pattern.words)
            if word in lookup and lookup[word] != expected:
                return None
            if word not in lookup:
                inferred[word][expected] += 1
    return inferred


def expand(pattern, data):
    fit, check = (hypotheses(pattern, data[fold::2]) for fold in (0, 1))
    if fit is None or check is None:
        return pattern, 0, 0, False
    proposed = [set(words) for words in pattern.words]
    added = conflicts = 0
    for word in fit.keys() & check.keys():
        first, second = fit[word], check[word]
        phase, identified = first.most_common(1)[0]
        if len(first) != 1 or len(second) != 1 or phase not in second:
            conflicts += 1
        elif min(identified, second[phase]) >= 2:
            proposed[phase].add(word)
            added += 1
    return roles.Roles(pattern.idle, tuple(map(frozenset, proposed)), pattern.period), added, conflicts, True


def assess(identity):
    (panel, family, law), draw = identity
    design = roles.DESIGNS[panel]
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'

    def collect(name, count, factory):
        data, commands, charged, failure = credit.evidence.gather(design, family, law, f'{seed}:{name}', count, factory)
        if failure or len(data) != count:
            raise ValueError('expanded role evidence requires complete protected receipts')
        return data, commands, charged

    scout, commands, charged = collect('scout', 2 * roles.FOLD, lambda allowed, fallback: credit.evidence.Uniform(
        allowed, fallback, f'{seed}:uniform'))
    readings = list(map(observations, scout))
    pattern = roles.infer(readings[:roles.FOLD])
    identified = bool(pattern and KEEP in commands and roles.check(readings[roles.FOLD:], pattern)['passed'])
    common = dict(family=family, law=law, draw=draw, discovered=identified, scout_charge=charged)
    if not identified:
        return [dict(common, arm=arm, added=0, fit=False, gain=0.) for arm in ARMS]

    data, _, charged = collect('fit', credit.FIT, lambda allowed, fallback: OrdinalLogger(
        pattern, allowed, fallback, f'{seed}:tentative', True))
    widened, added, conflicts, consistent = expand(pattern, data)
    results = []
    for arm, vocabulary in zip(ARMS, (pattern, widened), strict=True):
        candidate = None

        def fitted(allowed, fallback):
            nonlocal candidate
            candidate = credit.Credit(vocabulary, allowed, fallback, data, remembered=True)
            return candidate

        assessed, _, evaluation = collect('assessment', credit.ASSESS, fitted)
        results.append(dict(common, arm=arm, added=added if arm == ARMS[-1] else 0, conflicts=conflicts,
                            fit=candidate.fitted, consistent=consistent, usable_fit=candidate.usable_episodes,
                            fit_charge=charged, assessment_charge=evaluation, gain=mean(row[-1] for row in assessed)))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = pool.map(assess, product(credit.CASES, (RESERVE,) if args.smoke else DRAWS))
        write_csv(args.output, [row for group in rows for row in group])
