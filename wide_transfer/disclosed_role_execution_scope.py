"""Replay the same expanded role fit under two raw decision support guards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import disclosed_ordered_roles_development as roles
from wide_transfer import disclosed_role_conditioned_credit as credit
from wide_transfer import disclosed_role_scope_expansion as expansion
from wide_transfer.scope_monitor_tasks import KEEP


NAMESPACE = 'disclosed-expanded-role-execution-scope'
RESERVE, DRAWS = 2326699, range(2326700, 2326712)
ARMS = 'verified_roles', 'scout_readings', 'logged_pairs'
CASES = tuple(case for case in credit.CASES if case[1] in (roles.external.tasks.LAMINATE, roles.external.tasks.NATIVE,
                                                         roles.earlier.tasks.NATIVE))


class Guard:
    def __init__(self, actor, arm, words, pairs):
        self.actor, self.arm, self.words, self.pairs = actor, arm, words, pairs
        self.representation = actor.representation
        self.fallback, self.guards, self.table = actor.fallback, actor.guards, actor.table

    def action(self, state, remaining, abort=False):
        command = self.actor.action(state, remaining, abort)
        if command in (KEEP, self.fallback):
            return command
        if self.arm == 'scout_readings' and state.word not in self.words:
            return KEEP
        if self.arm == 'logged_pairs' and (state.word, command) not in self.pairs:
            return KEEP
        return command


def decisions(dataset):
    return [(roles.collection.unwrap(word), command) for words, actions, _ in dataset for word, command in zip(words, actions)]


def assess(identity):
    (panel, family, law), draw = identity
    design = roles.DESIGNS[panel]
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'

    def collect(stage, count, maker):
        data, commands, cost, failed = credit.evidence.gather(design, family, law, f'{seed}:{stage}', count, maker)
        if failed or len(data) != count:
            raise ValueError('raw scope comparisons need the same complete protected receipts')
        return data, commands, cost

    scout, commands, scout_cost = collect('scout', 2 * roles.FOLD, lambda offered, fallback: credit.evidence.Uniform(
        offered, fallback, f'{seed}:uniform'))
    words = list(map(expansion.observations, scout))
    pattern = roles.infer(words[:roles.FOLD])
    discovered = bool(pattern and KEEP in commands and roles.check(words[roles.FOLD:], pattern)['passed'])
    base = dict(family=family, law=law, draw=draw, discovered=discovered, scout_charge=scout_cost)
    if not discovered:
        return [dict(base, arm=arm, added=0, gain=0.) for arm in ARMS]
    fitting, _, fit_cost = collect('fit', credit.FIT, lambda offered, fallback: expansion.OrdinalLogger(
        pattern, offered, fallback, f'{seed}:exploration', True))
    expanded, added, _, consistent = expansion.expand(pattern, fitting)
    old_words = set().union(*pattern.words)
    scout_pairs = set(decisions(scout))
    all_pairs = scout_pairs | set(decisions(fitting))
    output = []
    for arm in ARMS:
        candidate = None

        def controller(allowed, fallback):
            nonlocal candidate
            candidate = credit.Credit(expanded, allowed, fallback, fitting, remembered=True)
            return Guard(candidate, arm, old_words, all_pairs)

        data, productive, eval_cost = collect('assessment', credit.ASSESS, controller)
        actions = [(word, command) for word, command in decisions(data) if command in productive and command != KEEP]
        if arm == 'logged_pairs' and any(pair not in all_pairs for pair in actions):
            raise ValueError('raw decision support must hold on every guarded assessment trajectory')
        if arm == 'scout_readings' and any(word not in old_words for word, _ in actions):
            raise ValueError('the scout-reading guard must preserve its original action support')
        output.append(dict(base, arm=arm, added=added, consistent=consistent, fit=candidate.fitted,
                           gain=mean(row[-1] for row in data), actions=len(actions), fit_charge=fit_cost,
                           assessment_charge=eval_cost, new_scout_readings=sum(word not in old_words for word, _ in actions),
                           new_scout_pairs=sum(pair not in scout_pairs for pair in actions),
                           new_logged_pairs=sum(pair not in all_pairs for pair in actions)))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = pool.map(assess, product(CASES, (RESERVE,) if args.smoke else DRAWS))
        write_csv(args.output, [row for group in rows for row in group])
