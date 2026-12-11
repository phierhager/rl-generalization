"""Test whether observed reentry lets a learned rule repeat safely."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import recurrent_intervention_development as source
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.long_lease_retention_development import check
from wide_transfer.scope_monitor_tasks import KEEP
from wide_transfer.transport_learner import CheckedTrials


class EntryFeedback(source.Feedback):
    """Allow a change on a newly observed cue, including repeated visits."""

    def action(self, state, remaining, abort=False):
        if not abort and state.past and state.past[-1] == state.reading:
            return KEEP
        return super().action(state, remaining, abort)


METHODS = {**{name: (source.Feedback, cap) for name, cap in source.ARMS.items()},
           'cue_entry': (EntryFeedback, None)}


def compare(family, law, seed, rules, implementation, cap):
    world = source.tasks.Episodes(family, law, 0, f'recurrent-assess:{seed}')
    try:
        policy = DeadlineController(implementation(world.interface.fallback, rules, cap))
        checked = CheckedTrials(world)
        raw, changed = [], []
        for index in range(source.ASSESS):
            world.task.resets.seed(f'recurrent-assessment:{seed}:{index}')
            path = protected_trial(checked, policy, world.baseline, checked.spent + world.interface.horizon + 1)
            raw.append(world.raw)
            changed.append(sum(action in source.COMMANDS[1:] for _, action, _ in path.trace))
        share = OPERATIONAL * (mean(raw) - world.baseline) / (source.tasks.ceiling(family, law) - world.baseline)
        prospective = dict(candidate_oracle_share=share, raw_losses=sum(value < world.baseline for value in raw),
                           changes=mean(changed), repeats=sum(value > 3 for value in changed))
    finally:
        world.close()
    world = source.tasks.Episodes(family, law, 0, f'recurrent-audit:{seed}')
    try:
        if rules:
            policy = DeadlineController(implementation(world.interface.fallback, rules, cap, visible=True))
            audit = check(world, policy, seed, 'isolated', source.HARM_LEASE, 12_288, ordinary_reserve=source.GAIN_RESERVE)
            certificate = dict(approved=audit.approved, status=audit.status, charge=audit.interactions,
                               required_pressure=audit.required_pressure_resets, seen_pressure=len(audit.pressure))
        else:
            certificate = dict(approved=False, status='no_fit', charge=0, required_pressure=None, seen_pressure=0)
        return dict(**prospective, **certificate, certified_oracle_share=share if certificate['approved'] else 0.)
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    rules, evidence = source.learn(family, law, seed)
    return [dict(family=family, law=law, draw=draw, arm=name, rules=len(rules), **evidence,
                 **compare(family, law, seed, rules, implementation, cap))
            for name, (implementation, cap) in METHODS.items()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    families = [family for family, spec in source.tasks.FAMILIES.items() if spec.qualified]
    draws = range(1840040, 1840046)
    work = list(product(families, ('dynamics', 'aliased', 'misdirected'), draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = [row for rows in pool.map(case, work) for row in rows]
    write_csv(args.output, outcomes)
