"""Test whether checked report structure can guide exploration before positive returns."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import cycle
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import observed_report_structure as reports
from wide_transfer import observed_report_structure_development as previous


REPEATED, SCRAMBLED, COHERENT = ARMS = 'repeat_public_pairs', 'scramble_group_programs', 'coherent_group_programs'
NAMESPACE = 'disclosed-observation-guided-protected-query-design'
ENGINEERING, DRAWS = 2293899, tuple(range(2293900, 2293924))
SCOUT = 8
FOLLOWUP = previous.FIT - SCOUT
roster = previous.roster
live, protected = previous.live, previous.protected


class Scrambled:
    """Use the same program pool while drawing its active mapping anew at each step."""

    def __init__(self, policies, seed):
        self.policies, self.random = policies, Random(seed)
        self.representation = policies[0].representation
        self.fallback = policies[0].fallback
        self.guards, self.table = {}, {}

    def action(self, state, remaining, abort=False):
        return self.random.choice(self.policies).action(state, remaining, abort)


def collect(panel, family, law, seed, arm):
    def gather(trials, capability):
        reference = panel.reference(trials.world)
        commands = tuple(sorted(set(capability.allowed_commands)-{reference.fallback}))
        random = live.live.DeadlineController(live.binding.exploration.Repeated(commands, reference.fallback, f'{seed}:fit-policy'))
        first = tuple(live.live.histories(trials.gather(random, SCOUT, 'shared_public_report_scout')))
        structure = reports.infer(first)
        plans = list(reports.programs(structure, commands, f'{seed}:query-bank', FOLLOWUP)) if structure else []
        Random(f'{seed}:query-order').shuffle(plans)
        activated = arm != REPEATED and len(plans) >= 2
        if activated:
            actors = tuple(reports.GroupedPolicy(structure, roles, mapping, reference) for roles, mapping in plans)
            if arm == SCRAMBLED:
                actor = live.live.DeadlineController(Scrambled(actors, f'{seed}:within-episode-scramble'))
                outcomes = trials.gather(actor, FOLLOWUP, 'scrambled_report_queries')
            else:
                schedule = cycle(actors)
                outcomes = []
                for _ in range(FOLLOWUP):
                    actor = live.live.DeadlineController(next(schedule))
                    sample = trials.sample(actor, 'coherent_report_query')
                    if sample is None:
                        raise ValueError('require a complete authenticated coherent query')
                    outcomes.append(sample)
        else:
            outcomes = trials.gather(random, FOLLOWUP, 'repeat_report_pairs')
        later = tuple(live.live.histories(outcomes))
        return first, later, commands, reference, trials.span-1, structure, plans, activated

    return protected(panel, family, law, f'{seed}:fit', previous.FIT, gather)


def compare(case):
    name, (family, law, draw) = case
    panel = import_module(name)
    seed = f'{NAMESPACE}:{family}:{draw}'
    fields = dict(family=family, law=law, draw=draw)
    if not previous.verify_scope(panel, family, law, f'{seed}:qualification'):
        return [dict(fields, arm=arm, refused=True, fit_charge=0, screen_charge=0, assessment_charge=0) for arm in ARMS]
    floor, width = panel.FAMILIES[family].baseline, panel.ceiling(family, law)-panel.FAMILIES[family].baseline
    rows = []
    for arm in ARMS:
        (first, later, commands, reference, horizon, early, programs, activated), charge = collect(panel, family, law, seed, arm)
        candidates, final = previous.propose(first + later, commands, reference, horizon, floor, seed)
        selected, accepted, _, screen_charge, screen_losses = previous.screen(panel, family, law, seed, previous.GROUPED, candidates, floor)
        actor = candidates[selected] if accepted else live.live.DeadlineController(reference)

        def assess(trials, _capability):
            return tuple(raw for _, raw in trials.gather(actor, previous.ASSESS, 'held_out_query_assessment'))

        monitored, assessment_charge = protected(panel, family, law, f'{seed}:assessment', previous.ASSESS, assess)
        first_positive = next((index for index, (_, _, raw) in enumerate(first+later, 1) if raw > floor), None)
        rows.append(dict(fields, arm=arm, refused=False, first_sha256=previous.encoding(first),
                         followup_sha256=previous.encoding(later), assessment_sha256=previous.encoding(monitored),
                         followup_positive=sum(raw > floor for _, _, raw in later),
                         first_positive_reset=first_positive,
                         followup_gain=(mean(raw for _, _, raw in later)-floor)/width,
                         fit_positive=sum(raw > floor for _, _, raw in first+later),
                         early_groups=len(early.report_groups) if early else 0,
                         final_groups=len(final.report_groups) if final else 0, activated=activated,
                         sampled_programs=len(programs), program_sha256=previous.encoding(programs),
                         selected=selected, accepted=accepted,
                         fit_charge=charge, screen_charge=screen_charge, assessment_charge=assessment_charge,
                         raw_losses=sum(raw < floor for _, _, raw in first+later)+screen_losses+sum(raw < floor for raw in monitored),
                         gain=(mean(monitored)-floor)/width))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draw', type=int, default=ENGINEERING)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, roster(args.draw)) for row in batch])
