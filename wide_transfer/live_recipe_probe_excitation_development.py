"""Compare targeted scout interventions through the live checked recipe service."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_action_memory_external as disclosed
from wide_transfer import live_additive_recipe_engineering as service
from wide_transfer import recipe_probe_excitation_development as probes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.history_return_contrast_development import feedback
from wide_transfer.live_action_memory_external_tasks import DepthEngraving, ENGRAVE, REFUSAL


BASE, BURSTS = service.RECIPE, 'live_checked_recipe_targeted_bursts'
NAMESPACE = 'engineering-live-recipe-probe-excitation'
DRAWS = range(2300976, 2300988)


class Attempt(service.Attempt):
    def __init__(self):
        super().__init__(True)
        self.excitation = []

    def propose(self, trials, reference, commands, seed):
        gather = trials.gather
        seen = False

        def scout(actor, count, stage):
            nonlocal seen
            uniform = getattr(actor, 'base', None)
            if seen or stage != 'group_stage_scout' or count != probes.SCOUT or not isinstance(uniform, feedback.Uniform):
                return gather(actor, count, stage)
            seen = True
            start = trials.world.spent
            first = gather(actor, probes.PILOT, stage)
            if not trials.clean or len(first) != probes.PILOT:
                return first
            paths = probes.reads(service.live.histories(first), reference.fallback)
            layout = probes.pilot_layout(paths, commands)
            probe = probes.BurstProbe(uniform, layout, probes.TARGETED) if layout else None
            rest = gather(DeadlineController(probe) if probe else actor, count - probes.PILOT, stage)
            self.excitation.append(dict(start=start, eligible=bool(layout), bursts=probe.bursts if probe else 0))
            return first + rest

        with patch.object(trials, 'gather', scout):
            return super().propose(trials, reference, commands, seed)


def collect(design, identity, arm, namespace):
    if arm == BASE:
        return service.collect(design, identity, BASE, namespace)
    if arm != BURSTS:
        raise ValueError('select one of the two live excitation arms')
    method = Attempt()
    with (patch.object(service.frame.parents, 'restore', service.restore), patch.object(service.live, 'fit', service.checked_fit)):
        header, trace = service.frame.parents.collect(design, identity, BURSTS, method=method, namespace=namespace)
    if not trace.get('refused'):
        trace['recipe_excitation'] = method.excitation
    return header, trace


def paired(design, identity, namespace):
    header, primary = collect(design, identity, BASE, namespace)
    matched, adaptive = collect(design, identity, BURSTS, namespace)
    if header != matched:
        raise ValueError('both learners must face the same hidden edit and assessment clocks')
    return dict(header, arms={BASE: primary, BURSTS: adaptive})


def compare(case):
    translation, family, law, draw = case
    identity = family, law, draw
    offset = DepthEngraving.offset + translation * (DepthEngraving.modulus // 4)
    with patch.object(DepthEngraving, 'offset', offset):
        result = paired(disclosed, identity, NAMESPACE)
    records = service.trace_receipts(result)
    for record in records:
        trace = result['arms'][record['arm']]
        events = [row for row in trace.get('recipe_excitation', ()) if row['start'] >= result['switch']]
        record.update(translation=translation, eligible_repairs=sum(row['eligible'] for row in events),
                      post_edit_bursts=sum(row['bursts'] for row in events))
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    draws = DRAWS[:1] if args.smoke else DRAWS
    cases = list(product(range(4), (ENGRAVE,), ('observation',), draws))
    cases.extend(product((0,), (ENGRAVE,), ('stationary', 'aliased', 'misdirected'), draws))
    cases.extend((0, REFUSAL, law, draws[0]) for law in disclosed.regimes(REFUSAL))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for case in pool.map(compare, cases) for row in case])
