"""Measure protected proposal access and delay-model adequacy after disclosure."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_reward_contrast_development as return_design
from wide_transfer import structural_reply_recovery_external as design
from wide_transfer.panel import REGIMES


study, live = design.study, design.study.delayed
feedback = return_design.feedback
BASE_RECONSIDER = live.reconsider


def proposal_access(identity):
    counters = Counter()

    def observe(trials, reference, capability, seed, archive, *, captured, stats, **options):
        counters['reached'] += 1
        counters['foreign_archive'] += bool(archive and archive[0][0][0][0] != live.TAG)
        passive = captured.get(trials, {}).get('baseline')
        counters['passive'] += passive is not None
        counters['compact'] += return_design.direct.excitation.compact(passive)
        counters['passive_gate'] += live.plausibly_dense(passive)
        counters['eligible_budget'] += trials.available() >= live.FIT + live.CALIBRATION + live.SCREEN + live.slot.RESERVE
        return BASE_RECONSIDER(trials, reference, capability, seed, archive, captured=captured, stats=stats, **options)

    delayed = live.delay_counts()
    with (study.recovery.checked_recovery(watch_commands=True, repair_frame=True, repair_commands=True),
          live.checked_delay_route(delayed), patch.object(live, 'reconsider', observe)):
        result, _ = study.previous.live.run(design, identity, study.previous.PRIMARY,
                                            'disclosed-delay-access-triage', after_windows=True)
    trace, = result['arms'].values()
    transitions = sum(item['route'] == 'checked_terminal_transition_plan' for item in trace['trials'])
    return dict(zip(('family', 'law', 'draw'), identity, strict=True), **counters, **delayed,
                transition_proposals=transitions, final=trace['scores']['final']['gain'])


def model_assessment(identity):
    family, law, draw = identity
    with patch.dict(feedback.PANELS, {family: design}):
        shortlisted = return_design.compare((family, law, draw, False))
        model = feedback.compare(identity)
    return model, shortlisted


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    catalyst = design.tasks.CATALYST
    families = catalyst, design.tasks.OPTICS, design.tasks.VORTEX
    opportunities = ((family, law, draw) for family, draw in product(families, range(2265100, 2265104))
                     for law in design.regimes(family))
    models = product((catalyst,), REGIMES, range(2265000, 2265012))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output / 'access.csv', list(pool.map(proposal_access, opportunities)))
        cases = list(pool.map(model_assessment, models))
    write_csv(args.output / 'full-fit.csv', [row for model, _ in cases for row in model])
    write_csv(args.output / 'direction-fit.csv', [row for _, short in cases for row in short])
