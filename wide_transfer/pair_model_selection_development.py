"""Use the existing protected nomination budget to choose between pair models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import adaptive_evidence_transfer_external as earlier
from wide_transfer import pair_credit_transfer_external as recent
from wide_transfer import pair_credit_transfer_runner as study
from wide_transfer import paired_event_live_development as live_pair


SELECTED = 'return_screened_pair_model'
ARMS = (*study.ARMS, SELECTED)
NAMESPACE = 'disclosed-live-pair-model-selection'
GRAPH = 'irreversible_two_view_graph_cut'
SPECTROMETRY = 'irreversible_dual_exposure_spectrometry'
CONTROL_FAMILIES = 'stochastic_irreversible_ring_alignment', 'stochastic_restless_redundancy_selection'
LAWS = 'stationary', 'dynamics', 'observation', 'aliased', 'misdirected'
model, live, refinement = live_pair.paired, study.live, study.refinement
FIT_PAIR, NOMINATE_PAIR = model.fit, live_pair.nominate


def nominate(trials, reference, commands, seed, mode, *, exploration=None, choices):
    fitted = {}
    requested = []
    gather = trials.gather

    def fit(data, roles, fallback):
        terms = FIT_PAIR(data, roles, fallback)
        if terms is not None:
            fitted.update(terms[0])
        return terms

    def only_fit(actor, count, label):
        if label == 'protected_pair_screen':
            requested.append(count)
            return []
        return gather(actor, count, label)

    with patch.object(model, 'fit', fit), patch.object(trials, 'gather', only_fit):
        original, stage = NOMINATE_PAIR(trials, reference, commands, seed, mode, exploration=exploration,
                                        arm=study.JOINT)
    if not requested:
        return original, stage
    if requested != [live.SCREEN] or set(fitted) != {study.ADDITIVE, study.JOINT} or live.SCREEN % 2:
        raise ValueError('screen both pair fits with the original even interaction allowance')

    rules = {name: live_pair.program(actor) for name, actor in fitted.items()}
    actors = {name: live_pair.restore(None, reference, trials.span - 1, program) for name, program in rules.items()}
    schedule = [study.ADDITIVE, study.JOINT] * (live.SCREEN // 2)
    Random(f'{seed}:paired-model-screen').shuffle(schedule)
    collected = {name: [] for name in fitted}
    for name in schedule:
        measured = gather(actors[name], 1, 'protected_pair_model_comparison')
        if not measured:
            return (), 'pair_screen_declined'
        collected[name].append(measured[0][1])
    averages = {name: mean(values) for name, values in collected.items()}
    winner = max((study.ADDITIVE, study.JOINT), key=averages.__getitem__)
    accepted = averages[winner] >= trials.floor + live_pair.SCREEN_GAIN * (1 - trials.floor)
    choices[trials.start] = winner, accepted
    return (rules[winner], 'pair_screen_passed') if accepted else ((), 'pair_screen_declined')


def compare(design, identity):
    row = study.compare(design, identity, NAMESPACE)
    tested = {}
    inherited = partial(refinement.nominate, arm=refinement.MORE)
    with (patch.multiple(live_pair, ORIGINAL_NOMINATION=inherited, ORIGINAL_RESTORE=refinement.restore),
          patch.multiple(live, nominate=partial(nominate, choices=tested), restore=live_pair.restore)):
        shared, trace = live.collect(design, identity, live.HISTORY, NAMESPACE, exploration=live_pair.history.assignment.Repeated)
    if shared != {key: value for key, value in row.items() if key != 'arms'}:
        raise ValueError('compare all nominees in the same world and edit clocks')
    trace['compared_models'] = tested
    row['arms'][SELECTED] = trace
    return row


def evaluate(identity):
    family, law, draw = identity
    design = earlier if family in (GRAPH, earlier.REFUSAL) else recent
    outcome = compare(design, identity)
    rows = []
    for arm, trace in outcome['arms'].items():
        base = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')), spent=trace['spent'])
        if trace.get('refused'):
            rows.append(base)
            continue
        tested = trace.get('compared_models', {})
        approved = {record['start'] for record in trace['trials'] if record['approval'] and record['route'] == live.TAG}
        records = {name: sum(result == (name, True) for result in tested.values())
                   for name in (study.ADDITIVE, study.JOINT)}
        rows.append(dict(base, **{phase: trace['scores'][phase]['gain'] for phase in ('early', 'sampled', 'final')},
                         cumulative=trace['cumulative_gain'], raw=trace['any_raw_loss'], paid=trace['paid_loss'],
                         scope=trace['scope_failure'], assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()),
                         compared=len(tested), additive_selected=records[study.ADDITIVE], joint_selected=records[study.JOINT],
                         compared_admissions=sum(start in approved and passed for start, (_, passed) in tested.items()),
                         fit_charge=sum(record['fit_charge'] for record in trace['trials'])))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    designs = [(family, LAWS) for family in (GRAPH, SPECTROMETRY, *CONTROL_FAMILIES)]
    designs.extend((design.REFUSAL, design.regimes(design.REFUSAL)) for design in (earlier, recent))
    cases = ((family, law, draw) for family, laws in designs
             for law, draw in product(laws, range(args.first_draw, args.first_draw + args.draws)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])
