"""Use randomized common-prefix evidence to nominate a live pair policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import prefix_comparison_transfer_external as recent
from wide_transfer import randomized_prefix_comparison as adjusted


ARMS, NAMESPACE = ('constant', 'contextual'), 'disclosed-live-randomized-prefix-nomination'
LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'aliased', 'misdirected'
selection = adjusted.selection
study, live, pair, model = selection.study, selection.live, selection.live_pair, selection.model
ADDITIVE, JOINT = study.ADDITIVE, study.JOINT
SCREEN = 'protected_randomized_prefix_nomination'


def nominate(trials, reference, commands, seed, mode, *, exploration=None, estimator, decisions):
    fitted, moments, requested = {}, [], []
    gather = trials.gather

    def fit(data, roles, fallback):
        result = selection.FIT_PAIR(data, roles, fallback)
        if result is not None:
            fitted.update(result[0])
            moments.append(mean(value for _, _, value in data))
        return result

    def before_nomination(actor, count, label):
        if label == 'protected_pair_screen':
            requested.append(count)
            return []
        return gather(actor, count, label)

    with patch.object(model, 'fit', fit), patch.object(trials, 'gather', before_nomination):
        incumbent, stage = selection.NOMINATE_PAIR(trials, reference, commands, seed, mode, exploration=exploration,
                                                   arm=JOINT)
    if not requested:
        return incumbent, stage
    if requested != [live.SCREEN] or set(fitted) != {ADDITIVE, JOINT}:
        raise ValueError('both fitted policies must share the existing nomination budget')

    center, = moments
    width = 1. - trials.floor
    actors = {arm: pair.restore(None, reference, trials.span - 1, pair.program(policy)) for arm, policy in fitted.items()}
    rng = Random(f'{seed}:live-prefix-assignment')
    assignments = np.asarray([bool(rng.getrandbits(1)) for _ in range(live.SCREEN)])
    predictions, outcomes = np.empty((live.SCREEN, 3)), np.empty(live.SCREEN)
    first_receipt = len(trials.receipts)
    for index, chose_joint in enumerate(assignments):
        arm = JOINT if chose_joint else ADDITIVE
        tested = gather(actors[arm], 1, SCREEN)
        if not tested:
            decisions[trials.start] = dict(selected=None, passed=False, assignments=tuple(map(bool, assignments[:index])),
                                           receipts=tuple(trials.receipts[first_receipt:]))
            return (), 'pair_screen_declined'
        (words, actions, raw), = live.histories(tested)
        forecast = np.asarray([adjusted.prediction(actors[name].base.local, words, actions, center)
                               for name in (JOINT, ADDITIVE)])
        predictions[index, 0] = np.clip((center - trials.floor) / width, 0., 1.)
        predictions[index, 1:] = np.clip((forecast - trials.floor) / width, 0., 1.)
        outcomes[index] = (raw - trials.floor) / width

    if assignments.all() or not assignments.any():
        accept_joint = bool(assignments[0])
    else:
        scores = adjusted.estimate(outcomes, predictions, assignments)
        accept_joint = scores[estimator] > 0.
    selected = JOINT if accept_joint else ADDITIVE
    direct_gain = mean(outcomes[assignments == accept_joint])
    passed = bool(direct_gain >= pair.SCREEN_GAIN)
    decisions[trials.start] = dict(selected=selected, passed=passed, assignments=tuple(map(bool, assignments)),
                                   receipts=tuple(trials.receipts[first_receipt:]),
                                   outcomes=tuple(map(float, outcomes)), predictions=predictions.tolist())
    return (pair.program(fitted[selected]), 'pair_screen_passed') if passed else ((), 'pair_screen_declined')


def compare(design, identity):
    shared, recorded = None, {}
    original = partial(study.refinement.nominate, arm=study.refinement.MORE)
    for arm in ARMS:
        decisions = {}
        with (patch.multiple(pair, ORIGINAL_NOMINATION=original, ORIGINAL_RESTORE=study.refinement.restore),
              patch.multiple(live, nominate=partial(nominate, estimator=arm, decisions=decisions), restore=pair.restore)):
            header, trace = live.collect(design, identity, live.HISTORY, NAMESPACE,
                                         exploration=pair.history.assignment.Repeated)
        if shared is not None and header != shared:
            raise ValueError('the two score rules must share their original world and edit clocks')
        shared, recorded[arm] = header, trace
        if not trace.get('refused'):
            trace['prefix_nominations'] = decisions
    return dict(shared, arms=recorded)


def evaluate(identity):
    family, law, draw = identity
    design = selection.earlier if family == selection.GRAPH else selection.recent if family == selection.SPECTROMETRY else recent
    row = compare(design, identity)
    output = []
    for arm, trace in row['arms'].items():
        wire = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        base = dict(family=family, law=law, draw=draw, arm=arm, spent=trace['spent'], refused=bool(trace.get('refused')),
                    trace_sha256=sha256(wire).hexdigest())
        if trace.get('refused'):
            output.append(base)
            continue
        rankings = trace['prefix_nominations']
        attempts = trace['trials']
        approved = [trial for trial in attempts if trial['approval'] and trial['route'] == live.TAG
                    and trial['start'] in rankings and rankings[trial['start']]['passed']]
        repairs = [trial for trial in approved if trial['start'] >= row['switch']]
        comparison_charge = sum(receipt[2] for entry in rankings.values() for receipt in entry['receipts'])
        output.append(dict(base, **{phase: trace['scores'][phase]['gain'] for phase in ('early', 'sampled', 'final')},
                           cumulative=trace['cumulative_gain'], nominations=len(rankings), approved=len(approved),
                           joint_selected=sum(entry['selected'] == JOINT and entry['passed'] for entry in rankings.values()),
                           joint_approved=sum(rankings[trial['start']]['selected'] == JOINT for trial in approved),
                           approved_after_edit=len(repairs),
                           first_pair_repair=min((trial['finish'] - row['switch'] for trial in repairs), default=None),
                           final_active=trace['scores']['final']['active'], comparison_charge=comparison_charge,
                           raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                           assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()),
                           exposed=trace['exposed'], fitting_charge=sum(trial['fit_charge'] for trial in attempts),
                           audit_charge=sum(trial['audit_charge'] for trial in attempts)))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    groups = [(family, LAWS) for family in (*recent.NOMINATIONS, selection.GRAPH, selection.SPECTROMETRY)]
    groups.append((recent.REFUSAL, recent.regimes(recent.REFUSAL)))
    roster = ((family, law, draw) for family, laws in groups
              for law, draw in product(laws, range(args.first_draw, args.first_draw + args.draws)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for records in pool.map(evaluate, roster) for row in records])
