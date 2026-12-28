"""Engineering replay of complete readout selection under unannounced changes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import compact_readout_development as compact
from wide_transfer import composable_effect_portfolio as portfolio
from wide_transfer import contextual_readout_proposals as contextual
from wide_transfer import evidence_selected_representation as selection
from wide_transfer import ranking_feature_selection as predictive
from wide_transfer import readout_decision_selection as decision
from wide_transfer import relative_report_order_development as relative
from wide_transfer import recurrent_randomized_service as service


ARMS = 'predictive_readout', 'decision_readout'
MARKERS = dict.fromkeys(ARMS)
DRAWS = (1971600, 1971601)
LAWS = 'stationary', 'dynamics', 'objective'
PANELS = {name:portfolio.Evaluation(f'disclosed-live-readout-selection:v1:{name}', panel.FAMILIES, panel.regimes,
                                    panel.Episodes, panel.reference, panel.witness, panel.floor, panel.raw_return,
                                    panel.ceiling, nominations=panel.NOMINATIONS)
          for name, panel in decision.FAMILIES.items()}
PORTFOLIO_RUN, PORTFOLIO_CONTROL = portfolio.run, portfolio.control
COMPACT_BUILD, COMPACT_PROPOSE = portfolio.compact_build, compact.propose
ARCHIVE, ARCHIVE_TRANSLATE = selection.transport.Repair, portfolio.TRANSLATE


def control(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0] == compact.TAG:
        return decision.restore(reference, horizon, rules, evidence=evidence)
    return PORTFOLIO_CONTROL(reference, horizon, rules, evidence=evidence)


def estimate(contrast, visits):
    if contrast.mode.startswith(relative.TAG):
        return sum(weight*contrast.coefficients.get(key, 0.)
                   for key, weight in predictive.trajectory_features(visits, contrast).items())
    return contextual.estimate(contrast, visits)


def translate(rules, relabeling):
    moved = ARCHIVE_TRANSLATE(rules, relabeling)
    if not rules[0][0][1].startswith(relative.TAG):
        return moved
    (header, empty), *tail = moved
    tag, mode, _, *rest = header
    codes = tuple((cue, command, delays, tuple(mapping[token] for token in ordered))
                  for (cue, command, delays, ordered), mapping in zip(rules[0][0][2], relabeling, strict=True))
    return (((tag, mode, codes, *rest), empty), *tail)


def build(arm, model, world, reference, capability, deadline, seed, floor, score):
    def propose(native, estimator, fit_seed, *, resegment, method, score, record):
        if not resegment or method != 'scoped':
            raise ValueError('share the existing protected request segmentation')
        with patch.object(compact, 'propose', COMPACT_PROPOSE):
            bank, predicted, evidence = decision.fit_bank(native, estimator, fit_seed, score, record)
        chosen, trials = (predicted if bank else None), ()
        reserve = world.spent + 2*service.SELECTION_RESETS*(world.interface.horizon+1)
        if arm == ARMS[1] and len(bank) == 2 and reserve <= deadline:
            chosen, trials = decision.select(native, decision.checked_trials(native), estimator,
                                             capability, floor, score, bank, fit_seed)
            for _, raw, used, valid in trials:
                record(raw, used, valid)
        return (bank[chosen] if chosen is not None else ()), dict(evidence, decision_bank=len(bank),
                prediction_choice=predicted, candidate_choice=chosen, screening=trials,
                screening_budget=reserve<=deadline)

    with patch.object(compact, 'propose', propose):
        return COMPACT_BUILD(model, world, reference, capability, deadline, seed, floor, score)


def run(world, reference, seed, floor, score, arm, **kwargs):
    transport = partial(ARCHIVE, controller=control, predict=estimate)
    with (patch.object(portfolio, 'compact_build', partial(build, arm)),
          patch.object(portfolio, 'TRANSLATE', translate),
          patch.object(selection.transport, 'Repair', transport)):
        return PORTFOLIO_RUN(world, reference, seed, floor, score, portfolio.PRIMARY, **kwargs)


def case(identity, *, verify_attempt=None):
    task, law, draw = identity
    family = decision.FAMILIES[task].MEMORY_FAMILY
    panel = PANELS[task]
    with patch.multiple(portfolio, ARMS=ARMS, MARKERS=MARKERS, PRIMARY=ARMS[1], run=run, control=control):
        row = panel.case(family, law, draw)
        portfolio.validate(panel, row, (family, law, draw))
    baseline, width = row['baseline']['value'], row['ceiling']-row['baseline']['value']
    arms = {}
    for arm, ledger in row['arms'].items():
        steps = ledger['receipt']['attempts']
        if verify_attempt is not None:
            for index, item in enumerate(steps):
                verify_attempt(item, panel.families[family].horizon+1, panel.enforced_floor(family, law),
                               f'{panel.namespace}:{family}:{draw}:{index}')
        fits = [fitted for item in steps if (fitted:=item['fitted'].get('compact')) is not None]
        for fitted in fits:
            if fitted.get('screening') and tuple(fitted['resets'][-len(fitted['screening']):]) != tuple(
                    (raw, used, valid) for _, raw, used, valid in fitted['screening']):
                raise ValueError('screening must contribute charged source resets')
        arms[arm] = dict(gain={phase:(item['offered_value']-baseline)/width
                               for phase,item in ledger['scores'].items()},
                         exposure={phase:item['offered_disagreement'] for phase,item in ledger['scores'].items()},
                         harm={phase:item['offered_harm'] for phase,item in ledger['scores'].items()},
                         paid_loss=ledger['paid'],
                         alarms=ledger['alarms'], live_losses=ledger['live_losses'],
                         raw_losses=ledger['raw_losses'],
                         attempts=[dict(start=item['start'], fit=item['audit']['start']-item['start'], end=item['finish'],
                                        approved=item['approved'], audit=item['audit']['status'],
                                        post_edit=item['start']>=row['switch'],
                                        mode=item['rules'][0][0][1] if item['rules'] and
                                        item['rules'][0][0][0]==compact.TAG else None,
                                        timing_status=item['fitted'].get('timing_status'),
                                        timing_charge=item['fitted'].get('timing_charge', 0),
                                        screening_charge=sum(reset[2] for reset in item['fitted'].get(
                                            'compact', {}).get('screening', ())))
                                   for item in steps])
    return dict(task=task, family=family, law=law, draw=draw, switch=row['switch'], early=row['early_clock'],
                clocks=dict(zip(portfolio.PHASES, (*row['clocks'],row['early_clock']), strict=True)), arms=arms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_json(args.output, list(pool.map(case, product(PANELS, LAWS, DRAWS))))
