"""Compare learned report features using independent protected evidence folds."""

from collections import Counter
from itertools import product
from unittest.mock import patch

import numpy as np

from wide_transfer import compact_readout_development as compact
from wide_transfer import composable_effect_external_panel as ranking
from wide_transfer import contextual_readout_contrasts as context
from wide_transfer import observed_effect_external_panel as sampling
from wide_transfer import pooled_source_window_development as producer
from wide_transfer import relative_report_order_development as relative


FAMILIES = {'ranking': ranking, 'sampling': sampling}
ARMS = 'separate_values', 'relative_order', 'evidence_selected'
LAWS = compact.LAWS
DRAWS = tuple(range(1969800, 1970056))
ENGINEERING = 1970999
RETURN_TRIALS = 40
PREDICTION_GAP = .001


def trajectory_features(visits, contrast):
    tally = Counter()
    for visit in visits:
        if contrast.mode.startswith(relative.TAG):
            _, first, second = contrast.mode.split(':')
            code = relative.rank_class(visit.readings, contrast.alphabets, (int(first), int(second)))
            tally[visit.command, (visit.cue, code)] += 1.
        else:
            for key, amount in context.features(visit.cue, visit.readings, contrast.alignment).items():
                tally[visit.command, key] += amount
    return tally


def heldout_error(fitter, samples, roles):
    errors = []
    for side in range(2):
        training, validation = samples[side::2], samples[1-side::2]
        model = fitter(training, roles, mode='pooled')
        prediction = []
        for group in (training, validation):
            estimates = []
            for _, visits in group:
                features = trajectory_features(visits, model)
                estimates.append(sum(count*model.coefficients.get(key, 0.) for key, count in features.items()))
            prediction.append(np.asarray(estimates))
        level = np.mean([value for value, _ in training]) - prediction[0].mean()
        actual = np.asarray([value for value, _ in validation])
        errors.extend((actual-prediction[1]-level)**2)
    return float(np.mean(errors))


def predictively_selected(samples, roles, *, mode):
    original = relative.ORIGINAL_FIT
    order = relative.comparison_fit
    if len(roles) == 2 and all(len(item.tokens) >= 2 for item in roles):
        separate_error = heldout_error(original, samples, roles)
        order_error = heldout_error(order, samples, roles)
        if order_error + PREDICTION_GAP < separate_error:
            return order(samples, roles, mode=mode)
    return original(samples, roles, mode=mode)


def case(identity):
    task, law, draw = identity
    fitters = (relative.ORIGINAL_FIT, relative.comparison_fit, predictively_selected)
    rows = {}
    for arm, fitter in zip(ARMS, fitters, strict=True):
        with (patch.object(compact, 'modern', FAMILIES[task]),
              patch.object(compact.readout, 'FIT_RESETS', RETURN_TRIALS),
              patch.object(compact, 'shared_roles', producer.pooled_roles),
              patch.object(context, 'fit', fitter), patch.object(context, 'restore', relative.restore)):
            trained = compact.trial(('current', law, draw, True, 'scoped'))
        approved = trained['audit'].get('status') == 'approved'
        type_used = trained['rules'][0][0][1] if trained['rules'] else None
        rows[arm] = dict(approved=approved, raw_gain=trained['raw_gain'],
                         offered=.95*trained['raw_gain'] if approved else 0.,
                         losses=trained['losses'], mode=type_used, charged=trained['charged'],
                         supported=len(trained['evidence']['roles']), audit=trained['audit'])
    return dict(family=FAMILIES[task].MEMORY_FAMILY, task=task, law=law, draw=draw, arms=rows)


def matrix(shards):
    return [dict(task=task, law=law, shard=shard) for task,law,shard in product(FAMILIES,LAWS,range(shards))]
