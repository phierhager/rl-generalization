"""Compare report representations by the decisions they make in protected trials."""

from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import compact_readout_development as compact
from wide_transfer import contextual_readout_contrasts as context
from wide_transfer import ranking_feature_selection as predictive
from wide_transfer import relative_report_order_development as relative
from wide_transfer import recurrent_pressure_admission_development as pressure
from wide_transfer import recurrent_randomized_service as service
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.pooled_source_window_development import pooled_roles
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


FAMILIES, LAWS = predictive.FAMILIES, predictive.LAWS
ARMS = 'separate_values', 'prediction_error', 'decision_return'
DRAWS = tuple(range(1971200, 1971456))
ENGINEERING = 1971999


def fit_bank(world, reference, seed, score, record=None):
    fitted = {}

    def capture(samples, roles, *, mode):
        base = relative.ORIGINAL_FIT(samples, roles, mode=mode)
        fitted.update(roles=roles, selected=0)
        if len(roles) != 2 or any(len(role.tokens) < 2 for role in roles):
            return base
        compare = relative.comparison_fit(samples, roles, mode=mode)
        if compare.mode.startswith(relative.TAG) and compare.decisions:
            fitted['contender'] = compare
            base_error = predictive.heldout_error(relative.ORIGINAL_FIT, samples, roles)
            contender_error = predictive.heldout_error(relative.comparison_fit, samples, roles)
            fitted['selected'] = int(contender_error + predictive.PREDICTION_GAP < base_error)
        return base

    with (patch.object(compact, 'shared_roles', pooled_roles),
          patch.object(compact.readout, 'FIT_RESETS', predictive.RETURN_TRIALS),
          patch.object(context, 'fit', capture)):
        rules, evidence = compact.propose(world, reference, seed, resegment=True, method='scoped',
                                          score=score, record=record)
    if not rules:
        return (), 0, evidence
    contender = fitted.get('contender')
    if contender is None:
        return (rules,), 0, evidence
    _, _, _, passive, markers, *_ = rules[0][0]
    comparison = context.encode(contender, fitted['roles'], passive, markers)
    (header, empty), *decisions = comparison
    return (rules, (((compact.TAG, *header[1:]), empty), *decisions)), fitted['selected'], evidence


def restore(reference, horizon, rules, *, evidence=False):
    with patch.object(context, 'restore', relative.restore):
        return compact.control(reference, horizon, rules, evidence=evidence)


def select(world, reader, reference, capability, floor, score, bank, seed):
    """Select with ordinary protected returns. The independent entry audit is downstream."""
    if len(bank) < 2:
        return 0 if bank else None, ()
    ordinary = capability.catalogue.ordinary
    actors = [restore(reference, reader.interface.horizon, rules, evidence=True) for rules in bank]
    random = Random(f'decision-bank-order:{seed}')
    eligible = set(range(len(actors)))
    outcomes, receipts = [[] for _ in actors], []
    for _ in range(service.SELECTION_RESETS):
        order = list(sorted(eligible))
        random.shuffle(order)
        for index in order:
            _, raw, charge, verified = authenticated_reset(world, reader, actors[index], ordinary, floor, score)
            receipts.append((index, raw, charge, verified))
            if not verified:
                return None, tuple(receipts)
            if raw < floor:
                eligible.remove(index)
            else:
                outcomes[index].append(raw)
    best = max(eligible, key=lambda index: (mean(outcomes[index]), -index), default=None)
    # Use the existing selection margin when the recurring arms are both feasible.
    if best == 1 and 0 in eligible and mean(outcomes[1])-mean(outcomes[0]) < service.LIFT*(1.-floor):
        best = 0
    return best, tuple(receipts)


def checked_trials(world):
    return CheckedTrials(EvidenceEpisodes(world, world.read_before_action))


def admit_and_assess(panel, family, law, seed, rules, upstream_charge):
    world = panel.Episodes(family, law, 0, f'{seed}:entry')
    try:
        reference, cap, floor = panel.reference(world), world.pressure_capability(), world.baseline
        record = dict(status='proposal_missing')
        if rules:
            if upstream_charge + len(entry.schedule(cap, seed))*(world.interface.horizon+1) > entry.TOTAL:
                record = dict(status='lease_budget')
            else:
                with patch.object(pressure, 'control', restore):
                    _, record = entry.short_admission(world, checked_trials(world), reference, cap,
                                                      (0., compact.TAG, rules), floor, lambda _: world.raw, seed,
                                                      reset=authenticated_reset)
                entry.verify_admission(record, cap, floor, world.interface.horizon+1, seed)
        charged = upstream_charge+world.spent
    finally:
        world.close()

    world = panel.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        approved = record['status'] == 'approved'
        reference, cap = panel.reference(world), world.pressure_capability()
        actor = (restore(reference, world.interface.horizon, rules, evidence=True)
                 if approved else DeadlineController(reference))
        reader = checked_trials(world)
        outcomes = [authenticated_reset(world, reader, actor, cap.catalogue.ordinary, floor, lambda _: world.raw)
                    for _ in range(compact.ASSAY)]
        if not all(verified for _, _, _, verified in outcomes):
            raise ValueError('a fresh assessment must return its authenticated pressure')
        raw = (mean(value for _, value, _, _ in outcomes)-floor)/(panel.ceiling(family, law)-floor)
        return dict(approved=approved, raw_gain=raw, offered=.95*raw if approved else 0., charged=charged,
                    losses=sum(value < floor for _, value, _, _ in outcomes), audit=record,
                    mode=rules[0][0][1] if rules else None, floor=floor)
    finally:
        world.close()


def case(identity):
    task, law, draw = identity
    panel = FAMILIES[task]
    family = panel.MEMORY_FAMILY
    seed = f'disclosed-decision-selection:v1:{family}:{draw}'
    world = panel.Episodes(family, law, 0, f'{seed}:fit')
    try:
        reference, cap, floor = panel.reference(world), world.pressure_capability(), world.baseline
        score = lambda _: world.raw
        bank, predicted, evidence = fit_bank(world, reference, seed, score)
        fit_charge = world.spent
        selected, trials = select(world, checked_trials(world), reference, cap, floor, score, bank, seed)
        selection_charge = world.spent-fit_charge
        if selection_charge != sum(trial[2] for trial in trials):
            raise ValueError('every protected comparison trial must be charged')
    finally:
        world.close()
    support = len(evidence.get('roles', ()))
    selections = (0 if bank else None, predicted if bank else None, selected)
    choices = {}
    for arm, index in zip(ARMS, selections, strict=True):
        extra = selection_charge if arm == 'decision_return' else 0
        result = admit_and_assess(panel, family, law, seed, bank[index] if index is not None else (), fit_charge+extra)
        choices[arm] = dict(result, supported=support, screening_charge=extra)
    return dict(family=family, task=task, law=law, draw=draw, arms=choices, selection=trials,
                fit_charge=fit_charge)


matrix = predictive.matrix
