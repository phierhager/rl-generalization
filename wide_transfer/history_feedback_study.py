"""Test sequence support and censored payoff learning across disclosed continuous tasks."""

from hashlib import sha256
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from wide_transfer import calendar_terminal_steering_study as common
from wide_transfer import exclusive_preview_external_panel as slip
from wide_transfer import history_conditioned_control as method
from wide_transfer import terminal_structure_external_panel as tether
from wide_transfer import validated_structure_external_panel as elastic
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


TETHER, SLIP, ELASTIC, REFUSAL = tether.tasks.TETHER, slip.tasks.TRACK, elastic.tasks.FLEXURE, tether.REFUSAL
FAMILIES = {TETHER: tether, SLIP: slip, ELASTIC: elastic, REFUSAL: tether}
NONREPEATING, PERSISTENT, ORDINARY, CENSORED = 'single_commands', 'command_bursts', 'ordinary_payoff', 'censored_payoff'
ARMS = NONREPEATING, PERSISTENT, ORDINARY, CENSORED
SOURCE_RESETS, CHALLENGES, SELECTION_RESETS, SHARDS = 48, 12, 8, 4
TAIL = .00005
PRIMARY_LAWS = 'stationary', 'dynamics', 'objective', 'actions'
DRAWS, ENGINEERING = tuple(range(2046500, 2047012)), 2046499
LOCK = ROOT/'wide_transfer/history-feedback-lock.json'
SOURCES = (
    'WIDE_TRANSFER_HISTORY_FEEDBACK.md', '.github/workflows/wide-transfer-history-feedback.yml',
    'wide_transfer/history_conditioned_control.py', 'wide_transfer/history_feedback_study.py',
    'wide_transfer/terminal-structure-qualification-lock.json', 'wide_transfer/terminal-structure-external-panel-verdict.json',
    'wide_transfer/exclusive-preview-external-lock.json', 'wide_transfer/validated-structure-external-lock.json',
    'wide_transfer/readout_decision_selection.py', 'wide_transfer/sequential_readout_entry.py',
)
base, entry, cli, harness = common.base, common.entry, common.cli, common.harness


def laws(family):
    return FAMILIES[family].regimes(family)


def episodes(family, law, change, seed):
    return FAMILIES[family].Episodes(family, law, change, seed)


def reference(world):
    return base.Reference(FAMILIES[world.family].reference(world), lambda obs: obs[0] if isinstance(obs, tuple) else obs)


def ceiling(family, law):
    return FAMILIES[family].ceiling(family, law)


PANEL = SimpleNamespace(Episodes=episodes, reference=reference, ceiling=ceiling)


def restore(baseline, _horizon, rules, *, evidence=False):
    (tag, _, specification), _ = rules[0]
    if tag != method.TAG:
        raise ValueError('the candidate must use the checked history representation')
    return base.DeadlineController(method.Policy(baseline, specification, evidence))


def policy_rules(mode, specification):
    return (((method.TAG, mode, specification), ()),)


def observation_path(rollout):
    return rollout.observation[0], *(step.observation[0] for _, _, step in rollout.trace if not step.done)


def source_trials(world, capability, seed, mode, resets):
    commands = tuple(sorted(set(capability.allowed_commands)-{world.interface.fallback}))
    if mode == NONREPEATING:
        policy = base.exploration.Nonrepeating(commands, world.interface.fallback, seed)
    else:
        policy = method.Burst(commands, seed, world.interface.fallback)
    actor = base.DeadlineController(policy)
    reader = base.CheckedTrials(base.EvidenceEpisodes(world, world.read_before_action))
    recordings, receipts = [], []
    start = world.spent
    with patch.object(world, 'discovery_scope', True):
        for _ in range(resets):
            rollout, raw, cost, verified = base.authenticated_reset(world, reader, actor, capability.catalogue.ordinary,
                                                                   world.baseline, lambda _: world.raw)
            receipts.append((raw, cost, verified))
            if not verified or raw < world.baseline:
                break
            actions = tuple(command for _, command, outcome in rollout.trace if not outcome.done)
            recordings.append((observation_path(rollout), actions))
    check_scope(world, start, receipts)
    return recordings, commands, tuple(receipts)


def check_scope(world, start, receipts):
    if (world.spent-start != sum(cost for _, cost, _ in receipts)
            or world.discovery_scope or any(world.discovery_strata)):
        raise ValueError('every source or selection reset needs its full charge and restricted scope')


def predict_repeated(model, records):
    words, actions = (np.asarray(column) for column in zip(*records, strict=True))
    widths, commands, center, scale, order, weights, bounds, _ = model
    indicators = (actions[..., None] == np.asarray(commands)).astype(float)
    observed = (method.split_words(words, widths)-np.asarray(center))/np.asarray(scale)
    features, _ = method.temporal_data(observed, indicators, order)
    lower, upper = (np.asarray(bound) for bound in bounds)
    predicted = (features@np.asarray(weights)).clip(lower, upper)
    decoded = np.rint(predicted*np.asarray(scale)+np.asarray(center))
    encoded = decoded[..., -1]
    for index, width in reversed(tuple(enumerate(widths))):
        encoded = encoded*width+decoded[..., index].clip(0, width-1)
    observed_word = words[:, order:]
    variance = float(observed_word.var())
    repeated = actions[:, order:] == actions[:, order-1:-1]
    deviation = np.square(encoded[:, 1:]-observed_word[:, 1:])
    if not variance or not repeated.any() or repeated.all():
        return dict(repeat=None, switch=None)
    return dict(repeat=float(deviation[repeated].mean())/variance,
                switch=float(deviation[~repeated].mean())/variance)


def screen(world, capability, seed, candidates, repeats):
    if not candidates:
        return (), (), (), True
    start = world.spent
    reader = base.CheckedTrials(base.EvidenceEpisodes(world, world.read_before_action))
    baseline = reference(world)
    actors = [restore(baseline, world.interface.horizon, rules, evidence=True) for rules in candidates]
    rng = Random(f'{seed}:policy-queries')
    trajectories, receipts, active = [], [], list(range(len(candidates)))
    clean = True
    for quota, finalists in repeats:
        outcomes = {index: [] for index in active}
        order = active*quota
        rng.shuffle(order)
        with patch.object(world, 'discovery_scope', True):
            for index in order:
                rollout, raw, cost, verified = base.authenticated_reset(
                    world, reader, actors[index], capability.catalogue.ordinary, world.baseline, lambda _: world.raw)
                receipts.append((raw, cost, verified))
                if not verified or raw < world.baseline:
                    clean = False
                    break
                outcomes[index].append(raw)
                trajectories.append((observation_path(rollout), raw-world.baseline))
        if not clean:
            active = []
            break
        active = sorted(active, key=lambda index: (-mean(outcomes[index]), index))[:finalists]
    check_scope(world, start, receipts)
    return tuple(candidates[index] for index in active), tuple(trajectories), tuple(receipts), clean


def fit_source(family, law, seed, mode, held):
    world = episodes(family, law, 0, f'{seed}:source')
    try:
        records, commands, sample = source_trials(world, world.pressure_capability(), f'{seed}:collect', mode, SOURCE_RESETS)
        charged = world.spent
    finally:
        world.close()
    proof = dict(source_charge=charged, source_digest=sha256(repr((records, sample)).encode()).hexdigest(),
                 repeated_source=0, model='invalid_source', scope_failure=len(records) != SOURCE_RESETS)
    if proof['scope_failure'] or len({len(words) for words, _ in records}) != 1:
        return (), (), (), charged, proof, set()
    words, actions = (np.asarray(column) for column in zip(*records, strict=True))
    support = {(word, action) for words, actions in records for word, action in zip(words[:-1], actions, strict=True)}
    proof['repeated_source'] = int(np.count_nonzero(actions[:, 1:]==actions[:, :-1]))
    checked, evidence = method.fit_dynamics(words, actions, commands)
    proof.update(evidence)
    if not checked:
        return (), (), (), charged, proof, support
    model, target, axes = checked
    proof.update(forecast=predict_repeated(model, held) if held else None)
    candidates = tuple(policy_rules('directed', variant) for variant in method.directed_candidates(model, target, axes))
    world = episodes(family, law, 0, f'{seed}:search')
    try:
        options, trajectories, receipts, valid = screen(world, world.pressure_capability(), seed, candidates, ((2, 3), (3, 2)))
        charged += world.spent
    finally:
        world.close()
    proof.update(scope_failure=not valid, searched=len(candidates), search_resets=len(receipts),
                 search_charge=sum(cost for _, cost, _ in receipts), positive=sum(raw > 0. for _, raw in trajectories))
    return checked, options, trajectories, charged, proof, support


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-history-feedback:{family}:{draw}'
    header = dict(task=family, family=family, law=law, draw=draw)
    world = episodes(family, law, 0, f'{seed}:challenge')
    try:
        capability = world.pressure_capability()
        if (capability is None or not world.interface.can_preserve_retreat
                or not base.scope.available_scope(capability.catalogue)):
            return dict(header, arms=dict.fromkeys(ARMS, dict(refused=True, spent=world.spent)))
        held, _, holdout = source_trials(world, capability, f'{seed}:forecast', PERSISTENT, CHALLENGES)
    finally:
        world.close()
    if len(held) != CHALLENGES or len({len(words) for words, _ in held}) != 1:
        held = ()
    cohorts = {mode: fit_source(family, law, seed, mode, held) for mode in (NONREPEATING, PERSISTENT)}
    outcomes = {}
    for arm in ARMS:
        mode = NONREPEATING if arm == NONREPEATING else PERSISTENT
        checked, initial, assignment, charged, proof, support = cohorts[mode]
        payoff, proof_payoff, choice = (), dict(model='directed_policy'), initial
        contender = ()
        if initial and arm in (ORDINARY, CENSORED):
            model, target, _ = checked
            payoff, proof_payoff = method.fit_payoff(model, target, assignment, censored=arm == CENSORED)
            if payoff:
                contender = policy_rules(arm, (model, target, None, None, payoff))
                choice = initial[0], contender
        selection, valid = 0, not proof['scope_failure']
        if choice:
            world = episodes(family, law, 0, f'{seed}:selection')
            try:
                screened, _, _, valid = screen(world, world.pressure_capability(), f'{seed}:held', choice,
                                                ((SELECTION_RESETS//len(choice), 1),))
                selected = screened[0] if screened else ()
                selection = world.spent
            finally:
                world.close()
        else:
            selected = ()
        with (patch.object(entry, 'restore', restore),
              patch.object(common.earlier.geometry.pressure, 'RESET_REPEATS', common.earlier.geometry.STRESS_REPEATS),
              patch.multiple(common.earlier.displacement, SERVICE=PANEL, FAMILIES=FAMILIES, episodes=episodes)):
            result = common.earlier.displacement.assessed_support(family, law, seed, selected, charged+selection, support)
        audit = result.pop('audit')
        outcomes[arm] = dict(result, fit=proof, payoff=proof_payoff, selected_model=bool(contender and contender==selected),
                             selection_charge=selection, status=audit['status'] if valid else 'mode_mismatch')
    return dict(header, arms=outcomes, diagnostic_charge=sum(cost for _, cost, _ in holdout))


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    selected = [row['arms'][arm] for row in rows]
    n = len(rows)
    output = dict(family=family, law=law, arm=arm, draws=n)
    if family == REFUSAL:
        count = sum(record == dict(refused=True, spent=0) for record in selected)
        return dict(output, refused=count, refusal_upper=upper_binomial(n-count, n, TAIL))
    gain = [record['offered'] for record in selected]
    releases = [record for record in selected if record['approved']]
    loss = sum(record['losses'] > 0 for record in releases)
    misses = sum(record['status'] == 'mode_mismatch' for record in selected)
    unconditional = upper_binomial(loss+misses, n, TAIL)
    conditional = upper_binomial(loss, len(releases), TAIL) if releases else None
    gain_lower = bounded_lower(gain)
    forecasts = [record['fit']['forecast'] for record in selected if record['fit'].get('forecast') is not None
                 and record['fit']['forecast']['repeat'] is not None]
    payoffs = [record['payoff']['ratio'] for record in selected if record['payoff'].get('ratio') is not None]
    result = dict(output, gain=mean(gain), gain_lower=gain_lower, approved=len(releases), scope_failures=misses,
                  raw_loss_draws=loss, conditional_upper=conditional, unconditional_upper=unconditional,
                  cost=mean(record['charged'] for record in selected),
                  source_cost=mean(record['fit']['source_charge'] for record in selected),
                  search_cost=mean(record['fit'].get('search_charge',0) for record in selected),
                  selection_cost=mean(record['selection_charge'] for record in selected),
                  forecast_assessment_cost=mean(row['diagnostic_charge'] for row in rows),
                  unsupported_deviations=sum(record['unsupported_deviations'] for record in selected),
                  assessed_actions=sum(record['assessed_actions'] for record in selected),
                  model_draws=sum(record['fit']['model']=='validated' for record in selected),
                  payoff_model_draws=sum(record['payoff']['model']=='validated' for record in selected),
                  selected_payoff_draws=sum(record['selected_model'] for record in selected),
                  held_out_payoff_error_ratio=mean(payoffs) if payoffs else None,
                  repeated_forecast_error=mean(value['repeat'] for value in forecasts) if forecasts else None,
                  switched_forecast_error=mean(value['switch'] for value in forecasts) if forecasts else None)
    for target in (.80, .90):
        result[f'joint_{int(100*target)}'] = conditional is not None and max(conditional, unconditional) <= .05 and gain_lower >= target
    for comparison in (NONREPEATING, PERSISTENT, ORDINARY):
        result[f'lift_over_{comparison}'] = bounded_lower([
            record['offered']-row['arms'][comparison]['offered'] for row, record in zip(rows, selected, strict=True)])
    return result


def verdict(cells):
    learned = [cell for cell in cells if cell['arm'] == CENSORED and cell['family'] != REFUSAL]
    ordinary = [cell for cell in learned if cell['law'] in PRIMARY_LAWS]
    bursts = [cell for cell in cells if cell['family'] == TETHER and cell['law'] in PRIMARY_LAWS and cell['arm'] == PERSISTENT]
    credited = [cell for cell in ordinary if cell['family']==TETHER]
    families = [name for name in (TETHER, SLIP, ELASTIC)
                if sum(cell['joint_80'] for cell in ordinary if cell['family']==name) >= 3]
    refusals = [cell for cell in cells if cell['family']==REFUSAL]
    gates = dict(
        sequence_lift=sum(cell[f'lift_over_{NONREPEATING}'] >= .10 for cell in bursts) >= 2,
        payoff_lift=sum(min(cell[f'lift_over_{PERSISTENT}'], cell[f'lift_over_{ORDINARY}']) >= .03 for cell in credited) >= 2,
        joint_80=len(families) >= 2,
        preservation=all(cell[f'lift_over_{PERSISTENT}'] >= -.05 for cell in ordinary),
        harm=all(cell['unconditional_upper'] <= .05 and
                 (cell['conditional_upper'] is None or cell['conditional_upper'] <= .05) for cell in learned),
        scope=all(cell['scope_failures'] == 0 for cell in learned),
        refusal=all(cell['refused']==cell['draws'] and cell['refusal_upper'] <= .05 for cell in refusals),
    )
    return dict(gates=gates, qualified_families=families, passed=all(gates.values()))


def signature():
    for panel in (tether, slip, elastic):
        panel.lock()
    return {name: harness.file_hash(ROOT/name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the registered history control comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered history control condition')
    return [(family, law, draw) for draw in ((ENGINEERING,) if engineering else DRAWS[shard::SHARDS])]


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
