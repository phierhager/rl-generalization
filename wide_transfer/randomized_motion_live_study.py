"""Test whether the frozen randomized action witness improves live service."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import clock_context_motion as coded
from wide_transfer import clock_context_motion_evaluation as frozen
from wide_transfer import randomized_motion_witness as witness
from wide_transfer import randomized_motion_witness_study as fixed


BASE_NOMINATE, BASE_COLLECT, BASE_SUMMARY = coded.nominate, frozen.collect, frozen.summarize
REFERENCE, COLD, WARM, PRIMARY = 'clock_motion_watch', 'completion_watch', 'pulse_error_live', 'pulse_witness_live'
ARMS = REFERENCE, COLD, WARM, PRIMARY
ARMS_PATCH = dict(REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY, ARMS=ARMS)
NAMESPACE = 'disclosed-randomized-motion-live'
SHARDS, DRAWS, ENGINEERING = 6, tuple(range(2204000, 2204512)), 2203999
FAMILIES, LAWS, REFUSAL, EMITTER, CHAMBER = fixed.FAMILIES, fixed.LAWS, fixed.REFUSAL, fixed.EMITTER, fixed.CHAMBER
harness = frozen.harness
LOCK = fixed.prior.ROOT / 'wide_transfer/randomized-motion-live-lock.json'
FIXED_RECEIPT = 'wide_transfer/randomized-motion-witness-verification.json'
EXPECTED_FIXED = 'f690eeaf18d378490d0f55ffbc0ea732636004bf6913cc52bd4b27ce1c7329e5'
SOURCES = (
    'WIDE_TRANSFER_RANDOMIZED_MOTION_LIVE_PROTOCOL.md',
    '.github/workflows/wide-transfer-randomized-motion-live.yml',
    'wide_transfer/randomized_motion_live_study.py',
    'wide_transfer/randomized-motion-witness-lock.json',
    FIXED_RECEIPT,
    'wide_transfer/randomized-motion-witness-verdict.json',
    'wide_transfer/clock-context-motion-external-lock.json',
    'wide_transfer/checked-completion-external-lock.json',
    'wide_transfer/clock_context_motion_evaluation.py',
    'wide_transfer/clock_context_motion_service.py',
    'wide_transfer/recurrent-replication-native-requirements.txt',
    'wide_transfer/readout-boundary-native-requirements.txt',
    'wide_transfer/renewal-readout-native-requirements.txt',
    'wide_transfer/guarded-native-requirements.txt',
)


def matrix(shards=SHARDS):
    return [dict(task=task, law=law, shard=shard)
            for task, laws in LAWS.items() for law, shard in product(laws, range(shards))]


def roster(task, law, shard, engineering=False):
    if task not in LAWS or law not in LAWS[task] or not 0 <= shard < SHARDS:
        raise ValueError('select a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(task, law, draw) for draw in draws]


def panel(family):
    return fixed.disclosed if family == CHAMBER else fixed.recent


def collect_for(arm):
    original = frozen.REFERENCE if arm == COLD else frozen.PRIMARY

    def collect(design, family, law, switch, seed, _arm, *, fragment_transformations):
        surveys = []

        def nominate(world, reference, capability, cutoff, attempt):
            start = world.spent
            if arm in (WARM, PRIMARY):
                mode = witness.WITNESS if arm == PRIMARY else witness.PULSE_ERROR
                with patch.object(coded, 'nominate', BASE_NOMINATE):
                    rules, details = witness.nominate(world, reference, capability, cutoff, attempt, mode)
                bank = {coded.CONDITIONED: rules}
            else:
                bank, details = BASE_NOMINATE(world, reference, capability, cutoff, attempt)
            surveys.append(dict(start=start, finish=world.spent, proposed=bool(bank[coded.CONDITIONED]), **details))
            return bank, details

        with patch.object(coded, 'nominate', nominate):
            history = BASE_COLLECT(design, family, law, switch, seed, original,
                                   fragment_transformations=fragment_transformations)
        if not history.get('refused'):
            history['motion_surveys'] = surveys
        return history

    return collect


def summarize(design, family, law, seed, history, switch, clocks, width):
    result = BASE_SUMMARY(design, family, law, seed, history, switch, clocks, width)
    result['motion_surveys'] = history['motion_surveys']
    return result


def case(identity):
    design = panel(identity[0])
    outcomes = {}
    header = None
    for arm in ARMS:
        # Run a single intact monitored service through the inherited evaluator.
        slots = dict.fromkeys(('REFERENCE', 'COLD', 'WARM', 'PRIMARY'), arm)
        with patch.multiple(frozen, ARMS_PATCH=dict(slots, ARMS=(arm,)), collect=collect_for(arm), summarize=summarize):
            result = frozen.compare(design, identity, namespace=NAMESPACE)
        outcomes[arm] = result.pop('arms')[arm]
        if header is not None and result != header:
            raise ValueError('matched service arms must share the same world and edit clocks')
        header = result
    return dict(header, arms=outcomes)


def cell(rows, arm):
    design = panel(rows[0]['family'])
    with patch.object(frozen, 'ARMS_PATCH', ARMS_PATCH):
        result = frozen.cell(design, rows, arm)
    if result['family'] == REFUSAL:
        return result
    histories = [row['arms'][arm] for row in rows]
    surveys = [survey for history in histories for survey in history['motion_surveys']]
    positive = [survey for survey in surveys if survey.get('witness', {}).get('supported')]
    result.update(motion_surveys=len(surveys), witnessed_surveys=len(positive),
                  initial_witness_draws=sum(any(survey['finish'] < row['switch']
                                               and survey.get('witness', {}).get('supported')
                                               for survey in trial['motion_surveys'])
                                          for trial, row in zip(histories, rows, strict=True)),
                  repair_witness_draws=sum(any(survey['start'] >= row['switch']
                                              and survey.get('witness', {}).get('supported')
                                              for survey in trial['motion_surveys'])
                                         for trial, row in zip(histories, rows, strict=True)),
                  motion_fit_charge=mean(sum(survey['charge'] for survey in trial['motion_surveys'])
                                         for trial in histories))
    return result


def verdict(cells):
    expected = {(family, law, arm) for family, laws in LAWS.items() for law, arm in product(laws, ARMS)}
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    if len(cells) != len(expected) or set(index) != expected:
        raise ValueError('the report must include every registered law and service arm')
    target = [row for (family, _, arm), row in index.items() if family != REFUSAL and arm == PRIMARY]
    ordinary = [row for row in target if row['law'] not in fixed.ADVERSE]
    adverse = [row for row in target if row['law'] in fixed.ADVERSE]
    radiative = {row['law']: row for row in ordinary if row['family'] == EMITTER}
    dynamics = radiative['dynamics']
    preservation = [row for row in ordinary if row['family'] != EMITTER or row['law'] == 'observation']
    goals = ('dynamics', 'objective', 'actions')
    gates = dict(
        radiative_late_joint_80=all(radiative[law]['sampled_joint_80'] and radiative[law]['final_joint_80']
                                     for law in ('stationary', *goals)),
        radiative_early_joint_80=dynamics['early_joint_80'] and any(radiative[law]['early_joint_80'] for law in goals[1:]),
        radiative_dynamics_lift=dynamics['final_lift'] >= .10 and dynamics['cumulative_lift'] >= .05
                                and dynamics['sequence_preservation'] >= .05,
        radiative_recertification=all(radiative[law]['clock_motion_repairs'] >= .80 * radiative[law]['draws']
                                      for law in ('objective', 'actions')),
        preservation=all(row['final_lift'] >= -.05 and row['cumulative_lift'] >= -.05 for row in preservation),
        harm=all(row['unconditional_upper'] <= .05
                 and (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in target),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in target),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary),
                early_joint_80=sum(radiative[law]['early_joint_80'] for law in goals),
                early_joint_90=sum(radiative[law]['early_joint_90'] for law in goals))


TRIAL = SimpleNamespace(FAMILIES=FAMILIES, ARMS=ARMS, matrix=matrix, case=case)


def registration():
    with fixed.registration():
        receipt = harness.read_json(fixed.prior.ROOT / FIXED_RECEIPT)
        if harness.seal() != receipt['registration_sha256'] or receipt['registration_sha256'] != EXPECTED_FIXED:
            raise ValueError('the witnessed motion learner needs its verified fixed-law registration')
    return patch.multiple(harness, LOCK=LOCK, SOURCES=SOURCES, SHARDS=SHARDS, trial=TRIAL,
                          roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.multiple(fixed.prior, registration=registration, matrix=matrix):
        fixed.prior.main()
