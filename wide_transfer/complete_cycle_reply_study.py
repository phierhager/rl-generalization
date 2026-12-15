"""Compare tail-aware and strict symbolic clocks on paired disclosed mechanisms."""

from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import clock_context_motion_external_tasks as source
from wide_transfer import complete_cycle_reply as learner
from wide_transfer import delayed_joint_reply_portfolio as portfolio
from wide_transfer import public_cue_transfer_external_panel as previous
from wide_transfer.envelope_panel import Family


FAMILY = source.CODING
ALIGNED, PADDED, INTERIOR = 'aligned_reply_cycles', 'terminal_cleanup', 'missing_interior_anchor'
STRICT, COMPLETE = 'strict_clock', 'complete_cycles'
ARMS = STRICT, COMPLETE
LAWS = {ALIGNED: ('stationary', 'dynamics', 'observation'),
        PADDED: ('stationary', 'dynamics', 'observation', 'aliased', 'misdirected'),
        INTERIOR: ('stationary', 'dynamics')}
SHARDS, DRAWS, ENGINEERING = 4, tuple(range(2220000, 2220256)), 2219999
NAMESPACE = 'disclosed-complete-symbolic-cycles'
evaluator, prior = portfolio.live.frozen, portfolio.live.fixed.prior
harness = evaluator.harness
LOCK = prior.ROOT / 'wide_transfer/complete-cycle-reply-lock.json'
SOURCES = (
    'WIDE_TRANSFER_COMPLETE_CYCLE_REPLY_PROTOCOL.md',
    '.github/workflows/wide-transfer-complete-cycle-reply.yml',
    'wide_transfer/complete_cycle_reply.py',
    'wide_transfer/complete_cycle_reply_study.py',
    'wide_transfer/delayed-joint-reply-learner-lock.json',
    'wide_transfer/delayed-joint-reply-external-lock.json',
    'wide_transfer/delayed-joint-reply-external-engineering-discovery.csv',
    'wide_transfer/guarded-native-requirements.txt',
)


class TerminalCleanup(source.DelayedCodeRecovery):
    """Add an incomplete public cycle after the unchanged scored decisions."""

    horizon = source.DelayedCodeRecovery.horizon + 7

    def observe(self, regime, active):
        if self.age >= self.cycles * self.period:
            return self.coded(self.WAIT, regime, active)
        return super().observe(regime, active)

    def update(self, command, regime, active):
        if self.age >= self.cycles * self.period:
            self.fault(command)
        else:
            super().update(command, regime, active)


class MissingInterior(source.DelayedCodeRecovery):
    """Suppress one anchor that falls inside the scored part of the episode."""

    def observe(self, regime, active):
        if self.age == 3 * self.period:
            return self.coded(self.WAIT, regime, active)
        return super().observe(regime, active)


TASKS = {ALIGNED: source.DelayedCodeRecovery, PADDED: TerminalCleanup, INTERIOR: MissingInterior}
FAMILIES = {name: SimpleNamespace(MEMORY_FAMILY=name) for name in TASKS}


def panel(variant):
    task = TASKS[variant]
    families = {FAMILY: Family(task.horizon, task.baseline, True)}

    def episodes(family, law, switch, seed):
        with patch.multiple(previous, TASKS={FAMILY: task}, FAMILIES=families):
            return previous.Episodes(family, law, switch, seed)

    return SimpleNamespace(FAMILIES=families, Episodes=episodes, reference=previous.reference,
                           ceiling=lambda _family, _law: task.ceiling, REFUSAL='unprotected')


def matrix(shards=SHARDS):
    return [dict(task=variant, law=law, shard=shard) for variant, laws in LAWS.items()
            for law, shard in product(laws, range(shards))]


def roster(variant, law, shard, engineering=False):
    if variant not in LAWS or law not in LAWS[variant] or not 0 <= shard < SHARDS:
        raise ValueError('choose a registered tail condition, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(variant, law, draw) for draw in draws]


def case(identity):
    variant, law, draw = identity
    design = panel(variant)
    results, header = {}, None
    for arm in ARMS:
        context = learner.checked_complete_cycles() if arm == COMPLETE else nullcontext()
        with context:
            row = portfolio.case(design, (FAMILY, law, draw), delayed_motion=True, joint_replies=True, namespace=NAMESPACE)
        results[arm] = row.pop('arms')[portfolio.live.PRIMARY]
        if header is not None and header != row:
            raise ValueError('strict and complete-cycle arms must share the edit and assessment clocks')
        header = row
    return dict(header, task=variant, family=variant, arms=results)


def cell(rows, arm):
    with patch.object(evaluator, 'ARMS_PATCH', dict(REFERENCE=STRICT, COLD=STRICT, WARM=STRICT, PRIMARY=COMPLETE, ARMS=ARMS)):
        result = evaluator.cell(panel(rows[0]['family']), rows, arm)
    symbolic = [any(fit.get('joint_reply') for fit in row['arms'][arm]['trials']) for row in rows]
    admitted = [any(fit['approval'] and fit['route'] == portfolio.replies.TAG
                    for fit in row['arms'][arm]['trials']) for row in rows]
    initial = [any(fit['approval'] and fit['route'] == portfolio.replies.TAG
                   and fit['finish'] <= row['switch'] for fit in row['arms'][arm]['trials']) for row in rows]
    repairs = [sum(any(fit['approval'] and fit['route'] == portfolio.replies.TAG
                       and row['switch'] <= fit['start'] and fit['finish'] <= row['clocks'][phase]
                       for fit in row['arms'][arm]['trials']) for row in rows) for phase in ('early', 'final')]
    return dict(result, symbolic_attempted=sum(symbolic), symbolic_admitted=sum(admitted),
                symbolic_initial_admitted=sum(initial), symbolic_early_repairs=repairs[0],
                symbolic_final_repairs=repairs[1])


def verdict(cells):
    primary = {(row['family'], row['law']): row for row in cells if row['arm'] == COMPLETE}
    expected = {(family, law) for family, laws in LAWS.items() for law in laws}
    if set(primary) != expected or len(cells) != len(expected) * len(ARMS):
        raise ValueError('require the complete matched timing panel')
    padded = [primary[PADDED, law] for law in ('dynamics', 'observation')]
    aligned = [primary[ALIGNED, law] for law in LAWS[ALIGNED]]
    missing = [primary[INTERIOR, law] for law in LAWS[INTERIOR]]
    adverse = [primary[PADDED, law] for law in ('aliased', 'misdirected')]
    target = list(primary.values())
    gates = dict(
        attempted=all(row['symbolic_attempted'] >= .80 * row['draws'] for row in padded),
        gain_lift=all(min(row['sampled_lift'], row['final_lift']) >= .10 for row in padded),
        joint_80=all(row['final_joint_80'] and row['sampled_joint_80'] for row in padded),
        alignment_preserved=all(min(row['final_lift'], row['cumulative_lift']) >= -.05 for row in aligned),
        missing_anchor_decline=all(row['symbolic_attempted'] == row['symbolic_admitted'] == 0 for row in missing),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        harm=all(row['unconditional_upper'] <= .05
                 and (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in target),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in target),
    )
    return dict(gates=gates, passed=all(gates.values()),
                padded_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in padded))


TRIAL = SimpleNamespace(FAMILIES=FAMILIES, ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL,
                          roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.multiple(prior, registration=registration, matrix=matrix):
        prior.main()
