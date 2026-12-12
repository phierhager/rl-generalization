"""Check the disclosed event-feedback prototype through protected policy entry."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import persistent_event_feedback as feedback
from wide_transfer import recurrent_pressure_admission_development as admission
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_archive_transfer_panel import Episodes, MEMORY_FAMILY, enforced_floor, reference
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


FIT_LIMIT = 18_000
ASSESSMENT_RESETS = 32
SUPPORT_CHECKS = tuple((draw, 'stationary', tolerance, anchor, False)
                       for draw, tolerance, anchor in product((0, 1), (0, 1), (False, True)))
CONTINUATION_CHECKS = ((0, 'stationary', 1, True, True), (1, 'stationary', 1, True, True),
                       (2, 'stationary', 1, True, False), (2, 'stationary', 1, True, True),
                       (3, 'objective', 1, True, False), (3, 'objective', 1, True, True))
CASES = SUPPORT_CHECKS + CONTINUATION_CHECKS


def assess(control, proposal, law, seed):
    world = Episodes(MEMORY_FAMILY, law, 0, seed)
    try:
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        policy = control(DeadlineController(reference(world)), reader.interface.horizon, proposal[2], evidence=True)
        raw = []
        for _ in range(ASSESSMENT_RESETS):
            _, value, _, verified = authenticated_reset(world, reader, policy, world.menu.ordinary,
                                                       world.baseline, lambda _: world.raw)
            if not verified:
                raise ValueError('the independent assessment needs an authenticated reset')
            raw.append(value)
        span = world.task.ceiling-world.baseline
        return dict(name=proposal[1], gain_fraction=(mean(raw)-world.baseline)/span,
                    charged=reader.spent, raw_losses=sum(value < world.baseline for value in raw))
    finally:
        world.close()


def check(draw, law, tolerance, reference_anchor, incumbent_context):
    seed = f'persistent-feedback-new-development-engineering:{draw}'
    world = Episodes(MEMORY_FAMILY, law, 0, f'{seed}:fit')
    build, control = feedback.make_builder(contextual=True, timing_tolerance=tolerance,
                                           reference_anchor=reference_anchor, incumbent_context=incumbent_context)
    try:
        reference_policy = DeadlineController(reference(world))
        protected = world.pressure_capability()
        floor = enforced_floor(MEMORY_FAMILY, law)

        def pay(_):
            return world.raw

        visits = dict(supported_trials=0, observed_keys=0)
        project = feedback.project_effects

        def record_visits(rows, keys, actions):
            visits['supported_trials'] = sum(bool(row.assignment.choices) for row in rows)
            visits['observed_keys'] = len({key for row in rows for key in row.assignment.choices})
            return project(rows, keys, actions)

        with patch.object(feedback, 'project_effects', record_visits):
            choices, status, fitting = build(world, reference_policy, protected, FIT_LIMIT, seed, floor, pay)
        if (world.spent > FIT_LIMIT or world.blocked or
                world.spent != sum(fitting[key] for key in ('global_charge', 'fit_charge', 'scope_charge'))):
            raise ValueError('the candidate must fit within the original charge limit')
        admitted = False
        entry = None
        if choices and status == 'complete':
            reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
            with patch.object(admission, 'control', control):
                released, entry = admission.short_admission(world, reader, reference_policy, protected, choices[0],
                                                           floor, pay, seed, reset=authenticated_reset)
            admitted = released is not None
            if admitted != (entry['status'] == 'approved'):
                raise ValueError('an engineering release requires complete independent entry evidence')
        results = [assess(control, proposal, law, f'{seed}:check') for proposal in choices[:2]]
        return dict(draw=draw, law=law, timing_tolerance=tolerance, reference_anchor=reference_anchor,
                    incumbent_context=incumbent_context, status=status, fit=fitting, approved=admitted,
                    reached_support=visits, entry=entry, independent_assessments=results)
    finally:
        world.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, [check(*case) for case in CASES])
