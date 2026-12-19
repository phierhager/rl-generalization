"""Trace the two authenticated held-out Garnet losses to their command opportunities."""

import argparse
from pathlib import Path

from confirmatory.study import write_json
from wide_transfer import first_harm_commitment_replay as audit
from wide_transfer import live_local_history_scope_loss_replay as observed
from wide_transfer import live_local_scope_transfer_external as design
from wide_transfer.live_local_scope_transfer_external_native import TURNS


def decision_opportunity(task, age):
    """Locate credited native events without changing the replayed actions."""
    event = task.events.get(age)
    previous = task.events.get(age - 1)
    return dict(native_turn=event[2] if event else None, previous_native_turn=previous[2] if previous else None,
                scored_turn=event is not None and event[2] < TURNS - 1,
                elapsed_since_event=age - max((before for before in task.events if before <= age), default=0))


def replay(source):
    cases = audit.cases(source, design)
    result = []
    for identity, (signed, serialized) in sorted(cases.items()):
        row = observed.replay(identity, signed, serialized, learner=design.study.disclosed.learner, panel=design,
                              evaluate=design.study.evaluate_case, commitment_details=decision_opportunity)
        for loss in row['losses']:
            trace = signed['arms'][loss['arm']]
            check = next((point for point in reversed(trace['sequence_renewals']) if point[1] < loss['commit_clock']), None)
            loss['last_renewal_end'] = check[1] if check else None
        result.append(row)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, replay(args.source))
