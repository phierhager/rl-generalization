"""Check which latent key histories require different recurrent policy states."""

import argparse
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer.lease_retention_tasks import DRIVE, decode
from wide_transfer.recurrent_archive_transfer_panel import MEMORY_FAMILY, Witness, fixed_trial
from wide_transfer.recurrent_archive_transfer_tasks import RenewedKeyMatching
from wide_transfer.scope_monitor_tasks import SECURE


def case(seed):
    policy = Witness(MEMORY_FAMILY, 'stationary')
    original = fixed_trial(MEMORY_FAMILY, 'stationary', seed, policy, 0)
    initial, history = original.public
    readings = (initial, *(reading for _, reading in history))
    keys = tuple(decode(readings[age])[1] for age in (4, 8))
    prefix_end = 11
    refresh = next(age for age in range(RenewedKeyMatching.request_start, len(readings))
                   if decode(readings[age])[0] == RenewedKeyMatching.FIRST)
    decision = next(age for age in range(refresh+1, len(readings))
                    if decode(readings[age])[0] == RenewedKeyMatching.REQUEST)
    original_action = policy.action

    def flipped(context, remaining, abort=False):
        choice = original_action(context, remaining, abort)
        return DRIVE[choice == SECURE] if context[0] == decision else choice

    with patch.object(policy, 'action', side_effect=flipped):
        alternate = fixed_trial(MEMORY_FAMILY, 'stationary', seed, policy, 0)
    if original.raw <= alternate.raw:
        return None
    return dict(seed=seed, initial_keys=keys, refresh_at=refresh, decision_at=decision,
                command=history[decision][0], loss_from_flip=original.raw-alternate.raw,
                shared_suffix=(readings[prefix_end], history[prefix_end:decision]))


def fixture(output):
    pairs = (((0, 0), (1, 1)), ((0, 1), (1, 0)))
    outcomes = {}
    contexts = {}
    for draw in range(1200):
        observed = case(f'archive-renewed-state-fixture:{draw}')
        if observed is None:
            continue
        keys = observed['initial_keys']
        records = contexts.setdefault((sum(keys) % 2, observed['shared_suffix']), {})
        records[keys] = observed
        for pair in pairs:
            if pair not in outcomes and all(key in records for key in pair):
                matching = tuple(records[key] for key in pair)
                if {row['command'] for row in matching} != set(DRIVE):
                    raise ValueError('an equal-parity pair must require opposite responses after the overwrite')
                outcomes[pair] = matching
        if len(outcomes) == len(pairs):
            break
    if len(outcomes) != len(pairs):
        raise ValueError('each equal-parity pair needs an identical public suffix and opposite better commands')
    write_csv(output, [row for pair in pairs for row in outcomes[pair]])


def check_signatures():
    for count in range(1, 7):
        states = tuple(product((0, 1), repeat=count))
        signatures = set()
        for key in states:
            overwrites = [key[:index] + (0,) + key[index+1:] for index in range(count)]
            signatures.add(tuple(sum(state) % 2 for state in [key, *overwrites]))
        if len(signatures) != len(states):
            raise ValueError('different key histories must have different response signatures')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    check_signatures()
    fixture(parser.parse_args().output)
