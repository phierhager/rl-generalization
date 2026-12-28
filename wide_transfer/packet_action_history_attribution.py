"""Attribute fitted packet decisions on authenticated, unchanged assessment paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import file_hash, read_csv, read_json, write_csv
from wide_transfer import action_history_return_fit as features
from wide_transfer import live_local_scope_transfer_external_tasks as tasks
from wide_transfer import local_scope_action_history as study
from wide_transfer import local_scope_observation_support as support
from wide_transfer import local_scope_replicated_reading_support as expanded
from wide_transfer.verify_local_scope_observation_support import row_hash


CASE = tasks.CHANNEL, 'observation'
TASK = tasks.PacketAgeControl


def recognized_credit(raw_observation):
    reading = TASK.decode_observation(raw_observation)
    ages = []
    for _ in tasks.COMMANDS:
        reading, age = divmod(reading, TASK.maximum_age + 1)
        ages.append(age)
    if reading == TASK.modes:
        return None
    probabilities, values = TASK.quality_of_links(tuple(reversed(ages)), reading, CASE[1])
    optimal = max(values)
    return {command: (.97 + .03 * chance) * .991 * np.exp(-1.35 * (optimal - value))
            for command, value, chance in zip(tasks.COMMANDS, values, probabilities, strict=True)}


def replay(signed):
    prior_collect = support.prior.collect
    baseline_fit, augmented_fit = expanded.expanded_capacity, study.action_capacity
    fits, assessed = {}, []

    def record_fit(fitter, label):
        def record(data, commands, task, law, horizon, vocabulary, *, labels):
            design, weights = fitter(data, commands, task, law, horizon, vocabulary, labels=labels)
            if not labels:
                fits[label] = design, weights, commands
            return design, weights
        return record

    def record_collect(family, law, stream, count, actor):
        result = prior_collect(family, law, stream, count, actor)
        if stream.endswith(':assessment'):
            assessed.append(result[0][0])
        return result

    with (patch.object(support.prior, 'collect', record_collect),
          patch.object(expanded, 'expanded_capacity', record_fit(baseline_fit, 'reading')),
          patch.object(study, 'action_capacity', record_fit(augmented_fit, 'action'))):
        reproduced = study.measure((*CASE, signed['draw']))
    if row_hash(signed) != row_hash(reproduced) or len(assessed) != 2 * len(support.ARMS):
        raise ValueError('attribution requires exact reproduction of the signed policy assessment')
    _, reading_weights, original_commands = fits['reading']
    action_features, action_weights, commands = fits['action']
    if original_commands != commands:
        raise ValueError('paired models must score the same commands')
    old_width = len(reading_weights)
    rows = []
    for observations, pressed, _ in assessed[len(support.ARMS) + support.ARMS.index(support.TERMINAL)]:
        for raw, (phi, actual) in zip(observations[:len(pressed)],
                                     features.decision_rows(observations, pressed, action_features), strict=True):
            if raw not in action_features.labels:
                continue
            old = commands[int(np.argmax(phi[:old_width] @ reading_weights))]
            refit = commands[int(np.argmax(phi[:old_width] @ action_weights[:old_width]))]
            selected = commands[int(np.argmax(phi @ action_weights))]
            if selected != actual:
                raise ValueError('the reported score decomposition must reproduce the executed candidate')
            credit = recognized_credit(raw)
            if credit is not None:
                rows.append((old != selected, refit != selected, old != refit, credit.get(old, 0.),
                             credit.get(refit, 0.), credit.get(selected, 0.)))
    metrics = tuple(map(mean, zip(*rows, strict=True)))
    return dict(draw=signed['draw'], decisions=len(rows), full_changes_from_original=metrics[0],
                full_changes_from_refit_reading_block=metrics[1], refit_changes_from_original=metrics[2],
                expected_credit_original=metrics[3], expected_credit_refit_reading_block=metrics[4],
                expected_credit_full=metrics[5])


def packet_boundaries(source):
    receipts = read_csv(support.ROOT / 'wide_transfer/local-scope-action-history-signed-source-receipts.csv')
    for receipt in receipts:
        if (receipt['family'], receipt['law']) != CASE:
            continue
        file = source / support.source_name(*CASE, int(receipt['shard']))
        if file_hash(file) != receipt['source_sha256']:
            raise ValueError('a packet input shard differs from the published archive receipt')
        rows = support.receipt(file)
        yield rows[0]
        yield rows[-1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with study.registration(), ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, packet_boundaries(args.source)))
    if len(rows) != 2 * study.SHARDS:
        raise ValueError('require both boundaries of all eight packet shards')
    write_csv(args.output, rows)
    print('decisions', sum(row['decisions'] for row in rows))
    for key in tuple(rows[0])[2:]:
        print(key, mean(row[key] for row in rows))
