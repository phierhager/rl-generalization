"""Check whether paid reference rollouts contain a usable observation repair."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_csv, write_csv
from wide_transfer import live_observation_repair_timing as timing
from wide_transfer import reset_receipt_development as receipts


study = timing.study
binding = study.binding
ARCHIVED, RECENT = 16, 8


def recover(case, signed):
    module, identity = case
    family, law, draw = identity
    panel = import_module(module)
    actor, proposal = study.Attempt.admitted, study.Attempt.propose
    recorded, archive, active_maps = [], [], {}
    trial_start = None
    read = receipts.checked_return
    make = study.rules

    def capture(checked, policy, floor, score, candidate):
        trial, raw = read(checked, policy, floor, score, candidate)
        if not candidate and policy.valid:
            native = checked.environment.environment
            if native.requested == native.menu.ordinary:
                history, = study.live.histories(((trial, raw),))
                recorded.append((trial.start, checked.spent, history))
        return trial, raw

    def admitted(method, learner, candidate, proof, ordinary, floor):
        actor(method, learner, candidate, proof, ordinary, floor)
        if method.archive.fit and not archive:
            archive.append((method.archive.fit[0].labels, method.archive.commands))

    def propose(method, trials, reference, commands, seed):
        nonlocal trial_start
        trial_start = trials.start
        return proposal(method, trials, reference, commands, seed)

    def rules(fit, commands, mapping=None):
        if mapping:
            active_maps[trial_start] = dict(mapping)
        return make(fit, commands, mapping)

    with (patch.object(receipts, 'checked_return', capture), patch.multiple(study.Attempt, admitted=admitted, propose=propose),
          patch.object(study, 'rules', rules)):
        header, trace = study.collect(panel, identity, study.CHECK, study.NAMESPACE)
    payload = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    digest = sha256(payload).hexdigest()
    if signed[family, law, draw, study.CHECK] != digest:
        raise ValueError('the passive logged evidence must preserve the signed operating history')
    switch = header['switch']
    alarm = next((time for time, _ in trace['alarms'] if time >= switch), None)
    ready = [event for event in trace['binding_events'] if switch <= event['start'] < header['clocks']['final']]
    stop = ready[0]['start'] if ready else alarm
    old = [row for _, finish, row in recorded if finish < switch][:ARCHIVED]
    recent = [(start, words) for start, finish, words in recorded if stop is not None and finish <= stop][-RECENT:]
    fresh = sum(start >= switch for start, _ in recent)
    mapping = {}
    if archive and len(old) == ARCHIVED and len(recent) == RECENT:
        labels, commands = archive[0]
        scale = panel.FAMILIES[family].horizon
        observed = [row for _, row in recent]
        matching = [binding.identify(binding.profiles(old[i::2], commands, scale, labels),
                                     binding.profiles(observed[i::2], commands, scale)) for i in (0, 1)]
        mapping = {new: old for new, old in matching[0].items() if matching[1].get(new) == old}
    active = active_maps.get(stop, {})
    overlap = set(mapping) & set(active)
    return dict(family=family, law=law, draw=draw, trace_sha256=digest, archive=bool(archive),
                first_alarm_delay=alarm-switch if alarm is not None else None,
                first_repair_start=stop-switch if stop is not None else None,
                pre_edit_reference=len(old), recent_reference=len(recent), post_edit_reference=fresh,
                passive_matches=len(mapping), passive_new=sum(new != old for new, old in mapping.items()),
                fitted_binding=bool(ready and ready[0]['binding']), fitted_matches=ready[0]['matches'] if ready else 0,
                common_keys=len(overlap), matching_keys=sum(active[word] == mapping[word] for word in overlap),
                identical_mapping=bool(mapping and mapping == active))


def run(output, workers):
    signed = {timing.registered.key(row): row['trace_sha256'] for row in read_csv(timing.OUTCOMES)}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(partial(recover, signed=signed), timing.selected_cases()))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run(**vars(args))
