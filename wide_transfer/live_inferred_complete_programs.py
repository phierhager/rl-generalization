"""Stage public-readback discovery and archive reuse through the monitored service."""

from dataclasses import dataclass, replace
from functools import partial
from random import Random
from statistics import mean, median
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import complete_program_archive_repair as checks
from wide_transfer import inferred_complete_programs as programs
from wide_transfer import live_serial_recovery_transfer_runner as previous
from wide_transfer import sparse_command_readback as readbacks
from wide_transfer.scope_monitor_tasks import KEEP


CONTROL, COLD, PRIMARY = ARMS = 'frozen_serial_service', 'inferred_cold_program', 'inferred_checked_archive'
NAMESPACE = 'held-out-inferred-complete-programs'
LATE, TAIL = previous.LATE, .05 / 16
MONITOR = previous.monitor
live, reserve, harness = previous.live, previous.budget.prior.reserve, previous.harness
old_restore = live.restore
MAX_ARCHIVE, REPEATS, RETENTION = 3, 2, .90


@dataclass(frozen=True)
class Archive:
    rules: tuple
    readback: object
    proposals: tuple
    gain: float = 0.


def restore(underlying, reference, horizon, rules, *, evidence=False):
    if rules and tuple(rules[0][0][:2]) == (live.core.TAG, programs.TAG):
        return live.core.DeadlineController(programs.restore(rules[0][0][2], reference.fallback))
    return old_restore(underlying, reference, horizon, rules, evidence=evidence)


def archive_candidates(archive, current, fallback):
    if current == archive.readback:
        return [programs.restore(specification, fallback) for specification in archive.proposals]
    if not (isinstance(current, readbacks.AffineReadback) and isinstance(archive.readback, readbacks.AffineReadback)):
        return []
    mapping = archive.readback.alignment(current)
    if mapping is None:
        return []
    binding = dict(mapping)
    prior = programs.restore(archive.rules[0][0][2], fallback)
    return [programs.Policy(current, tuple(binding[command] for command in prior.plan), 0, prior.idle, fallback)]


def rescreen(trials, candidates, gain, seed):
    rounds = REPEATS if len(candidates) > 1 else 0
    if not candidates or trials.available() < rounds * len(candidates) + programs.CONFIRM:
        return None, dict(archive='unavailable')
    scores = [[] for _ in candidates]
    random = Random(f'{seed}:inferred-archive')
    for _ in range(rounds):
        order = list(range(len(candidates)))
        random.shuffle(order)
        for index in order:
            value = programs.sample(trials, candidates[index], 'inferred_archive_screen')
            if value is None:
                return None, dict(archive='readback')
            scores[index].append(value)
    selected = max(range(len(candidates)), key=lambda index: (mean(scores[index]), -index)) if rounds else 0
    choice = candidates[selected]
    confirmation = []
    for _ in range(programs.CONFIRM):
        result = programs.sample(trials, choice, 'inferred_archive_confirmation')
        if result is None:
            return None, dict(archive='readback')
        confirmation.append(result)
    verified = mean(confirmation)
    chosen = verified >= max(programs.MIN_GAIN, RETENTION * gain)
    return choice if chosen else None, dict(archive='offered' if chosen else 'gain', confirmed=verified,
                                            checked=len(candidates), selected=selected)


def prefix_contradiction(path, archive, fallback):
    actor = programs.restore(archive.rules[0][0][2], fallback)
    context = actor.start(path.observation)
    for _, command, outcome in path.trace:
        if outcome.done:
            break
        context = actor.advance(context, command, outcome.observation)
        if context[3]:
            return True
    return False


def readback_monitor(original, notifications, *, withdraw):
    def monitor(batch, method):
        base = original(batch, method)

        def factory(frame, clock):
            class Renewal(base(frame, clock)):
                previous, errors, detected = None, 0, False

                def pair_wrapper(self, pair):
                    wrapped = super().pair_wrapper(pair)

                    def observe(native, checked, reference, candidate, mode, order, score, floor):
                        self.detected = False
                        result = wrapped(native, checked, reference, candidate, mode, order, score, floor)
                        trial, value, retreat, _, tickets = result
                        archive = method.program_archive
                        if (archive is None or trial is None or retreat is None or value < floor
                                or mode != self.capability.catalogue.ordinary or len(tickets) != 2
                                or not all(valid for _, valid in tickets)):
                            return result
                        if candidate is not self.previous:
                            self.previous, self.errors = candidate, 0
                        supported = False if prefix_contradiction(trial, archive, reference.fallback) else None
                        if supported is None and len(trial.trace) >= checked.interface.horizon - 1 and trial.trace[-1][2].done:
                            supported = archive.readback.agrees((programs.trace(trial),))
                        if supported is not None:
                            self.errors = 0 if supported else self.errors + 1
                            self.detected = self.errors >= 2
                            notifications.append((native.spent, supported, self.detected))
                        return result

                    return observe

                def watch_type(self, base_watch):
                    parent, renewal = super().watch_type(base_watch), self

                    class Watch(parent):
                        def alarm(self, candidate, baseline):
                            cause = super().alarm(candidate, baseline)
                            return checks.ALARM if cause is None and withdraw and renewal.detected else cause

                    return Watch

            return Renewal

        return factory

    return monitor


class Attempt(previous.budget.Attempt):
    def __init__(self, *args, use_archive, **kwargs):
        super().__init__(*args, short_first=True, **kwargs)
        self.use_archive = use_archive
        self.program_archive, self.pending_readback = None, None

    def admitted(self, active, candidate, proof, ordinary, floor):
        super().admitted(active, candidate, proof, ordinary, floor)
        pending, self.pending_readback = self.pending_readback, None
        if pending is not None and pending.rules == candidate[2]:
            checked = [raw for mode, raw, _, valid in proof['entry_evidence'] if mode == ordinary and valid]
            if not checked:
                raise ValueError('the admitted program archive needs an independent ordinary return check')
            self.program_archive = replace(pending, gain=(mean(checked) - floor) / (1. - floor))
        else:
            self.program_archive = None

    def propose(self, trials, reference, commands, seed):
        if KEEP not in commands:
            return super().propose(trials, reference, commands, seed)
        before, count = trials.world.spent, len(self.events)
        self.pending_readback = None
        layout = programs.model(trials, commands, reference.fallback, seed)
        options = []
        details = dict(status='readback_declined', explored=0)
        selected = None
        if layout is not None:
            archive = self.program_archive
            if self.use_archive and archive is not None:
                bank = archive_candidates(archive, layout, reference.fallback)
                selected, details = rescreen(trials, bank, archive.gain, seed)
                options.extend((0., candidate.specification) for candidate in bank)
            if selected is None and trials.clean:
                selected, fresh = programs.select(trials, reference, commands, KEEP, seed, layout, options)
                details.update(fresh)
        if selected is None and trials.clean:
            outcome = super().propose(trials, reference, commands, seed)
            if len(self.events) > count:
                self.events[-1].update(start=before, charge=trials.world.spent - before, inferred_program=details,
                                       inferred_readback=type(layout).__name__ if layout else None)
            return outcome

        self.pending = None
        self.attempts += 1
        uses = selected is not None
        raw = trials.floor + (1. - trials.floor) * details.get('confirmed', 0.)
        self.events.append(dict(start=before, mode=programs.TAG, accepted=uses, source=not bool(details.get('archive')),
                                coherent=False, binding=False, matches=0, charge=trials.world.spent - before,
                                measured=((programs.TAG, raw),) if uses else (), inferred_program=details,
                                inferred_nomination=uses, inferred_readback=type(layout).__name__ if layout else None))
        if not uses:
            return (), 'inferred_program_scope_unverified'
        rules = (((live.core.TAG, programs.TAG, selected.specification), ()),)
        ordered = (spec for _, spec in sorted(options, key=lambda row: -row[0]))
        bank = tuple(dict.fromkeys((selected.specification, *ordered)))[:MAX_ARCHIVE]
        self.pending_readback = Archive(rules, layout, bank)
        return rules, f'group_screen_{programs.TAG}'


def collect(panel, identity, arm, namespace=NAMESPACE):
    if arm == CONTROL:
        return previous.collect(panel, identity, previous.PRIMARY, namespace)
    notifications = []
    monitor = MONITOR.watch(live.monitor, [], withdraw=True)
    observe = readback_monitor(monitor, notifications, withdraw=arm == PRIMARY)
    attempt = partial(Attempt, use_archive=arm == PRIMARY)
    with (patch.multiple(live, panel=panel, Attempt=attempt, restore=restore, monitor=observe),
          patch.object(reserve, 'NAMESPACE', namespace)):
        header, outcome = reserve.collect(identity, reserve.LEARNED)
    if notifications:
        outcome['inferred_readback_samples'] = notifications
    return header, outcome


def evaluate(panel, identity, namespace=NAMESPACE):
    common, traces = None, {}
    for arm in ARMS:
        header, traces[arm] = collect(panel, identity, arm, namespace)
        if common is not None and header != common:
            raise ValueError('matched learners require the same public interface and evaluation schedule')
        common = header
    return dict(common, arms=traces)


def cell(panel, rows, arm):
    with patch.multiple(previous, ARMS=ARMS, CONTROL=CONTROL, SENSING=COLD, PRIMARY=PRIMARY):
        output = previous.cell(panel, rows, arm)
    if output['family'] == panel.REFUSAL:
        return output
    counts = dict(inferred_readbacks=0, scope_offers=0, inferred_admissions=0, inferred_final_active=0,
                  active_archive=0, readback_alarms=0, stationary_readback_alarms=0, fresh_inferred=0,
                  fresh_inferred_early=0)
    delays = []
    for row in rows:
        trace, switch, clocks = row['arms'][arm], row['switch'], row['clocks']
        events = trace['binding_events']
        offered = {event['start']: event for event in events if event.get('inferred_nomination')}
        approvals = [trial for trial in trace['trials'] if trial['approval']]
        admitted = [trial for trial in approvals if trial['start'] in offered]
        later = [trial for trial in admitted if trial['start'] >= switch]
        if any(not trial['repair_challenges'] for trial in later):
            raise ValueError('fresh inferred policies must pass the independent repair challenge')
        counts['inferred_readbacks'] += sum(bool(event.get('inferred_readback')) for event in events)
        counts['scope_offers'] += len(offered)
        counts['inferred_admissions'] += len(admitted)
        counts['fresh_inferred'] += len(later)
        counts['fresh_inferred_early'] += any(trial['finish'] <= clocks['early'] for trial in later)
        alarms = [time for time, cause in trace['alarms'] if cause == checks.ALARM]
        counts['readback_alarms'] += sum(time >= switch for time in alarms)
        counts['stationary_readback_alarms'] += sum(time < switch or row['law'] == 'stationary' for time in alarms)
        if later:
            delays.append(min(trial['finish'] for trial in later) - switch)
        if trace['scores']['final']['active']:
            final = max((trial for trial in approvals if trial['finish'] <= clocks['final']), key=lambda trial: trial['finish'])
            proposal = offered.get(final['start'])
            if proposal:
                counts['inferred_final_active'] += 1
                counts['active_archive'] += proposal['inferred_program'].get('archive') == 'offered'
    with patch.object(previous.contrasts.metric, 'GAIN_TAIL', TAIL):
        for phase in ('early', *LATE):
            for label, comparison in (('frozen', CONTROL), ('cold', COLD)):
                output[f'{phase}_inferred_lift_from_{label}'] = previous.contrasts.metric.lift(rows, arm, comparison, phase)
    return dict(output, **counts, median_fresh_inferred=median(delays) if delays else None)


def verdict(panel, cells):
    with patch.multiple(previous, ARMS=ARMS, CONTROL=CONTROL, SENSING=COLD, PRIMARY=PRIMARY):
        result = previous.verdict(panel, cells)
    ordinary = [row for row in cells if row['arm'] == PRIMARY and row['law'] in previous.REGIMES]
    nominated = [row for row in ordinary if panel.NOMINATIONS.get(row['family']) == row['law']]
    supported = [row for row in nominated if min(row[f'{phase}_inferred_lift_from_frozen'] for phase in LATE) >= .05
                 and row['inferred_final_active'] >= .25 * row['draws']]
    gates = result['gates']
    gates.pop('stationary_serial_scope')
    gates.update(transfer=len(supported) >= 2, stationary_inferred_scope=all(row['stationary_readback_alarms'] == 0
                                                                            for row in ordinary if row['law'] == 'stationary'))
    result.update(supported=sorted(row['family'] for row in supported),
                  transfer_joint_80=sum(all(row[f'{phase}_joint_80'] for phase in LATE) for row in supported),
                  transfer_joint_90=sum(all(row[f'{phase}_joint_90'] for phase in LATE) for row in supported),
                  passed=all(gates.values()))
    return result


def registration(panel):
    job = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in panel.FAMILIES}, ARMS=ARMS,
                          matrix=panel.matrix, case=partial(evaluate, panel))
    return patch.multiple(harness, SHARDS=panel.study.SHARDS, trial=job, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
