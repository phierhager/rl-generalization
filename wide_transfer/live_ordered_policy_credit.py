"""Offer ordered complete programs through the existing monitored admission service."""

from functools import partial
from itertools import chain, permutations
from unittest.mock import patch

from wide_transfer import live_inferred_complete_programs as baseline
from wide_transfer import ordered_policy_credit as ordered
from wide_transfer import ordered_public_readback
from wide_transfer.scope_monitor_tasks import KEEP


CONTROL, COLD, PRIMARY = ARMS = 'existing_checked_program', 'ordered_cold_program', 'ordered_checked_archive'
MAX_TERMINAL_BINDINGS = 6
live, reserve = baseline.live, baseline.reserve
previous_contradiction = baseline.prefix_contradiction


def restore(underlying, reference, horizon, rules, *, evidence=False):
    if rules and tuple(rules[0][0][:2]) == (live.core.TAG, ordered.TAG):
        return live.core.DeadlineController(ordered.restore(rules[0][0][2], reference.fallback))
    return baseline.restore(underlying, reference, horizon, rules, evidence=evidence)


def contradict(path, archive, fallback):
    if not isinstance(archive.readback, ordered_public_readback.OrderedReadback):
        return previous_contradiction(path, archive, fallback)
    actor = ordered.restore(archive.rules[0][0][2], fallback)
    location = actor.start(path.observation)
    for _, command, outcome in path.trace:
        if outcome.done:
            break
        location = actor.advance(location, command, outcome.observation)
        if not location.valid:
            return True
    return False


def archive_options(archive, current, productive, fallback):
    prior = archive.readback
    if not isinstance(prior, ordered_public_readback.OrderedReadback):
        return ()
    if (prior.idle, prior.length, prior.modulus) != (current.idle, current.length, current.modulus):
        return ()
    maps = []
    for before, after in zip(prior.differences, current.differences, strict=True):
        treatments = {difference: command for command, difference in after}
        if set(treatments) != {difference for _, difference in before}:
            return ()
        maps.append({command: treatments[difference] for command, difference in before})

    previous = ordered.restore(archive.rules[0][0][2], fallback)
    last_used = tuple(sorted({previous.default[-1], *(plan[-1] for plan in previous.conditional.values())}))
    if len(last_used) > len(productive):
        return ()
    schedules = permutations(productive, len(last_used))
    if set(last_used) <= set(productive):
        schedules = chain((last_used,), schedules)
    candidates = {}
    for suffix in schedules:
        final = dict(zip(last_used, suffix, strict=True))

        def translate(plan):
            return tuple(mapping[command] for mapping, command in zip(maps, plan[:-1], strict=True)) + (final[plan[-1]],)

        translated = ordered.OfferedProgram(current, translate(previous.default),
                                            [(context, translate(plan)) for context, plan in previous.conditional.items()],
                                            previous.idle, fallback)
        candidates.setdefault(translated.specification, translated)
        if len(candidates) >= MAX_TERMINAL_BINDINGS:
            break
    return tuple(candidates.values())


class Attempt(baseline.Attempt):
    def __init__(self, *args, reuse_ordered, **kwargs):
        super().__init__(*args, use_archive=True, **kwargs)
        self.reuse_ordered = reuse_ordered

    def propose(self, trials, reference, commands, seed):
        productive = tuple(command for command in commands if command not in (KEEP, reference.fallback))
        if KEEP not in commands or len(productive) < 2 or trials.available() <= baseline.programs.SCOUT:
            return super().propose(trials, reference, commands, seed)
        before, count = trials.world.spent, len(self.events)
        self.pending_readback = None
        layout, scouts = ordered.readback(trials, productive, reference.fallback, seed)
        decision, detail = None, dict(status='ordered_readback')
        archive = self.program_archive
        if layout is not None:
            if self.reuse_ordered and archive is not None:
                bank = archive_options(archive, layout, productive, reference.fallback)
                decision, detail = baseline.rescreen(trials, bank, archive.gain, seed)
                detail.update(status='ordered_archive', length=layout.length)
            if decision is None and trials.clean:
                decision, fitted = ordered.screen_programs(trials, reference, productive, KEEP, seed, layout, scouts)
                detail.update(fitted)
        if decision is None and trials.clean:
            outcome = super().propose(trials, reference, commands, seed)
            if len(self.events) > count:
                self.events[-1].update(start=before, charge=trials.world.spent - before, ordered_program=detail,
                                       ordered_readback=layout.length if layout else None)
            return outcome

        active = decision is not None
        self.pending = None
        self.attempts += 1
        raw = trials.floor + (1. - trials.floor) * detail.get('confirmed', 0.)
        self.events.append(dict(start=before, mode=ordered.TAG, accepted=active, source=detail.get('archive') != 'offered',
                                coherent=False, binding=False, matches=0, charge=trials.world.spent - before,
                                measured=((ordered.TAG, raw),) if active else (), ordered_program=detail,
                                ordered_nomination=active, ordered_readback=layout.length if layout else None))
        if not active:
            return (), 'ordered_program_scope_unverified'
        rules = (((live.core.TAG, ordered.TAG, decision.specification), ()),)
        self.pending_readback = baseline.Archive(rules, layout, (decision.specification,))
        return rules, f'group_screen_{ordered.TAG}'


def collect(panel, identity, arm, namespace):
    if arm == CONTROL:
        return baseline.collect(panel, identity, baseline.PRIMARY, namespace)
    notifications = []
    inherited = baseline.MONITOR.watch(live.monitor, [], withdraw=True)
    monitor = baseline.readback_monitor(inherited, notifications, withdraw=True)
    attempt = partial(Attempt, reuse_ordered=arm == PRIMARY)
    with (patch.multiple(live, panel=panel, Attempt=attempt, restore=restore, monitor=monitor),
          patch.object(reserve, 'NAMESPACE', namespace), patch.object(baseline, 'prefix_contradiction', contradict)):
        header, trace = reserve.collect(identity, reserve.LEARNED)
    if notifications:
        trace['inferred_readback_samples'] = notifications
    return header, trace
