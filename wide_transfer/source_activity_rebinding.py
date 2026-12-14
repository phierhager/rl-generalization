"""Use authenticated report absence to authorize coordinated producer repair."""

from contextlib import contextmanager
from unittest.mock import patch

from wide_transfer import persistent_report_filter as filter_model
from wide_transfer import persistent_report_portfolio as report
from wide_transfer import report_role_rebinding as previous


base = previous.base


def report_activity(trial, source):
    readings = filter_model.readings(trial)
    commands = tuple(command for _, command, _ in trial.trace)
    passive = set(source.passive)
    starts = tuple(start for start in range(0, len(readings) - source.commit + 1, source.period)
                   if all(action == source.producer for action in commands[start:start + source.commit]))
    reports = sum(readings[start + phase] not in passive
                  for start in starts for phase in range(1, source.commit))
    return len(starts), reports


def absent(windows):
    return len(windows) >= base.archive.TRIALS and all(count > 0 and reports == 0 for count, reports in windows)


class Repair(previous.Repair):
    def propose(self, propose, world, reference, capability, deadline, seed, floor, score):
        args = propose, world, reference, capability, deadline, seed, floor, score
        saved = self.archives.get(world)
        if saved is None or saved.inspected or saved.rules[0][0][1] != report.MODE:
            return super().propose(*args)

        source = filter_model.Source(*saved.rules[0][0][2][0][1][0])
        original_screen, original_bank = base.archive.archive_screen, previous.producer_candidates
        windows, considered = [], False

        def capture(native, baseline, protection, identifier, minimum, payout, candidates):
            if considered:
                return original_screen(native, baseline, protection, identifier, minimum, payout, candidates)
            execute = base.archive.authenticated_reset

            def record(*values, **kwargs):
                trial, raw, charge, valid = execute(*values, **kwargs)
                windows.append(report_activity(trial, source) if valid and raw >= minimum else (0, 0))
                return trial, raw, charge, valid

            with patch.object(base.archive, 'authenticated_reset', record):
                ledger = original_screen(native, baseline, protection, identifier, minimum, payout, candidates)
            if len(ledger) != len(windows):
                raise ValueError('report opportunities must come from the metered archive screen')
            return ledger

        def bank(rules, allowed):
            nonlocal considered
            considered = True
            return original_bank(rules, allowed) if absent(windows) else ()

        with (patch.object(base.archive, 'archive_screen', capture),
              patch.object(previous, 'producer_candidates', bank)):
            options, status, proof = super().propose(*args)
        if considered:
            proof = dict(proof, archived_source_activity=tuple(windows))
        return options, status, proof


def verify_attempt(attempt, capability, floor, cap, seed, saved, anchor, inspected):
    previous.verify_coherent_attempt(attempt, capability, floor, cap, seed, saved, anchor, inspected)
    fit = attempt['fitted']
    windows = fit.get('archived_source_activity')
    coordinated = 'producer_repair' in fit.get('coherent_fit', {})
    if windows is None:
        if coordinated:
            raise ValueError('coordinated repair needs authenticated source activity')
        return
    ordinary = fit.get('coherent_repair')
    if saved is None or saved[0][0][1] != report.MODE or ordinary is None or ordinary['selected'] is not None:
        raise ValueError('report activity needs an unsuccessful screen of the archived source')
    bank = base.archive.transformations(saved, capability.allowed_commands)
    if (len(windows) != len(ordinary['resets']) or len(windows) != base.archive.TRIALS*len(bank)
            or any(not valid or raw < floor for _, raw, _, valid in ordinary['resets'])):
        raise ValueError('the archived source screen must be complete and authenticated')
    source = filter_model.Source(*saved[0][0][2][0][1][0])
    if any(not 0 <= count <= max(0, (charge - 1 - source.commit)//source.period + 1)
           or not 0 <= reports <= count*(source.commit - 1)
           for (count, reports), (_, _, charge, _) in zip(windows, ordinary['resets'], strict=True)):
        raise ValueError('the old producer must execute during every counted report window')
    if coordinated and not absent(windows):
        raise ValueError('coordinated repair requires the archived report to have disappeared')


@contextmanager
def configured():
    with (previous.configured(), patch.object(base, 'Repair', Repair),
          patch.object(base.Evaluation, 'verify_coherent_attempt', staticmethod(verify_attempt))):
        yield
