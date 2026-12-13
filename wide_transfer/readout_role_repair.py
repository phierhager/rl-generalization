"""Recheck archived producing commands and refit their value under the current law."""

from collections import Counter, defaultdict
from random import Random
from unittest.mock import patch

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import adaptive_readout_producer as adaptive
from wide_transfer import adaptive_readout_study as previous
from wide_transfer import recurrent_randomized_service as service
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.persistent_event_feedback import readings
from wide_transfer.recurrent_feedback_expansion import UnverifiedReset
from wide_transfer.recurrent_option_learning import pressures
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.timed_readout_portfolio import Portfolio
from wide_transfer.transport_learner import CheckedTrials


REFERENCE_RESETS, CHECK_RESETS, MIN_FIT = 4, 4, 32


def archived_roles(rules):
    header = rules[0][0]
    if header[0] == adaptive.TAG:
        _, earlier, alternatives, _, _ = header
        roles = tuple(readout.Role(*code) for code in alternatives)
        return tuple((readout.Role(*earlier), role) for role in roles)
    if header[0] == readout.TAG:
        _, _, codes, _ = header
        return (tuple(readout.Role(*code) for code in codes),)
    return ()


def revalidate(sample, reference, programs, seed):
    # The archive supplies only intervention cues and commands to this check.
    programs = tuple(tuple(readout.Role(role.cue, role.command, (), ()) for role in program) for program in programs)
    paths = []
    for _ in range(REFERENCE_RESETS):
        actor = readout.ReadoutPolicy(reference, (), (), None, evidence=True)
        trial, _, safe = sample(actor)
        if not safe:
            return (), (), (), ()
        paths.append(readings(trial))
    passive = frozenset(token for path in paths for token in path)
    roles = programs[0]
    if len(roles) == 2 and len(programs) > 1:
        earlier, later = (role.cue for role in roles)
        orders = {path.index(earlier) < path.index(later) for path in paths if earlier in path and later in path}
        if orders != {True}:
            return (), (), (), ()

    rounds = [(i, None, program) for i, program in enumerate(programs)]
    rounds.extend((None, omitted, tuple(role for index, role in enumerate(roles) if index != omitted))
                  for omitted in range(len(roles)))
    rounds *= CHECK_RESETS
    Random(f'current-producer-revalidation:{seed}').shuffle(rounds)
    complete, observations, omissions = Counter(), defaultdict(set), Counter()
    for index, omitted, program in rounds:
        actor = readout.ReadoutPolicy(reference, program, passive, None, evidence=True)
        trial, _, safe = sample(actor)
        if not safe:
            return (), (), (), ()
        path = readings(trial)
        if omitted is not None:
            omissions[omitted] += bool(readout.measurements(path, roles[omitted].cue, passive))
            continue
        for slot, role in enumerate(program):
            seen = readout.measurements(path, role.cue, passive)
            if seen:
                observations[index, slot].update(seen)
                complete[index, slot] += 1
    counts = tuple(tuple(complete[index, slot] for slot in range(len(roles))) for index in range(len(programs)))
    absent = tuple(omissions[index] for index in range(len(roles)))
    if min(min(ready) for ready in counts) < CHECK_RESETS-1 or any(absent):
        return (), (), counts, absent
    refreshed = []
    for index, program in enumerate(programs):
        candidate = []
        for slot, role in enumerate(program):
            if slot == 0:
                measured = set().union(*(observations[layout, slot] for layout in range(len(programs))))
            else:
                measured = observations[index, slot]
            lags = tuple(sorted({lag for lag, _ in measured}))
            tokens = tuple(sorted({token for _, token in measured}))
            candidate.append(readout.Role(role.cue, role.command, lags, tokens))
        if len(candidate) == 2 and set(candidate[0].tokens).intersection(candidate[1].tokens):
            return (), (), counts, absent
        refreshed.append(tuple(candidate))
    return tuple(refreshed), passive, counts, absent


def reuse(world, reference, capability, deadline, seed, floor, score, archived, *, flexible):
    if capability is None or not permits_exploration(world.interface, floor):
        raise ValueError('role repair requires authenticated protected exploration')
    start = world.spent
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    cap = reader.interface.horizon+1
    commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
    review = service.SELECTION_RESETS+(len(pressures(capability))-1)*service.PRESSURE_RESETS
    programs = archived_roles(archived)
    receipt = dict(start=start, global_charge=0, fit_charge=0, scope_charge=0, warm_attempted=False,
                   warm_validated=False, warm_output=False, warm_available_budget=deadline-start,
                   warm_revalidation_resets=0, warm_revalidation_charge=0, warm_layouts=(),
                   warm_full_resets=(), warm_omissions=(),
                   warm_fit_resets=0, warm_fit_sha256='', warm_query_visits=0, warm_fit_losses=0,
                   warm_fit_contexts=0, warm_selected_actions=0)

    def finish(options=(), status='complete'):
        if world.spent > deadline:
            raise ValueError('archived role repair overspent its charged interaction allowance')
        receipt['fit_charge'] = world.spent-start-receipt['global_charge']-receipt['scope_charge']
        return options, status, receipt

    if not programs or not all(role.command in commands for roles in programs for role in roles):
        return finish()
    preflight = REFERENCE_RESETS+CHECK_RESETS*(len(programs)+len(programs[0]))
    minimum_fit = MIN_FIT if flexible else readout.FIT_RESETS
    if world.spent+(preflight+minimum_fit+review)*cap > deadline:
        return finish()

    completed_resets = 0

    def sample(actor):
        nonlocal completed_resets
        episode, raw, _, verified = authenticated_reset(world, reader, DeadlineController(actor),
                                                        capability.catalogue.ordinary, floor, score)
        completed_resets += 1
        if not verified:
            raise UnverifiedReset
        return episode, raw, raw >= floor

    receipt['warm_attempted'] = True
    try:
        checked, passive, complete, omissions = revalidate(sample, reference, programs, seed)
        receipt.update(warm_validated=bool(checked), warm_revalidation_resets=completed_resets,
                       warm_full_resets=complete, warm_omissions=omissions, global_charge=world.spent-start,
                       warm_revalidation_charge=world.spent-start)
        if not checked:
            return finish()
        n_fit = min(readout.FIT_RESETS, (deadline-world.spent)//cap-review)
        if n_fit < minimum_fit:
            return finish()
        cues = tuple(sorted({key[0] for key, _ in archived[1:]} & passive))
        if not cues:
            return finish()
        available = tuple(tuple(map(adaptive.encode_role, roles)) for roles in checked)
        receipt['warm_layouts'] = available
        with patch.object(readout, 'FIT_RESETS', n_fit):
            if len(checked) == 2:
                earlier = checked[0][0]
                alternatives = tuple(program[1] for program in checked)
                selectors, decisions, digest, visits, total, losses = adaptive.fit(sample, reference, earlier, alternatives,
                                                                                   cues, passive, commands, seed, True)
                header = (adaptive.TAG, adaptive.encode_role(earlier), tuple(map(adaptive.encode_role, alternatives)),
                          tuple(sorted(passive)), tuple(sorted(selectors.items())))
                receipt.update(warm_query_visits=visits, warm_selected_actions=len(set(selectors.values())))
            else:
                decisions, total, losses, digest, _ = readout.fit(sample, reference, checked[0], passive, cues,
                                                               commands, seed, timing=True)
                header = readout.TAG, True, available[0], tuple(sorted(passive))
        receipt.update(warm_fit_resets=total, warm_fit_sha256=digest, warm_fit_losses=losses, warm_fit_contexts=len(decisions))
        if not decisions:
            return finish()
        rules = ((header, ()), *((key, (command,)) for key, command in sorted(decisions.items())))
        with patch.object(service, 'control', adaptive.control):
            gain, _ = service.shortlist(world, reader, reference, capability, rules, (), floor, score, seed)
            if gain is None:
                return finish()
            before = world.spent
            safe = service.screen(world, reader, reference, capability, rules, floor, score, seed)
            receipt['scope_charge'] = world.spent-before
        receipt['warm_output'] = safe
        return finish(((gain, header[0], rules),) if safe else ())
    except UnverifiedReset:
        if not receipt['warm_revalidation_resets']:
            receipt.update(warm_revalidation_resets=completed_resets, global_charge=world.spent-start,
                           warm_revalidation_charge=world.spent-start)
        return finish(status='mode_mismatch')


def build(portfolio, world, reference, capability, deadline, seed, floor, score, *, flexible):
    """Try protected role reuse once for an archive before the existing cold discovery."""
    saved = portfolio.archives.get(world)
    if saved is None or saved.inspected:
        return previous.build(portfolio, world, reference, capability, deadline, seed, floor, score, adapt=True)
    choices, status, warm = reuse(world, reference, capability, deadline, seed, floor, score, saved.rules, flexible=flexible)
    if warm['warm_attempted']:
        saved.inspected = True
    if choices or status != 'complete':
        return choices, status, warm
    options, status, cold = previous.build(portfolio, world, reference, capability, deadline, seed, floor, score, adapt=True)
    charges = {name: cold[name]+warm[name] for name in ('global_charge', 'fit_charge', 'scope_charge')}
    measures = {name: value for name, value in warm.items() if name.startswith('warm_')}
    return options, status, dict(cold, **measures, **charges, start=warm['start'])
