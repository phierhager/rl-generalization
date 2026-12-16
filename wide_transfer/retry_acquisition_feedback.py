"""Give an independently screened alternative a chance when the first acquisition fails."""

from unittest.mock import patch

from wide_transfer import acquired_event_feedback as acquisition
from wide_transfer import persistent_event_feedback as events
from wide_transfer import protected_acquisition_feedback as protected
from wide_transfer import recurrent_randomized_service as review
from wide_transfer.recurrent_option_learning import pressures


FOCUSED = protected.focused


def build(world, reference, capability, deadline, seed, floor, score):
    initial_spend = world.spent
    discover, survey = acquisition.discover, acquisition.surveyed_programs
    discovery, seen, rollouts, surveyed = [], {}, [], []

    def record_discovery(native, ref, contract, limit, retreat, measure):
        def retain(trial):
            rollouts.append(trial)
            seen[id(trial)] = measure(trial)
            return seen[id(trial)]

        result = discover(native, ref, contract, limit, retreat, retain)
        discovery.append(result)
        return result

    def record_survey(*args, **kwargs):
        result = survey(*args, **kwargs)
        surveyed.append(result)
        return result

    with patch.multiple(acquisition, discover=record_discovery, surveyed_programs=record_survey):
        options, status, report = FOCUSED(world, reference, capability, deadline, seed, floor, score)

    candidates = [item for programs, _ in surveyed for item in programs if item[2]]
    first_spend = world.spent-initial_spend
    scope = (len(pressures(capability))-1)*review.PRESSURE_RESETS
    required = acquisition.ANCHOR_RESETS + events.PILOT_RESETS + events.MIN_FIT_RESETS + 2*review.SELECTION_RESETS + 2*scope
    sufficient = deadline-world.spent >= required*(world.interface.horizon+1)
    if status != 'complete' or report.get('acquired') or len(candidates) < 2 or not sufficient:
        return options, status, dict(report, acquisition_retry=False)

    _, first_anchor, _ = min(candidates, key=lambda item: (-item[0], item[1]))
    remaining_surveys = iter(surveyed)

    def reuse_discovery(_world, _reference, _contract, _limit, _floor, observer):
        for trial in rollouts:
            observer(trial)
        return discovery[0]

    def reuse_score(trial):
        identity = id(trial)
        return seen[identity] if identity in seen else score(trial)

    def alternate_survey(*_args, **_kwargs):
        programs, _ = next(remaining_surveys)
        return [(gain, rules, count if rules != first_anchor else 0) for gain, rules, count in programs], 0

    with patch.multiple(acquisition, discover=reuse_discovery, surveyed_programs=alternate_survey):
        options, status, retry = FOCUSED(world, reference, capability, deadline, f'{seed}:alternate', floor, reuse_score)
    return options, status, dict(retry, start=initial_spend, global_charge=retry['global_charge']+first_spend,
                                 acquisition_retry=True, first_acquisition_charge=first_spend)
