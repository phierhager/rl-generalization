"""Screen rotations of an admitted waveform using a freshly checked phase map."""

from random import Random
from unittest.mock import patch

from wide_transfer import combined_evidence_feedback as combined
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import recurrent_archive_transforms as archive
from wide_transfer.recurrent_option_learning import SCREEN_RESETS, pressures


def rotations(program):
    return tuple(dict.fromkeys(program[offset:] + program[:offset] for offset in range(len(program))))


class CycleReplay(archive.Replay):
    def build(self, world, reference, capability, deadline, seed, floor, score, *, reuse):
        saved = self.archives.get(world)
        if (saved is None or saved.inspected or len(saved.rules) != 1
                or saved.rules[0][0][0] != cycles.TAG or not saved.rules[0][0][-1]):
            return combined.build(world, reference, capability, deadline, seed, floor, score)

        (previous_header, previous_program), = saved.rules
        orbit = rotations(previous_program)
        survey = cycles.survey.survey
        details = dict(phase_shortlist=0, phase_shortlist_charge=0, phase_shortlist_selected=False,
                       reused_waveform=False)

        def shortlist(native, reader, base, contract, bank, limit, retreat, measure):
            if not bank or bank[0][1][0][0][1] != previous_header[1]:
                return survey(native, reader, base, contract, bank, limit, retreat, measure)
            if not set(previous_program).issubset(contract.allowed_commands):
                return survey(native, reader, base, contract, bank, limit, retreat, measure)
            header = bank[0][1][0][0]
            size = min(len(orbit), len(bank))
            candidates = ([(f'archived-rotation-{index}', ((header, program),))
                           for index, program in enumerate(orbit[:size])] if reuse
                          else Random(f'fresh-matched-phase:{seed}').sample(bank, size))
            cap = reader.interface.horizon + 1
            reserve = cap * (size * cycles.survey.SURVEY_RESETS + len(pressures(contract)) * SCREEN_RESETS)
            if reader.spent + reserve > limit:
                return survey(native, reader, base, contract, bank, limit, retreat, measure)

            saved.inspected = True
            start = reader.spent
            ranked, status, surveyed = survey(native, reader, base, contract, candidates, start + reserve, retreat, measure)
            selected = bool(status == 'complete' and ranked and ranked[0][0] >= archive.RETAINED_GAIN * saved.ordinary_gain)
            details.update(phase_shortlist=size, phase_shortlist_charge=reader.spent-start,
                           phase_shortlist_selected=selected, reused_waveform=selected and reuse)
            if status != 'complete' or selected:
                return ranked, status, surveyed
            ranked, status, extra = survey(native, reader, base, contract, bank, limit, retreat, measure)
            return ranked, status, surveyed + extra

        with patch.object(cycles.survey, 'survey', shortlist):
            choices, status, fit = combined.build(world, reference, capability, deadline, seed, floor, score)
        return choices, status, dict(fit, **details)
