"""Attribute signed repetition-assay decisions and loss draws to their recorded stage."""

from collections import Counter, defaultdict

from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.repeat_assurance_repair import veto_ticket
from wide_transfer.triggered_audit_transfer import PHASES


ASSAY_STATES = ('reserve', 'untested_context', 'unconfirmed', 'validated')
SCORE_COUNTS = ('active', 'repair_attempts', 'recertified', 'completed_reviews', 'confirmed_vetoes',
                'audited_vetoes', 'reviewed_parent_releases', 'direct_loss_draws', 'fresh_harm')


def loss_stages(losses, clock, repaired):
    losses = [time for time in losses if time <= clock]
    after = repaired is not None and any(time > repaired for time in losses)
    before = any(repaired is None or time <= repaired for time in losses)
    return bool(losses), before, after


def observations(row):
    for arm, ledger in row['arms'].items():
        if ledger['refused']:
            continue
        for phase, clock in zip(PHASES, row['clocks'], strict=True):
            repair, review = ledger['repair'], ledger['review']
            repair_started = repair is not None and row['switch'] <= repair['start'] <= clock
            review_started = review is not None and row['switch'] <= review['start'] <= clock
            repaired = repair_started and repair['start'] <= repair['finish'] <= clock
            reviewed = review_started and review['start'] <= review['finish'] <= clock
            evidence = review['evidence'] if reviewed else None
            candidate = repair['candidate'] if repair_started and ledger['budget']['fit_finished'] <= clock else None
            approved = repaired and repair['approved']
            stage = evidence['status'] if evidence else None
            if stage is not None and stage not in ASSAY_STATES:
                raise ValueError('unexpected disposition in the signed assay')
            veto = reviewed and review['veto'] is not None
            first = repair['finish'] if approved else None
            direct, direct_before, direct_after = loss_stages(ledger['live_losses'], clock, first)
            raw, raw_before, raw_after = loss_stages(ledger['raw_losses'], clock, first)
            phase_score = ledger['scores'][phase]
            ticket = live_at(ledger['timeline'], clock)
            if phase_score['active'] != (ticket is not None):
                raise ValueError('an assessed active policy must be present on its recorded timeline')
            yield (row['family'], row['regime'], arm, phase), dict(
                draws=1, active=phase_score['active'], repair_started=repair_started,
                context_fit=bool(candidate and candidate[1]), review_started=review_started,
                repair_attempts=repaired, recertified=approved,
                completed_reviews=reviewed, confirmed_vetoes=veto, audited_vetoes=veto and review['approved'],
                reviewed_parent_releases=reviewed and not veto and review['approved'],
                additional_mode_nominated=bool(evidence and len(evidence['modes']) > 2
                                               and evidence.get('verification_mode') in evidence['modes'][2:]),
                pressure_pairs=len(evidence['pairs']) if evidence else 0,
                active_veto=veto_ticket(ticket), pre_repair_live_loss=direct_before,
                post_repair_live_loss=direct_after, direct_loss_draws=direct,
                pre_repair_raw_loss=raw_before, post_repair_raw_loss=raw_after, raw_loss_draws=raw,
                fresh_harm=phase_score['offered_harm'],
                **{f'assay_{status}': stage == status for status in ASSAY_STATES})


class Stages:
    def __init__(self):
        self.counts = defaultdict(Counter)

    def add(self, signed_case):
        for key, observation in observations(signed_case):
            self.counts[key].update(observation)

    def compare(self, registered_cells):
        official = {(row['family'], row['regime'], row['arm'], row['phase']): row
                    for row in registered_cells if row['qualified']}
        if official.keys() != self.counts.keys():
            raise ValueError('the stage comparison changed the registered family, law, arm, or clock')
        results = []
        for key, counts in sorted(self.counts.items()):
            if any(counts[field] != official[key][field] for field in ('draws', *SCORE_COUNTS)):
                raise ValueError(f'the signed raw history did not reproduce a registered cell for {key}')
            if sum(counts[f'assay_{status}'] for status in ASSAY_STATES) != counts['completed_reviews']:
                raise ValueError(f'a completed review must report its disposition for {key}')
            keys = dict(zip(('family', 'regime', 'arm', 'phase'), key, strict=True))
            results.append(dict(keys, **counts))
        return results
