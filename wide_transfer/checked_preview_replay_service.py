"""Run checked preview continuation reuse through the existing live admission service."""

from statistics import mean
from unittest.mock import patch

from wide_transfer import preview_boundary_development as boundary
from wide_transfer import spaced_reply_live_development as delayed


replay, motion = boundary.replay, delayed.motion
TAG, RECHECK_RESETS = replay.TAG, 6


def collect(trials, reference, cap, seed, archive):
    if archive:
        rules, prior = archive
        old = restore(reference, trials.span - 1, rules, evidence=True)
        recent = trials.gather(old, RECHECK_RESETS, 'preview_archive_recheck')
        if len(recent) == RECHECK_RESETS and mean(value for _, value in recent) - trials.floor >= .8 * prior:
            return rules, 'retained_preview_policy'
        if not trials.clean:
            return (), 'unverified_preview_archive'
    scout, begin = [], trials.gather

    def capture(actor, count, stage):
        histories = begin(actor, count, stage)
        if stage == 'preview_unstructured':
            scout.extend(histories)
        return histories

    with patch.object(trials, 'gather', capture):
        onset, finding = boundary.discover(trials, reference, cap, seed)
    if onset is None or not trials.clean:
        return (), finding['stage']
    commands = tuple(action for action in cap.allowed_commands if action != reference.fallback)
    explorer = replay.Preview(reference, onset, commands=commands, seed=f'{seed}:after-preview')
    fit = trials.gather(replay.trajectories.DeadlineController(explorer), trials.available(), 'preview_live_outcomes')
    bank, _ = replay.enroll([*fit, *scout], onset, trials.floor, canonical=True)
    rules = (((TAG, True, (onset, tuple(sorted(bank.items())))), ()),) if trials.clean and bank else ()
    return rules, 'preview_candidate' if rules else 'unresolved_preview_candidate'


def fit(self, world, reference, capability, deadline, seed, floor, score, *, reuse=True):
    archive = getattr(self, 'preview_replay_archive', None) if reuse else None
    inherited = motion.BASE_FIT

    def attempt(learner, native, baseline, cap, end, stream, anchor, metric):
        if self.renewal.failed or self.renewal.fault_seen:
            return inherited(learner, native, baseline, cap, end, stream, anchor, metric)
        start = native.spent
        challenges = motion.previous.existing
        span = native.interface.horizon + 1
        reserve = challenges.REPAIR_CHALLENGES * (len(cap.catalogue.names) - 1) * span
        trials = delayed.evidence.Trials(native, cap, end - reserve, anchor, metric)
        if archive is None and trials.available() < boundary.PASSIVE + boundary.RANDOM + 12:
            return inherited(learner, native, baseline, cap, end, stream, anchor, metric)
        with patch.object(native, 'discovery_scope', True):
            rules, finding = collect(trials, baseline, cap, stream, archive)
        source = tuple(trials.receipts)
        if native.spent - start != sum(item[2] for item in source):
            raise ValueError('account for all protected preview evidence')
        info = dict(start=start, source=source, fit_charge=native.spent-start, route=TAG,
                    preview_replay=finding, preview_replay_reused=finding == 'retained_preview_policy')
        if not trials.clean:
            return (), 'mode_mismatch', info
        if rules:
            info['structured_candidate'] = TAG
            refusal = challenges.repair_challenge(native, baseline, cap, end, stream, anchor, metric, info)
            if refusal:
                if refusal == 'command_pair_pressure_loss':
                    self.renewal.fault_seen = True
                return (), 'mode_mismatch' if refusal == 'mode_mismatch' else 'complete', dict(info, route=refusal)
            return delayed.evidence.proposal(rules), 'complete', info
        proposals, status, previous = inherited(learner, native, baseline, cap, end, stream, anchor, metric)
        combined = source + tuple(previous['source'])
        if native.spent - start != sum(item[2] for item in combined):
            raise ValueError('the preview fallback must retain the complete evidence charges')
        return proposals, status, dict(previous, start=start, source=combined, fit_charge=native.spent-start,
                                        preview_replay=finding)

    if archive is not None:
        return attempt(self, world, reference, capability, deadline, seed, floor, score)
    with patch.object(motion, 'BASE_FIT', attempt):
        return delayed.fit(self, world, reference, capability, deadline, seed, floor, score, reuse=reuse)


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == TAG:
        (tag, canonical, (onset, bank)), proof = rules[0]
        policy = (((tag, canonical, (onset, dict(bank))), proof),)
        return replay.restore(reference, horizon, policy, evidence=evidence)
    return delayed.restore(reference, horizon, rules, evidence=evidence)


def restore_local(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == TAG:
        return restore(reference, horizon, rules, evidence=evidence)
    return delayed.restore_local(reference, horizon, rules, evidence=evidence)


def admitted(self, candidate, proof, ordinary, floor):
    delayed.admitted(self, candidate, proof, ordinary, floor)
    if candidate[2][0][0][0] == TAG:
        values = [value for mode, value, _, valid in proof['entry_evidence'] if mode == ordinary and valid]
        self.preview_replay_archive = candidate[2], mean(values) - floor


class Renewal(delayed.Renewal):
    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def compare(native, checked, baseline, policy, mode, order, score, floor):
            start, changed = self.world.spent, policy is not self.last
            result = parent(native, checked, baseline, policy, mode, order, score, floor)
            if isinstance(getattr(policy, 'base', None), replay.Preview):
                if changed:
                    self.last, self.through = policy, start
                self.active = checked, policy, score
            return result

        return compare

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), replay.Preview):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


def evaluate(design, identity, namespace):
    portfolio = delayed.portfolio
    original_summary = portfolio.summarize

    def summarize(panel, family, law, seed, history, switch, clocks, width):
        result = original_summary(panel, family, law, seed, history, switch, clocks, width)
        for trial, attempt in zip(result['trials'], history['attempts'], strict=True):
            fitted = attempt['fitted']
            trial.update(preview_replay=fitted.get('preview_replay'),
                         preview_replay_reused=fitted.get('preview_replay_reused'))
            if trial['approval'] and fitted.get('preview_replay_reused'):
                trial['reused'] = True
        return result

    with (patch.multiple(portfolio.replies, restore=restore, restore_local=restore_local, admitted=admitted, Renewal=Renewal),
          patch.multiple(portfolio, fit_joint_reply=fit, summarize=summarize)):
        return portfolio.case(design, identity, delayed_motion=True, joint_replies=True, namespace=namespace)
