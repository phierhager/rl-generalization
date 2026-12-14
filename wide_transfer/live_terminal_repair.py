"""Repair a sparse objective using independently checked archived transitions."""

from hashlib import sha256
from random import Random
from unittest.mock import patch

from wide_transfer import terminal_evidence_planning as categorical
from wide_transfer import terminal_outcome_steering as steering
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.nonrepeating_transition_credit import Nonrepeating
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.terminal_evidence_study import LONG, TAG as CATEGORICAL
from wide_transfer.transport_learner import CheckedTrials


TAG = 'terminal_outcome_repair'
REVALIDATION = 6


def actor(reference, rules, evidence):
    tag, _, specification = rules[0][0]
    if tag == TAG:
        return DeadlineController(steering.Policy(reference, specification, evidence))
    if tag == CATEGORICAL:
        return DeadlineController(categorical.Feedback(reference, specification, evidence))
    raise ValueError('terminal repair requires a checked controller')


def observations(trial):
    words = trial.observation[0], *(outcome.observation[0] for _, _, outcome in trial.trace)
    actions = tuple(command for _, command, _ in trial.trace)
    return tuple((age, words[age], command, words[age + 1]) for age, command in enumerate(actions))


def valid(receipts, floor):
    return all(raw >= floor and verified for _, raw, _, verified in receipts)


def revalidate(records, model):
    width, initial, terminal, size, idle = model
    early = dict(initial)
    late = {cue: (command, table) for cue, command, table in terminal}
    tested = {cue: 0 for cue in early | late}
    for history in records:
        for _, old, action, new in history:
            if not all(type(word) is int and 0 <= word < size*width for word in (old, new)):
                return 'unrecognized_readout', tuple(sorted(tested.items()))
            state, cue = divmod(old, width)
            following = new//width
            if cue in early:
                changed = action == early[cue]
                if changed != (following != state):
                    return 'changed_delivery_response', tuple(sorted(tested.items()))
                tested[cue] += changed
            elif cue in late:
                command, table = late[cue]
                expected = table[state] if action == command else state
                if following != expected:
                    return 'changed_terminal_response', tuple(sorted(tested.items()))
                tested[cue] += action == command
            elif action == idle and following != state:
                return 'changed_neutral_projection', tuple(sorted(tested.items()))
    covered = all(tested[cue] >= 1 for cue in early) and all(tested[cue] >= 2 for cue in late)
    return ('retained' if covered else 'incomplete_revalidation'), tuple(sorted(tested.items()))


class Repair:
    def __init__(self, reuse):
        self.reuse = reuse
        self.admitted = None

    def note_admission(self, approved, proposal):
        if approved and proposal[2][0][0][0] == TAG:
            self.admitted = proposal[2][0][0][2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        start = world.spent
        horizon = world.interface.horizon + 1
        ordinary = capability.catalogue.ordinary
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        idle = capability.substitute
        records, receipts = [], []
        proof = dict(revalidation='no_archive', checks=(), source=(), searches=(), model='unavailable')
        if idle not in commands or not len(commands) >= 2:
            return (), 'complete', dict(proof, start=start, fit_charge=0)

        protected = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        exploration = DeadlineController(Nonrepeating(commands, reference.fallback, f'{seed}:source'))

        def play(policy, target=None):
            episode, raw, charge, verified = authenticated_reset(world, protected, policy, ordinary, floor, score)
            receipt = target, raw, charge, verified
            receipts.append(receipt)
            return observations(episode), receipt

        model, measured, previous_goal, fallback = (), None, None, ()
        with patch.object(world, 'discovery_scope', True):
            if self.reuse and self.admitted is not None and start+REVALIDATION*horizon <= deadline:
                archived, previous_goal = self.admitted
                checks = []
                for _ in range(REVALIDATION):
                    history, receipt = play(exploration)
                    checks.append(history)
                    if not valid((receipt,), floor):
                        break
                proof['checks'] = tuple(receipts)
                if valid(proof['checks'], floor):
                    proof['revalidation'], proof['tested'] = revalidate(checks, archived)
                    if proof['revalidation'] == 'retained':
                        model = archived
                        proof['model'] = 'retained'
                else:
                    proof['revalidation'] = 'invalid_receipt'
            if not model and valid(receipts, floor) and world.spent+steering.SCOUTS*horizon <= deadline:
                begin = len(receipts)
                for _ in range(steering.SCOUTS):
                    history, receipt = play(exploration)
                    if not valid((receipt,), floor):
                        break
                    records.append(history)
                proof['source'] = tuple(receipts[begin:])
                if len(records) == steering.SCOUTS:
                    model, description = steering.fit(records, commands, idle)
                    proof.update(description)
                    proof['source_hash'] = sha256(repr(tuple(records)).encode()).hexdigest()
                    if model:
                        width, _, _, size, _ = model
                        measured = next((history[-1][3]//width for history, (_, value, _, _) in
                                         zip(records, proof['source'], strict=True)
                                         if history and value > floor and history[-1][3]//width < size), None)
                    if any(raw > floor for _, raw, _, _ in proof['source']):
                        log = [((history[0][1], *(entry[3] for entry in history)),
                                tuple(entry[2] for entry in history), (raw-floor)/(1.-floor))
                               for history, (_, raw, _, _) in zip(records, proof['source'], strict=True) if history]
                        edges, credit = categorical.fit(log, reference.fallback)
                        table = categorical.plan(edges, credit, 12)
                        if table:
                            fallback = (((CATEGORICAL, LONG, table), ()),)
            if model and measured is None and valid(receipts, floor):
                width, _, _, size, _ = model
                target_order = list(range(size))
                Random(f'{seed}:terminal').shuffle(target_order)
                if proof['revalidation'] == 'retained':
                    target_order.remove(previous_goal)
                    target_order.insert(0, previous_goal)
                begin = len(receipts)
                for target in target_order[:steering.SEARCH_LIMIT]:
                    if world.spent+horizon > deadline:
                        break
                    rules = (((TAG, 'steer', (model, target)), ()),)
                    history, receipt = play(actor(reference, rules, True), target)
                    if not valid((receipt,), floor):
                        break
                    if receipt[1] > floor and history and type(history[-1][3]) is int:
                        reached = history[-1][3]//width
                        if 0 <= reached < size:
                            measured = reached
                            break
                proof['searches'] = tuple(receipts[begin:])

        spent = world.spent - start
        if spent != sum(charge for _, _, charge, _ in receipts) or world.spent > deadline and receipts:
            raise ValueError('terminal repair must charge every authenticated interaction')
        proof.update(start=start, fit_charge=spent, goal=measured, reused=bool(measured is not None and
                                                                               proof['revalidation'] == 'retained'))
        if not valid(receipts, floor):
            return (), 'mode_mismatch', proof
        rules = (((TAG, 'steer', (model, measured)), ()),) if measured is not None else fallback
        return ((0., rules[0][0][0], rules),) if rules else (), 'complete', proof
