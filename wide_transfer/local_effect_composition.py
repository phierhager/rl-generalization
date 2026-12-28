"""Development study of combining spatial motion with a checked local action effect."""

from collections import Counter
from statistics import mean
from unittest.mock import patch

from wide_transfer import interventional_motion as motion
from wide_transfer import interventional_motion_external_panel as previous
from wide_transfer import interventional_motion_transfer as maps
from wide_transfer import observed_effect_external_panel as modern
from wide_transfer import recurrent_pressure_admission_development as pressure
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials

DRAWS = tuple(range(1965200, 1965456))
ENGINEERING = 1965999
LAWS = 'stationary', 'actions', 'dynamics', 'objective', 'observation'
ASSESS = 32
TAG = 'local_effect_map'


def roles(left, right, geometry):
    if geometry.interact is None or geometry.idle is None:
        return ()
    lattice, origin = maps.lattice(left)
    if lattice <= 1 or geometry.unit % lattice or maps.lattice(right) != (lattice, origin):
        lattice, origin = 1, 0

    def evidence(rows, radix, power):
        changed, used, idle_changes = Counter(), Counter(), Counter()
        for before, command, after in rows:
            if motion.pose(before, geometry.unit) != motion.pose(after, geometry.unit):
                continue
            source = ((before-origin)//lattice)//power % radix
            target = ((after-origin)//lattice)//power % radix
            if command == geometry.interact:
                used[source] += 1
                changed[source] += source != target
            elif command == geometry.idle:
                idle_changes[source] += source != target
        return changed, used, idle_changes

    ranked = []
    for radix, power in motion.field_sizes(geometry.unit//lattice):
        folds = [evidence(rows, radix, power) for rows in (left, right)]
        labels = tuple(sorted(value for value in folds[0][0]
            if all(changes[value] >= 2 and changes[value] >= .25*used[value] and not idle[value]
                   for changes, used, idle in folds)))
        if labels:
            successes = sum(changes[value] for changes, _, _ in folds for value in labels)
            opportunities = sum(used[value] for _, used, _ in folds for value in labels)
            ranked.append((successes, successes/opportunities, power, radix, labels))
    if not ranked:
        return ()
    hits, purity, place, radix, labels = max(ranked)
    return radix, place, lattice, origin, labels, hits, purity


class AppliedMap(motion.MapPolicy):
    def __init__(self, geometry, fallback, fields, targets, learned, *, evidence):
        super().__init__(geometry, fallback, fields, targets, evidence=evidence)
        self.learned = learned

    def start(self, observation):
        self.applied = Counter()
        return super().start(observation)

    def action(self, state, remaining, abort=False):
        if not (abort or self.invalid or self.ended or state[2]):
            point, _, _, token = state
            radix, power, lattice, origin, labels, _, _ = self.learned
            displayed = ((token-origin)//lattice)//power % radix
            if displayed in labels and self.applied[point[0]] < 2:
                return self.geometry.interact
        return super().action(state, remaining, abort)

    def advance(self, state, action, observation):
        if action == self.geometry.interact:
            self.applied[state[0][0]] += 1
        return super().advance(state, action, observation)


def restore(reference, _, rules, *, evidence=False):
    header, commands = rules[0]
    if header[0] == motion.TAG:
        return motion.restore(reference, rules, evidence=evidence)
    tag, raw_geometry, field_codes, targets, learned = header
    geometry = motion.Geometry(*raw_geometry)
    if tag != TAG or tuple(commands) != geometry.commands() or geometry.interact is None:
        raise ValueError('the verified local operation needs its fitted motion roles')
    fields = tuple(motion.Field(*code) if code else None for code in field_codes)
    return DeadlineController(AppliedMap(geometry, reference.fallback, fields, targets, learned, evidence=evidence))


def settings(name):
    return (modern, modern.STENCIL) if name == 'current' else (previous, previous.TRACK)


def collect(panel, family, law, seed):
    world = panel.Episodes(family, law, 0, f'{seed}:shared')
    reference, cap = panel.reference(world), world.pressure_capability()
    learned = ()

    def detect(left, right, geometry):
        nonlocal learned
        learned = roles(left, right, geometry)
        return maps.normalized_fields(left, right, geometry)

    try:
        with patch.object(motion, 'fit_fields', detect):
            candidates, status, receipt = motion.propose(world, reference, cap, 18000, seed, world.baseline,
                                                          lambda _: world.raw, mode='map')
        return status, candidates[0][2] if candidates else (), learned, receipt, world.spent
    finally:
        world.close()


def apply(panel, family, law, seed, rules, mode):
    world = panel.Episodes(family, law, 0, f'{seed}:{mode}')
    reference, cap, floor = panel.reference(world), world.pressure_capability(), world.baseline
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    try:
        if mode == 'entry':
            if not rules:
                return {}
            with patch.object(pressure, 'control', restore):
                proposal = (0., rules[0][0][0], rules)
                _, audit = entry.short_admission(world, reader, reference, cap, proposal, floor,
                                                lambda _: world.raw, seed, reset=authenticated_reset)
            entry.verify_admission(audit, cap, floor, world.interface.horizon+1, seed)
            return audit
        policy = restore(reference, 0, rules, evidence=True) if rules else DeadlineController(reference)
        settings = [authenticated_reset(world, reader, policy, cap.catalogue.ordinary, floor, lambda _: world.raw)
                    for _ in range(ASSESS)]
        if not all(verified for _, _, _, verified in settings):
            raise ValueError('the held-out assay needs its own protected reset stream')
        width = panel.ceiling(family, law)-floor
        return dict(raw_gain=(mean(raw for _, raw, _, _ in settings)-floor)/width,
                    losses=sum(raw < floor for _, raw, _, _ in settings))
    finally:
        world.close()


def case(identity):
    label, law, draw = identity
    panel, family = settings(label)
    seed = f'disclosed-checked-local-effect-rule:{family}:{draw}'
    status, incumbent, learned, evidence, charged = collect(panel, family, law, seed)
    candidate = incumbent
    if incumbent and learned:
        (_, _, raw, fields, targets), commands = incumbent[0]
        candidate = (((TAG, raw, fields, targets, learned), commands),)
    results = {}
    for name, rules in zip(('navigation', 'local_effect'), (incumbent, candidate), strict=True):
        audit = apply(panel, family, law, seed, rules, 'entry')
        result = apply(panel, family, law, seed, rules, 'assay')
        result.update(audit=audit, offered=0.95*result['raw_gain'] if audit.get('status') == 'approved' else 0.)
        results[name] = result
    return dict(family=family, law=law, draw=draw, status=status, learned=learned,
                motion_charge=charged, receipt=evidence, arms=results)
