"""Compare feedback rules learned from the same protected trajectories."""

from hashlib import sha256
import json
from unittest.mock import patch

from wide_transfer import live_readout_commitment_external_panel as panel
from wide_transfer import protected_transition_credit as learner
from wide_transfer import readout_decision_selection as admission
from wide_transfer.recurrent_option_online import FIT_CHARGE


ARMS = learner.ARMS


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-transition-credit:v1:{family}:{draw}'
    world = panel.Episodes(family, law, 0, f'{seed}:fit')
    try:
        reference = panel.reference(world)
        available = world.pressure_capability() is not None and world.interface.can_preserve_retreat
        if not available:
            refused = dict(refused=True, charged=world.spent)
            return dict(task=family, family=family, law=law, draw=draw, arms=dict.fromkeys(ARMS, refused))
        experience, proof = learner.collect(world, reference, seed, world.baseline, lambda _: world.raw, FIT_CHARGE)
        proposals, boundaries = learner.fit(experience)
        charged = world.spent
    finally:
        world.close()

    arms, matched = {}, {}
    for arm, rules in proposals.items():
        policy = rules[0][0][2:] if rules else ()
        wire = sha256(json.dumps(policy, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        if wire not in matched:
            with patch.object(admission, 'restore', learner.restore):
                matched[wire] = admission.admit_and_assess(panel, family, law, seed, rules, charged)
        arms[arm] = dict(matched[wire], mode=arm if rules else None, policy_sha256=wire)
    return dict(task=family, family=family, law=law, draw=draw, arms=arms, fit=proof, boundaries=boundaries)
