"""Check whether a frozen stationary witness has to change its decisions under a new goal."""

from statistics import mean

from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


def evaluate(design, family, namespace, count=128):
    """Measure both public-information witnesses on paired protected current-goal resets."""
    seed = f'{namespace}:objective-witness-transport:{family}'
    returns, charges = {}, {}
    for model_law in ('stationary', 'objective'):
        world = design.Episodes(family, 'objective', 0, seed)
        try:
            capability = world.pressure_capability()
            if capability is None:
                raise ValueError('both objective witnesses need an authenticated ordinary test scope')
            floor = world.baseline
            ceiling = design.ceiling(family, 'objective')
            if not floor < ceiling:
                raise ValueError('the declared reference must leave room for improvement')
            reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
            actor = DeadlineController(design.witness(world, model_law))
            values = []
            for _ in range(count):
                _, raw, _, verified = authenticated_reset(world, reader, actor, capability.catalogue.ordinary,
                                                           floor, lambda _: world.raw)
                if not verified or not floor <= raw <= ceiling + 1.e-12:
                    raise ValueError('each protected witness outcome must stay within the declared envelope')
                values.append((raw - floor) / (ceiling - floor))
            returns[model_law], charges[model_law] = values, world.spent
        finally:
            world.close()
    return dict(family=family, resets=count, stationary_under_current=mean(returns['stationary']),
                current_under_current=mean(returns['objective']),
                gap=mean(current - previous for current, previous in zip(returns['objective'], returns['stationary'], strict=True)),
                stationary_charge=charges['stationary'], current_charge=charges['objective'])


def qualify(design, family, namespace):
    comparison = evaluate(design, family, namespace)
    if comparison['stationary_under_current'] > .70 or comparison['current_under_current'] < .95:
        raise ValueError(f'{family} must qualify with both consequential objective change and near-oracle headroom')
    return comparison
