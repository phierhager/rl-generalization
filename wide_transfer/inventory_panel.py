"""Register stochastic replenishment using the shared protected episode interface."""

from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import EnvelopeEpisodes, Family
from wide_transfer.native_inventory import FLOOR, HORIZON, Inventory
from wide_transfer.panel import FALLBACK, REGIMES


FAMILY = "inventory_lost_sales"
FAMILIES = {FAMILY: Family(HORIZON, baseline=FLOOR)}


def regimes(family):
    if family != FAMILY:
        raise ValueError(f"unregistered inventory family: {family}")
    return REGIMES


class InventoryEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, source):
        spec = FAMILIES[family]
        self.task = Inventory(source)
        actions = (*self.task.actions, FALLBACK)
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.encoder.features,
                                           self.task.feedback, fixed_retreat=spec.baseline, early_exit_floor=spec.baseline,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
