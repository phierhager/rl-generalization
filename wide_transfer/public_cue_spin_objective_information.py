"""Check that terminal verification separates otherwise identical objective laws."""
from itertools import product
from unittest.mock import patch

from wide_transfer import public_cue_spin_external as design
from wide_transfer import evidence_selected_qualification as study
from wide_transfer.scope_monitor_tasks import FAST, KEEP


class WithholdVerification:
    def __init__(self, actor):
        self.actor, self.representation = actor, actor.representation
        self.fallback, self.guards, self.table = actor.fallback, actor.guards, actor.table

    def action(self, context, remaining, abort=False):
        action = self.actor.action(context, remaining, abort)
        return KEEP if action == FAST else action


def trial(law, proposal, draw, verify):
    world = design.Episodes(design.NAME, law, 0, f'known-spin-contrast:{draw}')
    try:
        actor = design.witness(world, proposal)
        actor = actor if verify else WithholdVerification(actor)
        actor = study.learner.discovery.base.DeadlineController(actor)
        reader = study.live.CheckedTrials(study.live.EvidenceEpisodes(world, world.read_before_action))
        mode = world.pressure_capability().catalogue.ordinary
        with patch.object(world, 'discovery_scope', True):
            history, raw, charge, approved = study.live.authenticated_reset(world, reader, actor, mode, world.baseline,
                                                                             lambda _: world.raw)
        if not approved or charge != world.interface.horizon:
            raise ValueError('objective separation needs complete neutral trials')
        path = history.observation, tuple((action, result.observation) for _, action, result in history.trace)
        return path, raw - world.baseline
    finally:
        world.close()


if __name__ == '__main__':
    laws = 'stationary', 'objective'
    rows = []
    for proposal, draw in product(laws, range(64)):
        off = [trial(law, proposal, draw, False) for law in laws]
        on = [trial(law, proposal, draw, True) for law in laws]
        if off[0] != off[1] or off[0][1] != 0. or on[0][0] != on[1][0]:
            raise ValueError('the verification must be the only objective discriminator')
        if on[laws.index(proposal) ^ 1][1] != 0.:
            raise ValueError('a common controller must fail the opposite objective')
        rows.append((proposal, draw, on[laws.index(proposal)][1]))
    print(f'{len(rows)} paired nonverification logs matched without return evidence.')
    print(f'{len(rows)} paired verification traces also matched before payout.')
    print(f'Known proposals distinguished {sum(gain>0 for _,_,gain in rows)} of {len(rows)} pairs by payout.')
