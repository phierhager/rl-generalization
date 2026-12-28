"""Compare protected tag transport with fresh terminal credit after disclosed edits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import live_ordinary_readout_credit_development as live
from wide_transfer import ordinary_readout_credit_development as ordinary
from wide_transfer.command_readout_evidence_development import CONVEYOR, FERMENTER, TRAP
from wide_transfer.live_recipe_excitation_external_tasks import BUOYANCY


DRAWS = range(2306040, 2306048)
LAWS = 'stationary', 'dynamics', 'objective'
COLD, SCREEN, ASSESS = 48, 6, 24
SHIFTS = 0, 1, -1, 2
NAMESPACE = 'engineering-protected-numeric-tag-transport'


class TagTransport(live.Policy):
    def __init__(self, archived, shift):
        super().__init__(archived.geometry, archived.weights, archived.commands, archived.fallback)
        tags = tuple(self.geometry.tags)
        self.mapped = {tag: tags[(index + shift) % len(tags)] for index, tag in enumerate(tags)}

    def start(self, observation):
        word = super().start(observation)
        if type(word) is not int or word < 0:
            return word
        tag, _, _ = self.geometry.separate(word)
        return word + (self.mapped.get(tag, tag) - tag) * self.geometry.block


def fitted(histories, geometry, commands, horizon, fallback):
    if geometry is None:
        features, weights = ordinary.credit.returns.fit_returns(histories, commands, ordinary.credit.returns.HISTORY, horizon)
        return ordinary.credit.returns.HistoryPolicy(features, weights, commands, fallback, ordinary.credit.returns.HISTORY)
    weights, _ = ordinary.credit.fit_factored(histories, geometry, None, commands, horizon)
    return live.Policy(geometry, weights, commands, fallback)


def measure(case):
    module, family, law, draw = case
    panel = import_module(module)
    seed = f'{NAMESPACE}:{family}:{draw}'
    (source, commands, fallback, horizon, _, _), source_charge = ordinary.credit.protected_scout(
        panel, (family, 'stationary', draw), f'{seed}:source', count=COLD, with_witness=False)
    geometry = live.select_layout(source, commands, fallback)
    archive = fitted(source, geometry, commands, horizon, fallback)
    proposed = tuple(TagTransport(archive, direction) if geometry is not None and direction else archive for direction in SHIFTS)
    screens, screen_charge = ordinary.gather(panel, family, law, f'{seed}:screen', proposed, SCREEN, 'protected_tag_transport_screen')
    rank = sorted(range(1, len(proposed)), key=lambda index: (-mean(screens[index]), index))
    floor, ceiling = panel.FAMILIES[family].baseline, panel.ceiling(family, law)
    margin = .05 * (1. - floor)
    viable = [index for index in rank if all(mean(screens[index][fold::2]) >= mean(screens[0][fold::2]) + margin for fold in (0, 1))]
    selected = viable[0] if viable else 0
    (fresh, current_commands, _, _, _, _), fit_charge = ordinary.credit.protected_scout(
        panel, (family, law, draw), f'{seed}:fresh-fit', count=SCREEN * len(SHIFTS), with_witness=False)
    if current_commands != commands or fit_charge == 0 or screen_charge == 0:
        raise ValueError('both protected searches require the same known command catalogue')
    current_layout = live.select_layout(fresh, commands, fallback)
    updated = fitted(fresh, current_layout, commands, horizon, fallback)
    scans, charges = [], []
    for policy in (*proposed, updated):
        (scored,), measured = ordinary.gather(panel, family, law, f'{seed}:assessment', (policy,), ASSESS, 'protected_tag_transport_assessment')
        scans.append(scored)
        charges.append(measured)
    pays = tuple((mean(scores) - floor) / (ceiling - floor) for scores in scans)
    return dict(family=family, law=law, draw=draw, fields=len(geometry.fields) if geometry is not None else 0,
                tags=len(geometry.tags) if geometry is not None else 0, refit_fields=len(current_layout.fields) if current_layout is not None else 0,
                chosen_shift=SHIFTS[selected], archived=pays[0], transport=pays[selected], refit=pays[-1],
                shifted_forward=pays[1], shifted_backward=pays[2], shifted_twice=pays[3],
                source_charge=source_charge, transport_charge=screen_charge, refit_charge=fit_charge,
                assessment_charge=sum(charges), raw_loss=min(value for trajectory in scans for value in trajectory) < floor)


def cases():
    from wide_transfer import live_recipe_excitation_external as panel

    for family, law, draw in product((CONVEYOR, TRAP, FERMENTER, BUOYANCY), LAWS, DRAWS):
        module = panel if family == BUOYANCY else live.readout.FAMILIES[family]
        yield module.__name__, family, law, draw


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(measure, cases())))
