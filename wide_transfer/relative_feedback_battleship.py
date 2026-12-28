"""Evaluate action and outcome evidence in a native hidden-information game."""

from functools import cache
from random import Random
import re

import numpy as np

from wide_transfer.typed_portfolio import NumericalTokens


HEIGHT, WIDTH, SHOTS = 3, 4, 6
CELLS = HEIGHT * WIDTH
HORIZON = SHOTS + 1
PLACEMENT = re.compile(r"(horizontally|vertically).+\((\d+), (\d+)\)")
OBSERVED_SHOT = re.compile(r"(?:^|/)shot_(\d+)_(\d+):([A-Z])")


@cache
def game():
    import pyspiel

    return pyspiel.load_game("battleship", dict(board_height=HEIGHT, board_width=WIDTH, num_shots=SHOTS,
                                               ship_sizes="[2;1]", ship_values="[1.0;1.0]", allow_repeated_shots=False))


class Battleship:
    actions = tuple(range(CELLS))

    def __init__(self, rng, spec):
        self.rng, self.floor, self.protected = rng, spec.baseline, spec.qualified
        self.encoder = NumericalTokens(np.zeros(3 * CELLS), np.repeat((3, 1, 1), CELLS))

    def read(self, regime, active):
        masked = regime == "observation" and active
        results = np.zeros(CELLS)
        self.reported_hits = ()
        if masked:
            results[list(self.shots)] = 1
        else:
            status = {"W": 1, "H": 2, "S": 3}
            messages = OBSERVED_SHOT.findall(self.state.information_state_string(0))
            self.reported_hits = tuple((int(row) * WIDTH + int(column), symbol) for row, column, symbol in messages)
            for shot, symbol in self.reported_hits:
                results[shot] = status[symbol]
        own, incoming = np.zeros(CELLS), np.zeros(CELLS)
        own[list(self.fleets[0])] = 1
        incoming[list(self.opponent_shots)] = 1
        return self.encoder.read(np.r_[results, own, incoming], revision=masked)

    def reset(self, regime, active):
        self.play = Random(self.rng.getrandbits(64))
        self.state = game().new_initial_state()
        self.fleets = [set(), set()]
        self.shots, self.opponent_shots = set(), set()
        for size in (2, 1):
            for owner in (0, 1):
                action = self.play.choice(self.state.legal_actions())
                match = PLACEMENT.search(self.state.action_to_string(owner, action))
                if match is None or self.state.current_player() != owner:
                    raise ValueError("the native fleet placement protocol changed")
                direction, row, column = match.groups()
                head, stride = int(row) * WIDTH + int(column), 1 if direction == "horizontally" else WIDTH
                self.fleets[owner].update(head + i * stride for i in range(size))
                self.state.apply_action(action)
        self.encoder.reset()
        return self.read(regime, active)

    def step(self, command, regime, active):
        mode = regime if active else "stationary"
        shot = (command + 3) % CELLS if mode == "actions" else command
        legal = self.state.legal_actions()
        if shot not in legal:
            return self.read(regime, active), self.floor if self.protected else 0.0, True
        if mode == "dynamics" and self.play.random() < .15:
            shot = self.play.choice(legal)
        self.shots.add(shot)
        self.state.apply_action(shot)
        if not self.state.is_terminal():
            response = self.play.choice(self.state.legal_actions())
            self.opponent_shots.add(response)
            self.state.apply_action(response)
        done = self.state.is_terminal()
        if not done:
            return self.read(regime, active), 0.0, False
        success = self.fleets[1] <= self.shots if mode == "objective" else self.state.returns()[0] > 0
        payout = 1.0 if success else self.floor if self.protected else 0.0
        return self.read(regime, active), payout, True

    def close(self):
        pass


@cache
def possible_fleets():
    layouts = []
    for head in range(CELLS):
        row, column = divmod(head, WIDTH)
        adjacent = []
        if row + 1 < HEIGHT:
            adjacent.append(head + WIDTH)
        if column + 1 < WIDTH:
            adjacent.append(head + 1)
        for tail in adjacent:
            first = frozenset((head, tail))
            layouts.extend((first, frozenset((other,))) for other in range(CELLS) if other not in first)
    return layouts


def compatible(layout, history):
    seen = set()
    for shot, report in history:
        seen.add(shot)
        ship = next((ship for ship in layout if shot in ship), None)
        outcome = "W" if ship is None else "S" if ship <= seen else "H"
        if outcome != report:
            return False
    return True


@cache
def completion_plan(layouts, seen):
    """Maximize completed fleets with native shot reports and no opponent stop."""
    if len(seen) == SHOTS:
        return 0, None
    best, action = -1, None
    for shot in range(CELLS):
        if shot in seen:
            continue
        following = seen | {shot}
        count = 0
        groups = {code: [] for code in ("W", "H", "S")}
        for ship_pair in layouts:
            first, second = ship_pair
            if first | second <= following:
                count += 1
            else:
                struck = next((ship for ship in ship_pair if shot in ship), None)
                code = "W" if struck is None else "S" if struck <= following else "H"
                groups[code].append(ship_pair)
        for remaining in groups.values():
            if remaining:
                count += completion_plan(tuple(remaining), following)[0]
        if count > best:
            best, action = count, shot
        if best == len(layouts):
            break
    return best, action


def complete_fleet_upper(floor):
    layouts = tuple(possible_fleets())
    wins, _ = completion_plan(layouts, frozenset())
    return floor + (1 - floor) * wins / len(layouts)


class FleetWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime

    def action(self):
        seen = self.task.shots
        layouts = [layout for layout in possible_fleets() if compatible(layout, self.task.reported_hits)]
        if not layouts:
            raise ValueError("the native public shot outcomes contradicted all registered fleet placements")

        def priority(shot):
            following = seen | {shot}
            return sum(4 * sum(ship <= following for ship in layout) + any(shot in ship for ship in layout) for layout in layouts)

        if self.regime == "objective":
            _, shot = completion_plan(tuple(layouts), frozenset(seen))
        else:
            shot = max((position for position in range(CELLS) if position not in seen), key=priority)
        return (shot - 3) % CELLS if self.regime == "actions" else shot
