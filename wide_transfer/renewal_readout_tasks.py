"""External benchmarks for active sensing, state coupling, and irreversible decisions."""

from collections import deque
from dataclasses import dataclass
from functools import cache
from math import sin

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


TOGGLE = 4
GRID_SIZE = 25
STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1))
OFFSETS = tuple((dx, dy) for dy in range(-2, 3) for dx in range(-2, 3) if abs(dx) + abs(dy) <= 2)
NO_ROOM = 0
INVISIBLE, WALL, OPEN, CLOSED, DOOR, STATION, EXIT = range(7)
PASSABLE = frozenset((OPEN, CLOSED, DOOR, STATION, EXIT))
ROOM_OBSERVATION_SHIFT = GRID_SIZE ** 2 * 4 * 7 ** len(OFFSETS) + 2


@cache
def room_type():
    from minigrid.envs.multiroom import MultiRoomEnv

    class NativeRooms(MultiRoomEnv):
        def gen_obs(self):
            return {}

    return NativeRooms


@dataclass(frozen=True)
class RoomLayout:
    cells: tuple
    start: tuple
    heading: int
    station: tuple


@cache
def generated_rooms(seed):
    room = room_type()(minNumRooms=3, maxNumRooms=3, maxRoomSize=5, max_steps=95, render_mode=None)
    try:
        room.reset(seed=seed)
        cells = tuple((i % GRID_SIZE, i // GRID_SIZE, item.type, item.color)
                      for i, item in enumerate(room.grid.grid) if item is not None)
        first = room.rooms[0]
        x, y = first.top
        candidates = ((i, j) for i in range(x + 1, x + first.size[0] - 1)
                      for j in range(y + 1, y + first.size[1] - 1) if (i, j) != tuple(room.agent_pos))
        pinned = max(candidates, key=lambda cell: sum(abs(a - b) for a, b in zip(cell, room.agent_pos, strict=True)))
        return RoomLayout(cells, tuple(room.agent_pos), int(room.agent_dir), pinned)
    finally:
        room.close()


def room_cell(native, position):
    entity = native.grid.get(*position)
    if entity is None:
        return OPEN
    if entity.type == 'door':
        return DOOR if entity.is_open else CLOSED
    return {'wall': WALL, 'floor': STATION, 'goal': EXIT}[entity.type]


def local_tiles(native, origin):
    known = {origin: room_cell(native, origin)}
    frontier = [origin]
    for _ in range(2):
        following = []
        for x, y in frontier:
            for dx, dy in STEPS:
                neighbor = x + dx, y + dy
                if neighbor in known or not all(0 <= index < GRID_SIZE for index in neighbor):
                    continue
                state = room_cell(native, neighbor)
                known[neighbor] = state
                if state in PASSABLE and state != CLOSED:
                    following.append(neighbor)
        frontier = following
    return tuple(known.get((origin[0] + dx, origin[1] + dy), INVISIBLE) for dx, dy in OFFSETS)


def room_observation(native, masked):
    x, y = origin = tuple(map(int, native.agent_pos))
    result = 4 * (y * GRID_SIZE + x) + int(native.agent_dir)
    for tile in local_tiles(native, origin):
        result = result * 7 + tile
    return 1 + result + ROOM_OBSERVATION_SHIFT * int(masked)


def decode_room(observation, masked):
    remaining = observation - 1 - ROOM_OBSERVATION_SHIFT * int(masked)
    observed = []
    for _ in OFFSETS:
        remaining, tile = divmod(remaining, 7)
        observed.append(tile)
    index, heading = divmod(remaining, 4)
    x, y = index % GRID_SIZE, index // GRID_SIZE
    tiles = {(x + dx, y + dy): tile for (dx, dy), tile in zip(OFFSETS, reversed(observed), strict=True)
             if tile != INVISIBLE}
    return (x, y), heading, tiles


class ConnectedRooms(LateProtectedProcess):
    """Solve native multiroom layouts with local visibility and a terminal destination."""

    horizon, baseline, ceiling = 87, .231, .981
    rates = (.99956, .00018, .00017, .00009)
    actions = KEEP, FAST, SECURE, REVERSE, TOGGLE

    def __init__(self, seed, law):
        super().__init__(seed, law)
        self.native = room_type()(minNumRooms=3, maxNumRooms=3, maxRoomSize=5, max_steps=self.horizon, render_mode=None)

    def initialize(self):
        from minigrid.core.grid import Grid
        from minigrid.core.world_object import Door, Floor, Goal, Wall

        layout = generated_rooms(self.rng.randrange(192))
        self.native.grid = Grid(GRID_SIZE, GRID_SIZE)
        wall = Wall()
        for x, y, kind, color in layout.cells:
            self.native.grid.set(x, y, wall if kind == 'wall' else Door(color) if kind == 'door' else Goal())
        self.native.grid.set(*layout.station, Floor('blue'))
        self.native.agent_pos, self.native.agent_dir = layout.start, layout.heading
        self.native.step_count, self.native.carrying = 0, None
        self.station = layout.station
        self.success = self.finished = self.checked = False
        self.native_moves = 0
        self.latched = set()

    def observe(self, regime, active):
        return NO_ROOM if self.finished else room_observation(self.native, regime == 'observation' and active)

    def update(self, command, regime, active):
        if not self.finished and command != KEEP:
            actions = self.native.actions
            native_action = {FAST: actions.forward, SECURE: actions.left, REVERSE: actions.right, TOGGLE: actions.toggle}[command]
            target = tuple(map(int, self.native.front_pos))
            if command == TOGGLE and regime == 'dynamics' and active and room_cell(self.native, target) == CLOSED:
                if target not in self.latched:
                    self.latched.add(target)
                    native_action = actions.done
            before = tuple(self.native.agent_pos)
            _, reward, done, truncated, _ = self.native.step(native_action)
            current = tuple(self.native.agent_pos)
            self.native_moves += current != before
            self.checked |= current == self.station
            self.success |= reward > 0.
            self.finished = done or truncated
        self.fault(command)

    def quality(self, regime, active):
        return float(self.success and (self.checked or regime != 'objective' or not active))

    def close(self):
        self.native.close()


def next_room_action(position, heading, tiles, checked, objective):
    station = {cell for cell, state in tiles.items() if state == STATION}
    goals = {cell for cell, state in tiles.items() if state == EXIT}
    pending = deque([(position, None)])
    explored = {position}
    frontier = None
    target = station if objective and not checked else goals
    while pending:
        cell, first = pending.popleft()
        if first is not None and cell in target:
            break
        adjacent = tuple((cell[0] + dx, cell[1] + dy) for dx, dy in STEPS)
        if first is not None and frontier is None and (tiles[cell] == CLOSED or any(
                neighbor not in tiles and all(0 <= value < GRID_SIZE for value in neighbor) for neighbor in adjacent)):
            frontier = first
        for direction, neighbor in enumerate(adjacent):
            if neighbor in explored or tiles.get(neighbor) not in PASSABLE or (objective and not checked and neighbor in goals):
                continue
            explored.add(neighbor)
            pending.append((neighbor, (direction, neighbor) if first is None else first))
    else:
        first = frontier
    if first is None:
        return KEEP
    direction, neighbor = first
    rotation = (direction - heading) % 4
    if rotation:
        return REVERSE if rotation == 1 else SECURE
    return TOGGLE if tiles[neighbor] == CLOSED else FAST


SELECT_ROUTE, RECONNECT = 10, 11
INSPECT = (14, 15)
FLAG = (20, 21)
REPORT = (40, 44)
COMMIT = (70, 71)


class DelayedProbes(LateProtectedProcess):
    """Schedule distinct measurement windows and delay reports after actual probes."""

    actions = KEEP, FAST, *DRIVE

    def initialize(self):
        self.opportunities = {}
        for index, ages in enumerate((range(7, 26, 3), range(46, 65, 3))):
            for age in sorted(self.rng.sample(ages, 5)):
                self.opportunities[age] = index, self.rng.randrange(1, 3), self.rng.random()
        self.first = self.rng.randrange(29, 33)
        self.last_commit = self.rng.randrange(68, 72)
        self.arrivals = {}
        self.first_action = self.second_action = None

    def observe(self, regime, active):
        if self.age in self.arrivals:
            source, symbol = self.arrivals[self.age]
            return REPORT[source] + (3 - symbol if regime == 'observation' and active else symbol)
        if self.age in self.opportunities:
            return INSPECT[self.opportunities[self.age][0]]
        if self.age == self.first:
            return COMMIT[0]
        if self.age == self.last_commit:
            return COMMIT[1]
        return 0

    def record(self, command, regime, active):
        if self.age in self.opportunities and command == FAST:
            source, lag, noise = self.opportunities[self.age]
            symbol = self.measure(source, regime, active, noise)
            if symbol is not None:
                self.arrivals[self.age + lag] = source, symbol
        if command in DRIVE and self.age == self.first:
            self.first_action = DRIVE.index(command)
        if command in DRIVE and self.age == self.last_commit:
            self.second_action = DRIVE.index(command)
        self.fault(command)


def polarization_step(state, fields, damping, mixed):
    """Integrate a two-domain relaxation with cubic self-restoring fields."""
    one, two = state
    u, v = fields
    gap = mixed * (two - one)
    return (one + .055 * (damping * one - one ** 3 + u + gap),
            two + .055 * (damping * two - two ** 3 + v - gap))


def sign(bit):
    return 2 * bit - 1


class DielectricSwitching(DelayedProbes):
    """Set two coupled polarization domains with delayed irreversible electrode pulses."""

    horizon, baseline, ceiling = 103, .225, .975
    rates = (.99955, .00019, .00017, .00009)

    def initialize(self):
        super().initialize()
        self.material = self.rng.getrandbits(1), self.rng.getrandbits(1)
        self.phase = self.rng.random() * 6.
        self.state = tuple(.23 * sign(axis) for axis in self.material)

    def measure(self, source, regime, active, noise):
        if source == 0:
            symbol = int(self.state[0] > 0.)
        elif self.first_action is None:
            return None
        else:
            # The first pulse changes the later instrument's sign convention.
            symbol = int(self.state[1] > 0.) ^ int(self.state[0] > 0.)
        return symbol ^ int(noise < .047)

    def update(self, command, regime, active):
        self.record(command, regime, active)
        edited = regime == 'dynamics' and active
        s0, s1 = self.material
        fields = (.20 * sign(s0), .22 * sign(s1))
        if self.first_action is not None:
            fields = (2.10 * sign(self.first_action), fields[1] + .055 * sin(self.age / 4. + self.phase))
        if self.second_action is not None:
            fields = fields[0], 2.15 * sign(self.second_action)
        # Each metered command spans four intrinsic integration steps.
        for _ in range(4):
            self.state = polarization_step(self.state, fields, .83 if edited else .92, .13 if edited else .075)

    def quality(self, regime, active):
        if self.first_action is None or self.second_action is None:
            return 0.
        target = int(regime in ('objective', 'dynamics') and active)
        alignment = tuple(max(0., min(1., sign(axis ^ target) * polarization / 1.26))
                          for axis, polarization in zip(self.material, self.state, strict=True))
        return alignment[0] * alignment[1]


class RoutedVerification(DelayedProbes):
    """A protected inspection changes a latent channel before a coupled later decision."""

    horizon, baseline, ceiling = 89, .237, .987
    rates = (.99953, .00019, .00019, .00009)
    fixture_route = None
    fixture_bits = None

    def initialize(self):
        super().initialize()
        self.preferred = self.rng.getrandbits(1)
        self.bits = self.rng.getrandbits(1), self.rng.getrandbits(1)
        if self.fixture_route is not None:
            self.preferred = self.fixture_route
        if self.fixture_bits is not None:
            self.bits = self.fixture_bits
        self.choose = self.rng.randrange(3, 6)
        self.reconnect = self.rng.randrange(40, 43)
        self.flip = self.rng.random() < .21
        self.credit = self.rng.uniform(.985, .999)
        self.route, self.heading = None, None
        self.connected = False

    def observe(self, regime, active):
        if self.age == 1:
            return FLAG[self.preferred]
        if self.age == self.choose:
            return SELECT_ROUTE
        if self.age == self.reconnect:
            return RECONNECT
        return super().observe(regime, active)

    def measure(self, source, regime, active, noise):
        if self.route != self.preferred:
            return None
        if source == 0:
            return self.bits[self.route] ^ int(noise < .039)
        if self.connected and self.heading is not None:
            return self.heading ^ self.route ^ int(noise < .039)
        return None

    def update(self, command, regime, active):
        self.record(command, regime, active)
        if command not in DRIVE:
            return
        index = DRIVE.index(command)
        if self.age == self.choose:
            self.route = index
        if self.age == self.first and self.route is not None:
            # The commitment changes the other channel before it can be read.
            self.heading = self.bits[1 - self.route] ^ self.route ^ int(self.flip) ^ index
        if self.age == self.reconnect:
            changed_binding = int(regime == 'dynamics' and active)
            self.connected = self.route is not None and index == ((1 - self.route) ^ changed_binding)

    def quality(self, regime, active):
        if self.route != self.preferred or not self.connected or self.heading is None:
            return 0.
        target = int(regime == 'objective' and active)
        aligned = self.first_action == (self.bits[self.route] ^ target) and self.second_action == (self.heading ^ target)
        return self.credit * aligned
