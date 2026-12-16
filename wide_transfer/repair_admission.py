"""Reserve an independent audit while charging a protected repair as it runs."""

from dataclasses import asdict

from wide_transfer.conditional_repair import RESERVE, select as conditional_selection
from wide_transfer.local_repeat_repair import ARMS as RECOURSE_ARMS, EXTRA_EPISODES as RECOURSE_EPISODES
from wide_transfer.local_repeat_repair import screen_recourse, select as select_recourse
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS, EXTRA_EPISODES, collect as screen_substitute, select
from wide_transfer.recourse_substitute_guard import qualify
from wide_transfer.relevant_challenge import EXTRA_EPISODES as CHALLENGE_EPISODES, collect
from wide_transfer.repair_challenge_validation import VALIDATION_EPISODES
from wide_transfer.triggered_audit_transfer import CLOCK


ARMS = ('fixed_reserve', 'metered_reserve')
FULL_RESERVE = CLOCK[1] + CHALLENGE_EPISODES + RECOURSE_EPISODES + EXTRA_EPISODES + VALIDATION_EPISODES + RESERVE
MINIMUM_RESERVE = CLOCK[1] + 1
FIT_STAGES = ('selection', 'challenge', 'recourse', 'substitute')


class FitDeadline(Exception):
    """There is insufficient budget for another complete protected fit episode."""


class RepairWindow:
    def __init__(self, world, cap):
        self.world = world
        self.environment, self.interface = world.environment, world.interface
        self.cap = cap
        self.reserve(CLOCK[1])

    @property
    def spent(self):
        return self.world.spent

    def reserve(self, episodes):
        self.audit_episodes = episodes
        self.deadline = TOTAL - self.cap * episodes

    def reset(self):
        if self.spent + self.cap > self.deadline:
            raise FitDeadline
        return self.world.reset()

    def step(self, action):
        return self.world.step(action)

    def truncate(self):
        self.world.truncate()


def attempt(world, augmented, reference, evidence, previous, single, seed, floor, score, arm):
    """Run the original repair stages and meter complete episodes before the audit."""
    cap = world.interface.horizon + 1
    start = world.spent
    threshold = dict(zip(ARMS, (FULL_RESERVE, MINIMUM_RESERVE), strict=True))[arm] * cap
    if start + threshold > TOTAL:
        return None, None, None, None, dict(start=start, finish=start, status='admission_refused')
    meter = RepairWindow(world, cap)
    stage = 'selection'
    try:
        primary, selection, context = conditional_selection(meter, reference, evidence, previous, single, seed,
                                                            floor, score, True)
        meter.reserve(CLOCK[1] - selection['episodes'])
        stage = 'challenge'
        screen_start = meter.spent
        screen = collect(meter, reference, primary, evidence, seed, floor, score)
        screen['interactions'] = meter.spent - screen_start
        stage = 'recourse'
        recovery = screen_recourse(meter, reference, screen, floor, score)
        prior = select_recourse(screen, recovery, RECOURSE_ARMS[1], floor)
        stage = 'substitute'
        substitution = screen_substitute(meter, reference, prior, screen['available'], floor, score)
        proposal = select(prior, substitution, SUBSTITUTE_ARMS[1], floor)
    except FitDeadline:
        if arm == ARMS[0]:
            raise ValueError('the full repair reserve failed to cover a registered fitting stage')
        budget = dict(start=start, finish=world.spent, status='fit_exhausted', stage=stage,
                      audit_episodes=meter.audit_episodes, fit_deadline=meter.deadline)
        return None, None, None, None, budget

    fit_finished = world.spent
    active, anchor, proof, scope = qualify(world, augmented, reference, proposal, meter.audit_episodes,
                                           f'repair:{seed}', floor, score)
    repair = dict(start=start, finish=world.spent, selection=selection, primary=primary, screen=screen,
                  recourse=recovery, substitution=substitution, assay=screen['global_assay'], candidate=proposal,
                  proof=proof, approved=active is not None,
                  scope_audit=asdict(scope) if scope is not None else None, context=context)
    budget = dict(start=start, finish=world.spent, status='complete', fit_finished=fit_finished,
                  audit_episodes=meter.audit_episodes, fit_deadline=meter.deadline)
    return active, anchor, scope, repair, budget
