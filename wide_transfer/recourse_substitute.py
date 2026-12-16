"""Find a substitute using protected trials on actual recourse histories."""

from statistics import mean

from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.local_repeat_repair import RepetitionRecourse, compile_program as compile_previous
from wide_transfer.relative_monitor_transfer import checked_return


ARMS = ('reference_recourse', 'fitted_substitute')
TARGETED_EPISODES = 18
CHALLENGE_ROUNDS = 6
EXTRA_EPISODES = TARGETED_EPISODES + CHALLENGE_ROUNDS
MINIMUM_MATCHES = 3
MINIMUM_GAIN = .02


class SubstituteRecourse(RepetitionRecourse):
    def __init__(self, reference, proposal, restriction, command, stop_unmatched):
        super().__init__(reference, proposal, restriction)
        self.command, self.stop_unmatched = command, stop_unmatched

    def replacement(self, context, remaining):
        reference = super().replacement(context, remaining)
        return self.command if reference is not None and self.command is not None else reference

    def action(self, context, remaining, abort=False):
        if (self.stop_unmatched and context.age == self.last_age
                and super().replacement(context, remaining) is None):
            return self.fallback
        return super().action(context, remaining, abort)

    def matches(self, trial):
        context = self.start(trial.observation)
        for remaining, command, outcome in trial.trace:
            if context.age == self.last_age:
                return super().replacement(context, remaining) is not None
            context = self.advance(context, command, outcome.observation)
        return False


def compile_program(reference, program):
    if program is None or program[1] is None or len(program[1]) == 3:
        return compile_previous(reference, program)
    plan, (*restriction, alternative) = program
    return DeadlineController(SubstituteRecourse(reference, controller(reference, plan), restriction, alternative, False))


def alternatives(program, available):
    if program is None or program[1] is None:
        return ()
    _, last, unverified = program[1]
    return tuple(command for age, command in available if age == last and command not in unverified)[:3]


def best_substitute(branches, floor):
    baseline = branches[0]
    if len(baseline) < MINIMUM_MATCHES:
        return None
    base = mean(baseline)
    supported = {index: mean(values) for index, values in enumerate(branches[1:])
                 if len(values) >= MINIMUM_MATCHES and min(values) >= floor and mean(values) - base > MINIMUM_GAIN}
    return max(supported, key=supported.get, default=None)


def collect(world, reference, program, available, floor, score):
    options = alternatives(program, available)
    if not options:
        return None
    plan, restriction = program
    base = controller(reference, plan)
    candidates = tuple(DeadlineController(SubstituteRecourse(reference, base, restriction, action, True))
                       for action in (None, *options))
    returns = [[] for _ in candidates]
    start = world.spent
    cap = world.interface.horizon + 1
    limit = start + TARGETED_EPISODES * cap
    rejected = 0
    while world.spent + cap <= limit:
        branch = min(range(len(candidates)), key=lambda index: len(returns[index]))
        policy = candidates[branch]
        trial = episode(world, limit, policy)
        value = score(trial)
        if not 0. <= value <= 1.:
            raise ValueError('the targeted substitute left the raw outcome envelope')
        if policy.base.matches(trial):
            returns[branch].append(value)
        else:
            rejected += 1
    tested = best_substitute(returns, floor)
    challenged, charged = [], world.spent - start
    if tested is not None:
        alternative = compile_program(reference, (plan, (*restriction, options[tested])))
        world.environment.set_challenge(True)
        try:
            challenged = [checked_return(world, alternative, floor, score, True)[1] for _ in range(CHALLENGE_ROUNDS)]
        finally:
            world.environment.set_challenge(False)
    return dict(commands=options, returns=returns, rejected=rejected, selected=tested,
                challenged=challenged, targeted_interactions=charged, interactions=world.spent - start)


def select(program, evidence, arm, floor):
    if arm not in ARMS:
        raise ValueError('the experiment requires a registered substitute rule')
    if (arm == ARMS[1] and evidence is not None and evidence['selected'] is not None
            and min(evidence['challenged']) >= floor):
        plan, restriction = program
        return plan, (*restriction, evidence['commands'][evidence['selected']])
    return program
