"""Keep the supported part of a repair and withhold an unverified repeat."""

from dataclasses import dataclass
from statistics import mean

from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.relative_monitor_transfer import checked_return
from wide_transfer.relevant_challenge import ARMS as CHALLENGE_ARMS, decide, repeated_commands
from wide_transfer.repair_challenge_validation import ASSAY_ALPHA
from wide_transfer.repair_stress import CHALLENGE_ROUNDS, ORDINARY_ROUNDS


ARMS = ('whole_rejection', 'local_recourse')
EXTRA_EPISODES = ORDINARY_ROUNDS + CHALLENGE_ROUNDS
MINIMUM_LIFT = .02


@dataclass(frozen=True)
class Context:
    proposal: object
    reference: object
    age: int
    first: int | None


class RepetitionRecourse:
    """Use the active reference command if an executed command would be repeated."""

    def __init__(self, reference, proposal, restriction):
        self.reference, self.proposal = reference, proposal
        self.first_age, self.last_age, self.unverified = restriction
        self.fallback, self.guards, self.table, self.representation = reference.fallback, {}, {}, self

    def start(self, observation):
        return Context(self.proposal.representation.start(observation), self.reference.representation.start(observation), 0, None)

    def advance(self, context, action, observation):
        return Context(self.proposal.representation.advance(context.proposal, action, observation),
                       self.reference.representation.advance(context.reference, action, observation),
                       context.age + 1, action if context.age == self.first_age else context.first)

    def replacement(self, context, remaining):
        if context.age != self.last_age or context.first not in self.unverified:
            return None
        proposed = self.proposal.action(context.proposal, remaining)
        if proposed == context.first:
            reference = self.reference.action(context.reference, remaining)
            if reference != proposed:
                return reference
        return None

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        replacement = self.replacement(context, remaining)
        return self.proposal.action(context.proposal, remaining) if replacement is None else replacement


def compile_program(reference, program):
    if program is None:
        return reference
    plan, restriction = program
    proposed = controller(reference, plan)
    return proposed if restriction is None else DeadlineController(RepetitionRecourse(reference, proposed, restriction))


def restriction(metadata, floor):
    """Form the constraints of the best screened plan with unresolved repetitions."""
    primary = decide(metadata, CHALLENGE_ARMS[1], floor)
    if primary is None or primary == decide(metadata, CHALLENGE_ARMS[2], floor):
        return None
    known = {metadata['global_assay']['control'][0][1]}
    secondary = metadata['secondary']
    if secondary is not None and secondary['result']['positive_effect_p'] <= ASSAY_ALPHA:
        known.add(secondary['control'][0][1])
    missing = tuple(action for action in repeated_commands(primary, metadata['available']) if action not in known)
    if not missing:
        return None
    ages = [age for age, _ in metadata['available']]
    return primary, (min(ages), max(ages), missing)


def select(metadata, evidence, arm, floor):
    if arm not in ARMS:
        raise ValueError('the comparison needs a registered recovery rule')
    original = decide(metadata, CHALLENGE_ARMS[2], floor)
    if arm == ARMS[1] and evidence is not None:
        values = evidence['ordinary']
        challenged = evidence['challenge']
        minimum = max(metadata['reference_mean'] + MINIMUM_LIFT,
                      next((item['mean'] for item in metadata['bank'] if item['plan'] == original), floor))
        if min(values) >= floor and len(challenged) == CHALLENGE_ROUNDS and min(challenged) >= floor and mean(values) >= minimum:
            return evidence['program']
    return None if original is None else (original, None)


def screen_recourse(world, reference, metadata, floor, score):
    """Give each arm the same fresh complete rollouts of the restricted candidate."""
    program = restriction(metadata, floor)
    if program is None:
        return None
    start = world.spent
    proposed = compile_program(reference, program)
    ordinary = [checked_return(world, proposed, floor, score, True)[1] for _ in range(ORDINARY_ROUNDS)]
    challenged = []
    if min(ordinary) >= floor and mean(ordinary) >= metadata['reference_mean'] + MINIMUM_LIFT:
        world.environment.set_challenge(True)
        try:
            challenged = [checked_return(world, proposed, floor, score, True)[1] for _ in range(CHALLENGE_ROUNDS)]
        finally:
            world.environment.set_challenge(False)
    return dict(program=program, ordinary=ordinary, challenge=challenged, interactions=world.spent - start)
