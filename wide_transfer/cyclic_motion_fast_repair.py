"""Reuse an excursion after the checked observation chart has failed."""

from functools import partial

from wide_transfer import cyclic_motion as motion
from wide_transfer import cyclic_motion_service as cycle


RECODE_SOURCE, FIRST_CONTINUATION = 12, 32


class Learner(cycle.Learner):
    def discover(self, trials, reference, commands, idle, seed, archive):
        if (archive and archive[0][0][0] == motion.TAG
                and getattr(self.renewal, 'motion_words_misses', 0) >= 2
                and trials.available() >= RECODE_SOURCE + FIRST_CONTINUATION + 2 * cycle.PAYOFF_RESETS):
            old, _, sign, amplitude, _ = archive[0][0][2]
            records = cycle.sample(trials, reference, commands, seed, RECODE_SOURCE, 'recode_calendar')
            plan = motion.calendar(records, commands)
            if plan and plan.period == motion.Calendar(*old).period:
                controls = tuple(action for action in commands if action != plan.latch)
                response = cycle.sample(trials, reference, controls, seed, FIRST_CONTINUATION, 'recode_motion')
                chart = motion.fit(response, plan)
                first_batch = bool(chart)
                if chart is None and trials.clean and trials.available() >= FIRST_CONTINUATION:
                    response += cycle.sample(trials, reference, controls, seed, FIRST_CONTINUATION, 'recode_motion_extension')
                    chart = motion.fit(response, plan)
                if chart:
                    proposal = cycle.check_goal(trials, reference, plan, chart, sign, amplitude)
                    if proposal:
                        return proposal, dict(graph=False, graph_tree=False, graph_archive='rebound', graph_tested=1,
                                              cycle=True, cycle_archive='retained_excursion', early_cycle=first_batch)
                    options = motion.choose(trials, reference, motion.screening_bank(plan, chart, 'lifted'), seed)
                    return options, dict(graph=False, graph_tree=False, graph_archive='unresolved', graph_tested=1,
                                         cycle=True, cycle_archive=None, early_cycle=first_batch)
        return super().discover(trials, reference, commands, idle, seed, archive)


run = partial(cycle.run, learner=Learner)
