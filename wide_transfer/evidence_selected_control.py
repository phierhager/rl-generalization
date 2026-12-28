"""Discover and test executable decision models from authenticated public histories."""

from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from wide_transfer import calendar_relabeling_study as terminal
from wide_transfer import conditional_report_repair as reports
from wide_transfer import history_conditioned_control as motion
from wide_transfer import terminal_archive_rebinding as archive
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


PROBE_RESETS, SOURCE_RESETS = 12, 48
REPORT_ALPHABET = 32
FINALISTS, SELECTION_RESETS = 3, 8
base = terminal.base


def restore(reference, horizon, rules, *, evidence=False):
    tag = rules[0][0][0]
    if tag == motion.TAG:
        return base.DeadlineController(motion.Policy(reference, rules[0][0][2], evidence))
    if tag in (base.TAG, terminal.calendar.TAG, terminal.calendar.earlier.TAG, terminal.quotient.TAG):
        return terminal.restore(reference, horizon, rules, evidence=evidence)
    return reports.producer.control(reference, horizon, rules, evidence=evidence)


def proposal(rules):
    return ((0., rules[0][0][0], rules),) if rules else ()


def motion_rules(specification, mode):
    return (((motion.TAG, mode, specification), ()),)


def words_and_commands(trial, include_terminal=False):
    observed = (step for step in trial.trace if include_terminal or not step[2].done)
    words, commands = [trial.observation[0]], []
    for _, command, outcome in observed:
        words.append(outcome.observation[0])
        commands.append(command)
    return tuple(words), tuple(commands)


class Trials:
    def __init__(self, world, capability, deadline, floor, score):
        self.world, self.floor, self.score = world, floor, score
        self.deadline, self.span = deadline, world.interface.horizon + 1
        self.mode = capability.catalogue.ordinary
        self.reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        self.receipts, self.clean, self.start = [], True, world.spent

    def available(self):
        return max(0, (self.deadline - self.world.spent) // self.span)

    def sample(self, actor, stage):
        if not self.clean or not self.available():
            return None
        trial, payoff, charge, verified = authenticated_reset(self.world, self.reader, actor, self.mode,
                                                              self.floor, self.score)
        self.receipts.append((stage, payoff, charge, verified))
        self.clean = bool(verified and payoff >= self.floor)
        return (trial, payoff) if self.clean else None

    def gather(self, actor, count, stage):
        result = []
        for _ in range(count):
            sample = self.sample(actor, stage)
            if sample is None:
                break
            result.append(sample)
        return result


def transitions(records):
    result = []
    for trial, _ in records:
        words, commands = words_and_commands(trial, include_terminal=True)
        recorded = zip(words[:-1], commands, words[1:], strict=True)
        result.append(tuple((age, before, action, after) for age, (before, action, after) in enumerate(recorded)))
    return tuple(result)


def fit_motion(records, commands):
    paths = [words_and_commands(trial) for trial, _ in records]
    if len(paths) < 9 or len({len(words) for words, _ in paths}) != 1:
        return (), dict(model='incomplete_motion')
    words, actions = zip(*paths, strict=True)
    if any(type(word) is not int for episode in words for word in episode):
        return (), dict(model='unsupported_motion_reading')
    return motion.fit_dynamics(np.asarray(words), np.asarray(actions), commands)


def take_motion(trials, reference, model, seed, use_censored):
    dynamics, target, axes = model
    random = Random(f'{seed}:motion-candidates')
    candidates = list(motion.directed_candidates(dynamics, target, axes))
    scan = min(len(candidates), (trials.available() - 3 * FINALISTS - SELECTION_RESETS) // 2)
    if scan < FINALISTS:
        return (), dict(status='search_budget', screened=0)
    options = [motion_rules(candidates[index], 'directed') for index in sorted(random.sample(range(len(candidates)), scan))]
    actors = [restore(reference, trials.span - 1, rules, evidence=True) for rules in options]
    assignment = []

    def screen(indices, repeats, stage):
        samples = {index: [] for index in indices}
        schedule = indices * repeats
        random.shuffle(schedule)
        for index in schedule:
            item = trials.sample(actors[index], stage)
            if item is None:
                return []
            trial, payoff = item
            samples[index].append(payoff)
            if stage != 'motion_holdout':
                words, _ = words_and_commands(trial)
                assignment.append((words, payoff - trials.floor))
        return sorted(indices, key=lambda index: (-mean(samples[index]), index))

    finalists = screen(list(range(scan)), 2, 'motion_screen')[:FINALISTS]
    base_order = screen(finalists, 3, 'motion_refine') if finalists else []
    if not base_order:
        return (), dict(status='invalid_motion_queries', screened=scan)
    selected = base_order[0]
    check, proof = [selected], dict(model='directed')
    if use_censored:
        payoff, proof = motion.fit_payoff(dynamics, target, assignment, censored=True)
        if payoff:
            options.append(motion_rules((dynamics, target, None, None, payoff), 'censored_payoff'))
            actors.append(restore(reference, trials.span - 1, options[-1], evidence=True))
            check.append(len(options) - 1)
    order = screen(check, SELECTION_RESETS // len(check), 'motion_holdout')
    choice = options[order[0]] if order else ()
    return choice, dict(status='screened', screened=scan, payoff=proof, selected=choice[0][0][1] if choice else None)


def take_terminal(trials, reference, model, kind, source, seed):
    count, decode = terminal.endpoint(kind, model)
    last = (trial.trace[-1][2].observation[0] for trial, _ in source)
    for word, (_, payoff) in zip(last, source, strict=True):
        if payoff > trials.floor and (goal := decode(word)) is not None:
            return terminal.goal_program(kind, model, goal), dict(goal=goal, searches=())
    random = Random(f'{seed}:new-endpoint')
    search = random.sample(range(count), min(count, terminal.calendar.earlier.method.SEARCH_LIMIT))
    proof = []
    for target in search:
        actor = terminal.restore(reference, trials.span - 1, terminal.goal_program(kind, model, target), evidence=True)
        checked = trials.sample(actor, 'terminal_goal')
        if checked is None:
            break
        trial, payoff = checked
        reached = decode(trial.trace[-1][2].observation[0]) if len(trial.trace) >= trials.span - 2 else None
        proof.append((target, reached, payoff))
        if reached is not None and payoff > trials.floor:
            return terminal.goal_program(kind, model, reached), dict(goal=reached, searches=tuple(proof))
    return (), dict(goal=None, searches=tuple(proof))


def fallback_graph(mono, reference, floor):
    if not any(payoff > floor for _, payoff in mono):
        return ()
    logs = [(*words_and_commands(trial, include_terminal=True), payoff - floor) for trial, payoff in mono]
    if any(type(word) is not int for words, _, _ in logs for word in words):
        return ()
    edges, reward = base.planning.fit(logs, reference.fallback)
    table = base.planning.plan(edges, reward, 12)
    return proposal((((base.TAG, base.LONG, table), ()),)) if table else ()


class Learner:
    def __init__(self, warm, *, use_censored):
        self.warm, self.use_censored = warm, use_censored
        self.previous = None
        self.report = reports.Repair(reports.REBIND if warm else reports.COLD)

    def admitted(self, candidate, proof, ordinary, floor):
        self.previous = candidate[2]
        self.report.admitted(candidate, proof, ordinary, floor)

    def fit_reports(self, trials, reference, capability, seed):
        options, status, proof = self.report.fit(trials.world, reference, capability, trials.deadline, seed,
                                                 trials.floor, trials.score)
        trials.receipts.extend((*proof['checks'], *proof['searches'], *proof['source']))
        trials.clean = status == 'complete'
        return options, dict(route='report', details=proof)

    def cold(self, trials, reference, capability, seed):
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        if len(commands) < 2:
            return (), dict(route='no_command_choice')
        independent = base.DeadlineController(base.exploration.Nonrepeating(commands, reference.fallback, f'{seed}:scout'))
        mono = trials.gather(independent, PROBE_RESETS, 'neutral_preview')
        if len(mono) != PROBE_RESETS or not all(trial.trace for trial, _ in mono):
            return (), dict(route='incomplete_preview')
        alphabet = {word for trial, _ in mono for word in words_and_commands(trial)[0]}
        if len(alphabet) <= REPORT_ALPHABET:
            options, report = self.fit_reports(trials, reference, capability, seed)
            if options or not trials.clean:
                return options, report
            mono.extend(trials.gather(independent, SOURCE_RESETS - len(mono), 'terminal_source'))
            graph = fallback_graph(mono, reference, trials.floor)
            return graph, dict(report, route=base.TAG if graph else 'unidentified')

        pilot = transitions(mono)
        idle = capability.substitute
        preview, initial = terminal.calendar.calendar.fit(pilot, commands, idle, quota=PROBE_RESETS)
        if not preview and trials.available() >= SOURCE_RESETS + SELECTION_RESETS + 3 * FINALISTS + 2 * FINALISTS:
            burst = base.DeadlineController(motion.Burst(commands, f'{seed}:bursts', reference.fallback))
            sustained = trials.gather(burst, PROBE_RESETS, 'motion_preview')
            motion_model, initial = fit_motion(sustained, commands)
            if motion_model:
                sustained.extend(trials.gather(burst, SOURCE_RESETS - len(sustained), 'motion_source'))
                motion_model, proof = fit_motion(sustained, commands)
                if motion_model and trials.clean:
                    rules, fit = take_motion(trials, reference, motion_model, seed, self.use_censored)
                    return proposal(rules), dict(route='motion', evidence=proof, decision=fit)
        mono.extend(trials.gather(independent, SOURCE_RESETS - len(mono), 'terminal_source'))
        if len(mono) != SOURCE_RESETS:
            graph = fallback_graph(mono, reference, trials.floor)
            return graph, dict(route=base.TAG if graph else 'incomplete_terminal', preview=initial)
        current = transitions(mono)
        factories = ((terminal.calendar.LEGACY, terminal.calendar.earlier.method.fit),
                     (terminal.calendar.FULL, terminal.calendar.calendar.fit), (terminal.quotient.TAG, terminal.quotient.fit))
        for kind, fit in factories:
            model, evidence = fit(current, commands, idle)
            if model:
                rules, proof = take_terminal(trials, reference, model, kind, mono, seed)
                return proposal(rules), dict(route=kind, evidence=evidence, decision=proof)
        graph = fallback_graph(mono, reference, trials.floor)
        return graph, dict(route=base.TAG if graph else 'unidentified', evidence=evidence, preview=initial)

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        trials = Trials(world, capability, deadline, floor, score)
        options, proof = (), {}
        with patch.object(world, 'discovery_scope', True):
            if self.warm and self.report.previous is not None:
                options, proof = self.fit_reports(trials, reference, capability, seed)
            if self.warm and self.previous and archive.binding(self.previous) is not None:
                options, status, check = archive.reopen(world, reference, capability, deadline, seed, floor, score, self.previous)
                trials.receipts.extend((*check['source'], *(row[:4] for row in check['searches'])))
                trials.clean = status == 'complete'
                proof['archive'] = dict(status=check['revalidation'], used=check['reused'])
            if not options and trials.clean and proof.get('route') != 'report':
                options, cold = self.cold(trials, reference, capability, seed)
                proof.update(cold)
        actual = world.spent - trials.start
        if actual != sum(row[2] for row in trials.receipts) or world.spent > deadline:
            raise ValueError('charge every authenticated discovery reset to its attempt')
        proof.update(start=trials.start, fit_charge=actual, source=tuple(trials.receipts))
        return options if trials.clean else (), 'complete' if trials.clean else 'mode_mismatch', proof
