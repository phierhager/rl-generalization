"""Compare shared event framing with marginal or composed decision memory."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import checked_frame_memory as memory
from wide_transfer import live_event_order_external as design
from wide_transfer import protected_event_order_queries as ordered


INCUMBENT, MARGINAL, COMPOSED = ARMS = ordered.ADAPTIVE, 'framed_marginal_memory', 'framed_composed_memory'
NAMESPACE = 'disclosed-protected-framed-memory'
ENGINEERING, DRAWS = 2297099, tuple(range(2297100, 2297132))
SCOUT, QUERIES = ordered.SCOUT, ordered.QUERIES
original, live, protected = ordered.original, ordered.live, ordered.protected


def acquire(trials, capability, seed, arm):
    reference = design.reference(trials.world)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    repeat = live.live.DeadlineController(live.binding.exploration.Repeated(commands, reference.fallback, f'{seed}:fit-policy'))
    initial = tuple(live.live.histories(trials.gather(repeat, SCOUT, 'shared_event_order_scout')))
    if len(initial) != SCOUT:
        raise ValueError('both memory treatments require the same complete protected scout')
    frame = memory.infer(initial)
    if arm != INCUMBENT and frame is not None:
        base = reference.representation.start(initial[0][0][0])
        original_command = reference.action(base, trials.span - 1)
        programs = memory.bank(frame, commands, original_command, arm == COMPOSED, seed)
        if programs:
            search = memory.Search(frame, programs, trials.floor)
            for history in initial:
                search.observe(history)
            followup, actions = [], []
            for _ in range(QUERIES):
                chosen = search.query()
                actor = live.live.DeadlineController(memory.Controller(reference, frame, chosen))
                result = trials.sample(actor, 'protected_framed_memory_query')
                if result is None:
                    raise ValueError('each memory query needs an authenticated protected receipt')
                history, = live.live.histories((result,))
                followup.append(history)
                actions.append((chosen.mode, chosen.rule))
                search.observe(history, chosen)
            proposal = search.nominate(trials.floor)
            actor = (live.live.DeadlineController(memory.Controller(reference, frame, proposal))
                     if proposal else None)
            return (initial, tuple(followup), commands, reference, trials.span - 1, actor, tuple(actions),
                    'consuming' if frame.consuming else 'joint_slots', proposal.mode if proposal else '')
    structure = ordered.event.infer(initial)
    exercise = structure is not None and len(structure.labels) <= len(commands)
    versions = ordered.MeasuredBindings(structure, commands, seed) if exercise else None
    if versions is not None:
        for history in initial:
            versions.update(history, trials.floor)
    followup, actions = [], []
    for index in range(QUERIES):
        binding = versions.choose(index, ordered.ADAPTIVE) if versions is not None else None
        actor = repeat if binding is None else live.live.DeadlineController(ordered.event.OrderedPolicy(structure, binding, reference))
        result = trials.sample(actor, 'protected_event_order_query')
        if result is None:
            raise ValueError('each incumbent query needs an authenticated protected receipt')
        history, = live.live.histories((result,))
        followup.append(history)
        actions.append(binding)
        if versions is not None:
            versions.update(history, trials.floor)
    binding = versions.selection() if versions is not None else None
    actor = live.live.DeadlineController(ordered.event.OrderedPolicy(structure, binding, reference)) if binding else None
    return (initial, tuple(followup), commands, reference, trials.span - 1, actor, tuple(actions),
            'order' if versions is not None else 'repeated', 'order' if binding else '')


def compare(identity):
    family, law, draw = identity
    seed = f'{NAMESPACE}:{family}:{draw}'
    common = dict(family=family, law=law, draw=draw)
    if not original.verify_scope(design, family, law, f'{seed}:scope'):
        return [dict(common, arm=arm, refused=True, fit_charge=0, screen_charge=0, assessment_charge=0) for arm in ARMS]
    floor = design.FAMILIES[family].baseline
    width = design.ceiling(family, law) - floor
    rows = []
    for arm in ARMS:
        fit, fit_charge = protected(design, family, law, f'{seed}:fit', SCOUT + QUERIES,
                                    lambda trials, capability: acquire(trials, capability, seed, arm))
        initial, later, commands, reference, horizon, proposal, queries, structure, mode = fit
        candidates, _ = original.propose(initial + later, commands, reference, horizon, floor, seed)
        if proposal:
            candidates = {name: actor for name, actor in candidates.items() if not name.startswith('group_')}
            candidates['group_memory'] = proposal
        selected, accepted, _, screen_charge, screen_losses = original.screen(
            design, family, law, seed, original.GROUPED, candidates, floor)
        actor = candidates[selected] if accepted else live.live.DeadlineController(reference)

        def assess(trials, _capability):
            return tuple(raw for _, raw in trials.gather(actor, original.ASSESS, 'independent_frame_memory_assessment'))

        paid, assessed = protected(design, family, law, f'{seed}:assessment', original.ASSESS, assess)
        if len(paid) != original.ASSESS:
            raise ValueError('require the independent outcome of every assessment reset')
        raw_losses = sum(raw < floor for _, _, raw in initial + later) + screen_losses + sum(raw < floor for raw in paid)
        rows.append(dict(common, arm=arm, refused=False, structure=structure, mode=mode,
                         fitted=bool(proposal), selected=selected, accepted=accepted,
                         initial_sha256=original.encoding(initial), followup_sha256=original.encoding(later),
                         query_sha256=original.encoding(queries), assessment_sha256=original.encoding(paid),
                         queries=sum(query is not None for query in queries), distinct_queries=len(set(queries) - {None}),
                         followup_positive=sum(raw > floor for _, _, raw in later), fit_charge=fit_charge,
                         screen_charge=screen_charge, assessment_charge=assessed, raw_losses=raw_losses,
                         gain=(mean(paid)-floor)/width))
    return rows


def roster(draw, draws=1):
    for family in design.FAMILIES:
        for law in design.regimes(family):
            for identity in range(draw, draw + draws):
                yield family, law, identity


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draw', type=int, default=ENGINEERING)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    options = cli.parse_args()
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        write_csv(options.output, [row for group in pool.map(compare, roster(options.draw)) for row in group])
