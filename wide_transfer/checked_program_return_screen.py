"""Compare inferred program ranking with fresh protected complete-policy screening."""

from functools import partial
from itertools import permutations, product
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import program_return_direction_development as direction
from wide_transfer import return_probe_structure_portfolio as inherited


gaps, replies = direction.gaps, inherited.replies
prior, live = direction.prior, inherited.live
BASE_COLLECT, BASE_RESTORE = replies.collect, replies.restore
BASE_MAP = inherited.budget.map_trials
TAG = 'checked_context_program'
BASE, RANK, MATCHED, SCREENED = 'prior_service', 'program_rank', 'charge_matched_rank', 'complete_policy_screen'
ARMS = BASE, RANK, MATCHED, SCREENED
REPEATS, SCREEN, CHECK, ARCHIVE = 2, 8, 5, 5
MARGIN, RETAIN = .10, .80
NAMESPACE = 'live-protected-program-return-screen'


def restore(reference, horizon, rules, *, evidence=False):
    (tag, _, details), _ = rules[0]
    if tag == TAG:
        program, conditional, words, offsets = details
        projection = gaps.GapContext(words, offsets)
        return prior.DeadlineController(gaps.GapProgram(program, dict(conditional), reference.fallback, projection))
    return BASE_RESTORE(reference, horizon, rules, evidence=evidence)


def rules_for(policy):
    projection = policy.projection
    specification = (policy.choices, tuple(sorted(policy.conditional.items())),
                     tuple(sorted(projection.components)), projection.gaps)
    return (((TAG, True, specification), ()),)


def fit_programs(trials, reference, programs, seed):
    folds = [], []
    rng = Random(f'{seed}:complete-program-assignment')
    for repeat in range(REPEATS):
        order = list(programs)
        rng.shuffle(order)
        for program in order:
            reset = trials.sample(prior.clock_actor(program, reference), 'complete_program_fit')
            if reset is None:
                return None
            fit, payoff = reset
            folds[repeat % 2].append((program, fit.observation[0], payoff))
    return folds


def pair_screen(trials, reference, rules, seed):
    controllers = [restore(reference, trials.span-1, rule, evidence=True) for rule in rules]
    scores = [[], []]
    rng = Random(f'{seed}:complete-policy-screen')
    for _ in range(SCREEN):
        first = rng.randrange(2)
        for treatment in (first, 1-first):
            reset = trials.sample(controllers[treatment], 'complete_policy_screen')
            if reset is None:
                return None
            scores[treatment].append(reset[1])
    return tuple(map(mean, scores))


def nominate(trials, reference, commands, seed, baseline, arm, counts):
    if baseline is None:
        return ()
    words = tuple(tuple(map(int, row)) for row in baseline[0])
    offsets = gaps.gap_candidates(words)
    if not offsets:
        return ()
    commands = tuple(sorted(set(commands) - set(baseline[1].ravel()) - {reference.fallback}))
    if len(commands) != 3:
        return ()
    banks = tuple(first+last for first, last in product(permutations(commands), repeat=2))
    reserve = live.service.learner.prior.boundary.RANDOM + 12
    needs = len(banks)*REPEATS + CHECK + (2*SCREEN if arm != RANK else 0)
    if trials.available() < needs + reserve:
        counts['budget_declines'] += 1
        return ()
    opened = trials.world.spent
    counts['searches'] += 1
    try:
        folds = fit_programs(trials, reference, banks, seed)
        if folds is None:
            return ()
        basis = direction.features(banks)
        records = folds[0] + folds[1]
        lookup = gaps.validate_gap(folds, offsets)
        mode, _ = direction.structural_check(folds, basis, offsets, lookup)
        if mode == 'unresolved':
            return ()
        pooled, _ = gaps.fit_context(records, lambda _: None)
        incumbent = max(pooled, key=lambda tape: (pooled[tape], tape))
        constant = gaps.GapProgram(incumbent, {}, reference.fallback, gaps.GapContext((), ()))
        candidate = direction.predictor_policy(reference, records, basis, offsets, mode)
        if candidate.choices == incumbent and set(candidate.conditional.values()) <= {incumbent}:
            return ()
        rules = rules_for(constant), rules_for(candidate)
        counts['distinct_pairs'] += 1
        selection = 1
        if arm != RANK:
            scores = pair_screen(trials, reference, rules, seed)
            if scores is None:
                return ()
            counts['completed_screens'] += 1
            if arm == SCREENED and scores[0] > scores[1]:
                counts['changed_choices'] += 1
                selection = 0
        policy = restore(reference, trials.span-1, rules[selection], evidence=True)
        checked = trials.gather(policy, CHECK, 'candidate_program_gain_check')
        if len(checked) != CHECK or mean(value for _, value in checked)-trials.floor < MARGIN*(1-trials.floor):
            return ()
        counts['proposals'] += 1
        return rules[selection]
    finally:
        counts['program_charge'] += trials.world.spent-opened


def discover(trials, reference, capability, seed, *, placebo, counts, arm, counters, screening, program_counts):
    baseline = getattr(trials, 'program_reference', None)
    nomination = nominate(trials, reference, capability.allowed_commands, seed, baseline, screening, program_counts)
    if nomination or not trials.clean:
        return nomination
    return BASE_MAP(trials, reference, capability, seed, placebo=placebo, counts=counts, arm=arm, counters=counters)


def collect(trials, reference, cap, seed, archive, *, use_signal, window_counts, mode, counts, reuse, metrics,
            program_counts):
    original = partial(BASE_COLLECT, use_signal=use_signal, window_counts=window_counts, mode=mode,
                       counts=counts, reuse=reuse, metrics=metrics)
    if archive is not None:
        rules, previous_gain = archive
        if rules[0][0][0] == TAG:
            policy = restore(reference, trials.span-1, rules, evidence=True)
            refreshed = trials.gather(policy, ARCHIVE, 'program_archive_recheck')
            if len(refreshed) == ARCHIVE and mean(value for _, value in refreshed)-trials.floor >= RETAIN*previous_gain:
                program_counts['rechecks'] += 1
                return rules, 'policy_rechecked'
            if not trials.clean:
                return (), 'unverified_program_archive'
            archive = None

    evidence = live.service.cadence.evidence
    gather = evidence.gather

    def capture(source, actor, count, stage):
        result = gather(source, actor, count, stage)
        if source is trials and stage == 'preview_reference' and result is not None:
            trials.program_reference = result
        return result

    with patch.object(evidence, 'gather', capture):
        return original(trials, reference, cap, seed, archive)


def evaluate(design, identity, arm, namespace=NAMESPACE):
    program_counts = dict(searches=0, distinct_pairs=0, completed_screens=0, changed_choices=0,
                          proposals=0, program_charge=0, budget_declines=0, rechecks=0)
    if arm == BASE:
        result = inherited.evaluate(design, identity, inherited.PRIMARY, namespace)
    else:
        policy = live.service.learner.prior
        acquire = partial(collect, program_counts=program_counts)
        probe = partial(discover, screening=arm, program_counts=program_counts)
        with (patch.multiple(replies, collect=acquire, restore=restore),
              patch.object(inherited.budget, 'map_trials', probe),
              patch.object(policy, 'DECLARED_ROUTES', (*policy.DECLARED_ROUTES, TAG))):
            result = inherited.evaluate(design, identity, inherited.PRIMARY, namespace)
    trace, = result['arms'].values()
    if not trace.get('refused'):
        trace['program_return_screen'] = program_counts
    return result


def compare(design, identity, *, namespace=NAMESPACE):
    shared, arms = None, {}
    for arm in ARMS:
        result = evaluate(design, identity, arm, namespace)
        arms[arm], = result.pop('arms').values()
        if shared is not None and shared != result:
            raise ValueError('program ranking and return screening require matched assessment clocks')
        shared = result
    return dict(shared, arms=arms)
