"""Compare executed commands with their validated, decision-relevant successors."""

from wide_transfer import calendar_relabeling_study as steering


def effect_model(rules):
    header = rules[0][0]
    tag = header[0]
    if tag == steering.quotient.TAG:
        (schedule, public), _ = header[2]
        _, _, _, controls, _ = schedule
        chart = {word: (state, cue) for word, state, cue in public}
        decode = chart.get
    elif tag == steering.calendar.TAG:
        (width, size, _, controls, _), _, _ = header[2]
        decode = packed_state(width, size)
    elif tag == steering.calendar.earlier.TAG:
        (width, _, controls, size, _), _ = header[2]
        decode = packed_state(width, size)
    else:
        return None
    return decode, {cue: (command, transitions) for cue, command, transitions in controls}


def packed_state(width, size):
    return lambda word: divmod(word, width) if type(word) is int and 0 <= word < size*width else None


def check_trial(trial, model):
    decode, directions = model
    word = trial.observation[0]
    tested, conflicts = 0, set()
    for _, command, outcome in trial.trace:
        before = decode(word)
        word = outcome.observation[0]
        after = decode(word)
        if before is None or after is None or before[1] not in directions:
            continue
        produced, successors = directions[before[1]]
        prior = before[0]
        if command == produced and successors[prior] >= 0:
            tested += 1
            if after[0] != successors[prior]:
                conflicts.add(prior)
    return tested, len(conflicts)
