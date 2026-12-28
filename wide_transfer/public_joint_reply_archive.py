"""Revalidate reply timing and bind an archived decision rule to current labels."""

from dataclasses import dataclass, replace
from itertools import permutations, product
from random import Random
from statistics import mean

import numpy as np

from wide_transfer import public_joint_reply_commitments as decisions
from wide_transfer import public_joint_reply_development as replies


REFERENCE_RESETS, OMISSION_REPEATS = 8, 2
QUERY_LIMIT, SCREEN, RETAINED = 36, 4, .80


@dataclass(frozen=True)
class Archive:
    frame: replies.Frame
    model: tuple
    commands: tuple
    table: tuple
    gain: float


def validate_frame(trials, reference, commands, archive, seed):
    passive = replies.gather(trials, reference, REFERENCE_RESETS, 'archive_reply_clock')
    if passive is None:
        return None
    words, _ = passive
    period = archive.period
    if any(replies.period_of_anchor(part) != period for part in np.array_split(words, 2)):
        return None
    cycles = replies.blocks(words, period)
    observed = tuple(tuple(map(int, np.unique(cycles[..., phase]))) for phase in range(period))
    frame = replace(archive, observed=observed)
    if len(observed[frame.request]) != len(archive.replies):
        return None
    order = list(range(len(frame.replies))) * OMISSION_REPEATS
    Random(f'{seed}:reply-omission').shuffle(order)
    for omitted in order:
        target = replace(frame, replies=tuple(role for index, role in enumerate(frame.replies) if index != omitted))
        actor = replies.TimedProbe(reference, commands, seed, target)
        batch = replies.gather(trials, actor, 1, 'archive_reply_omission')
        if batch is None:
            return None
        responses = replies.novel(replies.blocks(batch[0], period), observed)
        for index, role in enumerate(frame.replies):
            if not np.all(responses[..., list(role.phases)].sum(axis=-1) == int(index != omitted)):
                return None
    return frame


def book_maps(old, current, *, rearrange=False):
    old_rows = {word: index for index, word in enumerate(old)}
    relabelings = tuple(permutations(replies.ALPHABET))
    positions = tuple(range(len(current[0])))
    orders = tuple(permutations(positions)) if rearrange else (positions,)
    maps = set()
    for order, labels in product(orders, product(relabelings, repeat=len(positions))):
        transformed = [tuple(mapping[word[index]] for mapping, index in zip(labels, order, strict=True))
                       for word in current]
        if old_rows.keys() == set(transformed):
            maps.add(tuple(old_rows[word] for word in transformed))
    return tuple(sorted(maps))


def candidates(archive, frame, model, *, broaden=False):
    old_alphabet, old_book = archive.model
    new_alphabet, new_book = model
    width = len(frame.replies)
    original = np.asarray(archive.table)
    same_chart = old_alphabet == new_alphabet and old_book == new_book
    label_maps = ((tuple(range(len(old_book))),) if same_chart else
                  book_maps(old_book, new_book, rearrange=broaden and old_alphabet == new_alphabet))
    action_maps = tuple(permutations(range(len(archive.commands)))) if same_chart else (tuple(range(len(archive.commands))),)
    options = []
    for requests, words, actions in product(permutations(range(width)), label_maps, action_maps):
        options.append(np.asarray(actions)[original[np.ix_(requests, words)]])
    return np.unique(np.asarray(options, dtype=np.int8), axis=0) if options else np.empty((0, width, len(new_book)))


def recheck_book(trials, reference, commands, seed, frame, quick):
    actor = replies.TimedProbe(reference, commands, seed, frame)
    if not quick:
        history = replies.gather(trials, actor, replies.FIT_RESETS + replies.CHECK_RESETS, 'archive_joint_replies')
        return replies.fit_book(replies.read_frame(history[0], frame)) if history is not None else None
    training = []
    for _ in range(replies.FIT_RESETS):
        history = replies.gather(trials, actor, 1, 'archive_decoder_discovery')
        current = replies.read_frame(history[0], frame) if history is not None else None
        if current is None:
            return None
        training.append(current[0])
        model = replies.nominate_book(np.asarray(training))
        if model:
            history = replies.gather(trials, actor, replies.CHECK_RESETS, 'archive_independent_decoder_check')
            held = replies.read_frame(history[0], frame) if history is not None else None
            return model if replies.verified_book(model, held) else None
    return None


def preserved(world, reference, capability, cutoff, seed, archive, *, backoff=False, quick=False):
    trials = replies.evidence.Trials(world, capability, cutoff, world.baseline, lambda _: world.raw)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    status = 'incompatible_archive'
    frame, model, chosen = None, None, None
    search, expanded, receipts, hypotheses = {}, {}, [], 0
    if archive.commands == commands and archive.gain > 0.:
        frame = validate_frame(trials, reference, commands, archive.frame, seed)
        status = 'unresolved_archive_clock'
    if frame:
        model = recheck_book(trials, reference, commands, seed, frame, quick)
        status = 'unresolved_archive_decoder'
    if model:
        bank = candidates(archive, frame, model, broaden=backoff)
        hypotheses = len(bank)
        status = 'unresolved_archive_goal'
        if hypotheses:
            limit = cutoff - SCREEN * trials.span
            chosen, search = decisions.fit(world, reference, capability, frame, model, limit, seed, adaptive=True,
                                            hypotheses=bank, max_queries=QUERY_LIMIT, records=receipts if backoff else None)
    if chosen is not None:
        choose = lambda request, word, _: chosen[request, word]
        actor = replies.DeadlineController(decisions.Claims(reference, commands, frame, model, choose))
        observations = trials.gather(actor, SCREEN, 'archive_retained_return')
        if len(observations) == SCREEN and mean(raw for _, raw in observations) - trials.floor >= RETAINED * archive.gain:
            status = 'ready'
        else:
            status, chosen = 'archive_gain_unresolved', None
    if (chosen is None and model and backoff and trials.clean and search.get('status') != 'unverified_protected_evidence'):
        chosen, expanded = decisions.fit(world, reference, capability, frame, model, cutoff, f'{seed}:expanded',
                                          adaptive=True, inherited=receipts, prefer_displacement=True)
        status = expanded['status']
    charged = world.spent - trials.start
    extra = search.get('interactions', 0) + expanded.get('interactions', 0)
    if charged != sum(receipt[2] for receipt in trials.receipts) + extra:
        raise ValueError('archive checks and decision comparisons must include all protected interactions')
    if not trials.clean or any(proof.get('status') == 'unverified_protected_evidence' for proof in (search, expanded)):
        status, chosen = 'unverified_protected_evidence', None
    return frame, model, chosen, dict(expanded or search, status=status, interactions=charged, hypotheses=hypotheses,
                                      archive_queries=search.get('queries'), expanded=bool(expanded))
