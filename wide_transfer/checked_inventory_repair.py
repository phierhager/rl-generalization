"""Check old inventory motion laws under fresh readouts and command meanings."""

from itertools import permutations

from wide_transfer import checked_inventory_effects as motion
from wide_transfer import checked_inventory_readout as readout


def shape(layout):
    return layout.radix, layout.axes, layout.budget, layout.phases


def release_archive(old, layout, histories, commands, anchor):
    if layout is None or old.commands != tuple(action for action in commands if action != anchor):
        return None
    if shape(old.layout) != shape(layout):
        return None
    half = len(histories)//2
    for fold in (histories[:half],histories[half:]):
        evidence = motion.recorded(layout,fold,old.commands)
        supported = 0
        for (profile,phase,index), _, before, after in evidence:
            forecast = old.next_states(profile,phase,old.commands[index],before.stock,before.budget, anchor)
            if not forecast:
                continue
            supported += 1
            if (after.stock,after.budget) not in forecast:
                return None
        if not evidence or supported < .8*len(evidence):
            return None
    return motion.KnownEffects(layout, old.commands, old.specific)


def recognize(history, commands, archive, anchor):
    half = len(history)//2
    options = readout.layouts(history[:half], history[half:], anchor)
    if len(options) != 1:
        return None, False
    chart, = options
    if archive is not None:
        warmed = release_archive(archive, chart, history, commands, anchor)
        if warmed is not None:
            return warmed, True
    model, evidence = motion.identify(chart, history, commands, anchor,complete=False,set_valued=True)
    return model, False


def rebind_model(old, evidence, commands, anchor):
    split = len(evidence)//2
    charts = readout.layouts(evidence[:split], evidence[split:], anchor)
    if len(charts) != 1:
        return None
    layout, = charts
    mappings = []
    for remap in permutations(range(len(old.commands))):
        inverse = {previous: current for current,previous in enumerate(remap)}
        physics = {(profile,phase,inverse[index]):directions
                   for (profile,phase,index),directions in old.specific.items()}
        guessed = motion.KnownEffects(old.layout,old.commands,physics)
        tested = release_archive(guessed, layout, evidence, commands, anchor)
        if tested is not None:
            mappings.append(tested)
    if mappings and all(model.specific == mappings[0].specific for model in mappings[1:]):
        return mappings[0]
    return None
