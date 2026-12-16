"""Use partial role evidence and directed probes within the protected graph service."""

from unittest.mock import patch

from wide_transfer import public_graph_transfer as existing
from wide_transfer import public_partial_roles as partial
from wide_transfer import public_role_interventions as interventions


composition, discovery = existing.composition, existing.discovery


class Learner(existing.Learner):
    def discover(self, trials, reference, commands, idle, seed, archive):
        exploration = discovery.base.exploration
        actor = exploration.Nonrepeating(commands, fallback=reference.fallback, seed=f'{seed}:graph-source')
        first = existing.ARCHIVE_SOURCE if archive else composition.SOURCE
        source = interventions.histories(trials, actor, first, 'graph_source')
        info = dict(graph=False, graph_archive='unresolved' if archive else None, graph_tested=0,
                    graph_frame=False, graph_path=False, graph_targeted=False)
        if archive and len(source) == first and existing.complete_history([path for path, _ in source], archive):
            rules, tested, positives = composition.select(trials, reference, existing.archived_bank(archive, commands))
            info.update(graph_tested=tested, graph_positive=positives, graph_archive='rebound' if rules else 'unresolved')
            if rules:
                return rules, info

        remaining = composition.SOURCE - len(source)
        if not trials.clean or trials.available() < remaining + composition.RESPONSE + composition.CONFIRMATIONS + 1:
            return (), info
        if remaining:
            source += interventions.histories(trials, actor, remaining, 'graph_source')
        model = partial.fit(tuple(path for path, _ in source)) if len(source) == composition.SOURCE else ()
        if not model:
            return (), info
        responses, evidence = interventions.sample(trials, reference, model, commands, idle, seed, directed=True,
                                                   uniform_seed=f'{seed}:graph-intervention')
        info.update(graph_frame=True, graph_path=evidence['path'], graph_targeted=evidence['targeted'])
        if not responses:
            return (), info
        bank, evidence = partial.nominate(source, responses, commands, idle, f'{seed}:graph-bank', model=model,
                                          recover_single=True)
        rules, tested, positives = composition.select(trials, reference, bank)
        info.update(evidence, graph_tested=info['graph_tested'] + tested,
                    graph_positive=info.get('graph_positive', 0) + positives)
        return rules, info


def run(world, reference, seed, floor, score, *, archive, renew):
    def build(*args, **kwargs):
        return Learner(*args, graph_reuse=archive, graph_renewal=renew, **kwargs)

    renewal = existing.GraphRenewal if renew else existing.PREVIOUS_RENEWAL
    with patch.multiple(existing.previous, Learner=build, restore=existing.restore, CountRenewal=renewal):
        return existing.previous.run(world, reference, seed, floor, score, archive=True, renew=True)
