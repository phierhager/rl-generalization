"""Ask whether longer planning helps convert terminal evidence into feedback."""

from hashlib import sha256
from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import composed_feedback_external_panel as external
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import nonrepeating_transition_credit as exploration
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as entry
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import revisit_reference_study as prior
from wide_transfer import scoped_feedback_external_panel as earlier
from wide_transfer import terminal_evidence_planning as planning
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


SHORT, LONG = 'one_step', 'twelve_step'
ARMS = SHORT, LONG
REFUSAL, TARGET = external.REFUSAL, external.tasks.RAIL
FAMILIES = {**dict.fromkeys(external.FAMILIES,external),earlier.RESERVOIR:earlier}
SHARDS, RESETS = 4,112
DRAWS, ENGINEERING = tuple(range(2009400,2009912)), 2009999
LOCK = ROOT/'wide_transfer/terminal-evidence-planning-lock.json'
SOURCES = ('WIDE_TRANSFER_TERMINAL_EVIDENCE_PLANNING.md', '.github/workflows/wide-transfer-terminal-evidence-planning.yml',
           'wide_transfer/terminal_evidence_planning.py','wide_transfer/terminal_evidence_study.py',
           'wide_transfer/composed-feedback-external-lock.json','wide_transfer/composed-feedback-external-panel-verdict.json',
           'wide_transfer/scoped-feedback-external-lock.json','wide_transfer/readout_decision_selection.py')


def laws(family):
    design = FAMILIES[family]
    return design.regimes(family) if family==REFUSAL else ('stationary',design.NOMINATIONS[family],*scope.ADVERSE)


def episodes(family, law, switch, seed):
    return FAMILIES[family].Episodes(family,law,switch,seed)


def reference(world):
    base = FAMILIES[world.family].reference(world)
    return Reference(base,lambda reading:reading[0] if isinstance(reading,tuple) else reading)


def ceiling(family, law):
    return FAMILIES[family].ceiling(family,law)


SERVICE = SimpleNamespace(Episodes=episodes,reference=reference,ceiling=ceiling)
TAG = 'checked_terminal_transition_plan'


def restore(reference_policy, _horizon, rules, *, evidence=False):
    (tag,_,table),_empty = rules[0]
    if tag!=TAG:
        raise ValueError('the independent audit requires a registered transition controller')
    return DeadlineController(planning.Feedback(reference_policy,table,evidence))


def candidates(world, capability, seed):
    floor, fallback = world.baseline,world.interface.fallback
    commands = tuple(sorted(set(capability.allowed_commands)-{fallback}))
    actor = DeadlineController(exploration.Nonrepeating(commands,fallback,f'{seed}:probes'))
    reader = CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
    evidence,receipts = [],[]
    with patch.object(world,'discovery_scope',True):
        for _ in range(RESETS):
            trial, raw, charge, valid = authenticated_reset(world,reader,actor,capability.catalogue.ordinary,
                                                             floor,lambda _:world.raw)
            receipts.append((raw,charge,valid))
            if not valid or raw<floor:
                break
            tokens = (trial.observation[0],*(outcome.observation[0] for _,_,outcome in trial.trace))
            actions = tuple(command for _,command,_ in trial.trace)
            evidence.append((tokens,actions,(raw-floor)/(1.-floor)))
    if (world.discovery_scope or any(stratum!=0 for stratum in world.discovery_strata)
            or world.spent!=sum(row[1] for row in receipts)):
        raise ValueError('the acquisition must meter every authenticated interaction')
    valid = len(evidence)==RESETS
    positive = sum(gain>0 for _,_,gain in evidence)
    edges,reward = planning.fit(evidence,fallback) if valid and positive else ({},{})
    tables = {arm:planning.plan(edges,reward,horizon) for arm,horizon in zip(ARMS,(1,12),strict=True)}
    digest = sha256(repr((receipts,evidence)).encode()).hexdigest()
    return tables,dict(valid=valid,positive=positive,graph_states=len(edges),evidence_sha256=digest)


def case(identity):
    family,law,draw = identity
    seed = f'disclosed-terminal-evidence-planning:{family}:{draw}'
    world = episodes(family,law,0,f'{seed}:fit')
    header = dict(task=family,family=family,law=law,draw=draw)
    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not scope.available_scope(cap.catalogue):
            return dict(header,arms={arm:dict(refused=True,charged=world.spent) for arm in ARMS})
        options, evidence = candidates(world,cap,seed)
        spent = world.spent
    finally:
        world.close()
    arms = {}
    with patch.object(entry,'restore',restore):
        for arm,table in options.items():
            rules = (((TAG,arm,table),()),) if table else ()
            result = entry.admit_and_assess(SERVICE,family,law,seed,rules,spent)
            audit = result.pop('audit')
            arms[arm] = dict(result,**evidence,status=audit['status'],routes=int(bool(rules)),support=len(table))
    return dict(header,arms=arms)


def signature():
    external.lock()
    earlier.lock()
    return {name:harness.file_hash(ROOT/name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK)!=signature():
        raise ValueError('the prospective terminal-credit planner changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family,law=law,shard=shard) for family in sorted(FAMILIES)
            for law,shard in product(laws(family),range(shards))]


def roster(family,law,shard,engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0<=shard<SHARDS:
        raise ValueError('each outcome needs the registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def cell(rows,arm):
    with patch.multiple(prior,FULL=SHORT,PARITY=SHORT,REFUSAL=REFUSAL):
        result = prior.cell(rows,arm)
    if result['family']==REFUSAL:
        return result
    return dict(result,mean_graph_support=mean(row['arms'][arm]['support'] for row in rows),
                mean_fitted_states=mean(row['arms'][arm]['graph_states'] for row in rows))


def verdict(cells):
    primary = [row for row in cells if row['arm']==LONG and row['family']!=REFUSAL]
    ordinary = [row for row in primary if row['law'] not in scope.ADVERSE]
    target = [row for row in ordinary if row['family']==TARGET]
    other = [row for row in ordinary if row['family']!=TARGET]
    controls = [row for row in cells if row['family']==REFUSAL]
    gates = dict(rail_lift=all(row[f'lift_over_{SHORT}']>=.10 for row in target),
                 rail_joint_80=all(row['joint_80'] for row in target),
                 preservation=all(row[f'lift_over_{SHORT}']>=-.05 for row in other),
                 harm=all(row['unconditional_upper']<=.05 and
                          (row['conditional_upper'] is None or row['conditional_upper']<=.05) for row in primary),
                 verified_scope=all(row['scope_failures']==0 for row in primary),
                 refusal=all(row['refused']==row['draws'] for row in controls))
    return dict(gates=gates,passed=all(gates.values()))


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS,matrix=matrix,case=case)


def registration():
    return patch.multiple(harness,SHARDS=SHARDS,trial=TRIAL,seal=seal,roster=roster,cell=cell,verdict=verdict)


if __name__=='__main__':
    with patch.object(cli,'registration',registration):
        cli.main()
