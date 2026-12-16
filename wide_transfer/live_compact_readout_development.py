"""Disclosed live engineering comparison of compact source and payoff acquisition."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import compact_readout_development as compact
from wide_transfer import contextual_readout_contrasts as contextual
from wide_transfer import observed_effect_external_panel as design
from wide_transfer import observed_effect_portfolio as portfolio
from wide_transfer import readout_alphabet_transport as alphabet
from wide_transfer import readout_signature_watch as signature
from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_study as report
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer import sequential_readout_entry as admission
from wide_transfer import transposed_readout_repair as repair


NAMESPACE='disclosed-live-compact-readout'
ARMS=portfolio.CONTROL,'compact_cold','compact_warm'
MARKERS=dict.fromkeys(ARMS)
TAGS=signature.TAGS.union({compact.TAG})
PHASES=portfolio.PHASES
LAWS='stationary','actions','dynamics','objective','observation'
DRAWS=(1966570,1966571)
RETURNS=40
PANEL=context.Evaluation(NAMESPACE,design.FAMILIES,design.regimes,design.Episodes,
    design.reference,design.witness,design.floor,design.raw_return,design.ceiling,nominations=design.NOMINATIONS)
TRANSPOSE, TRANSLATE=repair.transposition,alphabet.translate


def control(reference,horizon,rules,*,evidence=False):
    if rules and rules[0][0][0]==compact.TAG:
        return compact.control(reference,horizon,rules,evidence=evidence)
    return portfolio.control(reference,horizon,rules,evidence=evidence)


def changed_tag(rules,tag):
    (header,empty),*decisions=rules
    return (((tag,*header[1:]),empty),*decisions)


def map_tag(transform,rules,*args):
    if rules[0][0][0]!=compact.TAG:
        return transform(rules,*args)
    return changed_tag(transform(changed_tag(rules,contextual.TAG),*args),compact.TAG)


def builder(world,reference,capability,deadline,seed,floor,score):
    start=world.spent
    charge=world.interface.horizon+1
    limit=compact.REF+compact.SHARED+compact.readout.FIT_RESETS+3*compact.readout.ABLATION_RESETS
    if start+limit*charge>deadline:
        rules,evidence=(),dict(status='fit_budget')
    else:
        rules,evidence=compact.propose(world,reference,seed,resegment=True,method='scoped')
    status='mode_mismatch' if evidence['status'].endswith('_loss') else 'complete'
    if 'roles' in evidence:
        evidence['roles']=[(role.cue,role.command,role.delays,role.tokens) for role in evidence['roles']]
    proof=dict(start=start,global_charge=0,scope_charge=0,fit_charge=world.spent-start,compact=evidence)
    return ((0.,compact.TAG,rules),) if rules else (),status,proof


def run(world,reference,seed,floor,score,arm,*,build,**kwargs):
    if arm==ARMS[0]:
        return portfolio.run(world,reference,seed,floor,score,arm,build=build,**kwargs)
    with (patch.object(signature,'TAGS',TAGS), patch.object(alphabet,'TAGS',TAGS),
          patch.object(alphabet,'translate',partial(map_tag,TRANSLATE)),
          patch.object(repair,'TAGS',TAGS),patch.object(repair,'transposition',partial(map_tag,TRANSPOSE))):
        if arm==ARMS[1]:
            with patch.object(lifecycle,'short_admission',admission.short_admission):
                return signature.run(world,reference,seed,floor,score,arm,build=builder,**kwargs)
        remembered=repair.Repair(admission.short_admission,shortlist_only=True,controller=control)
        with patch.object(lifecycle,'short_admission',remembered.remember):
            return signature.run(world,reference,seed,floor,score,arm,note=remembered.note,
                                 build=partial(remembered.propose,builder),**kwargs)


def audit(receipt,*args):
    if 'scout' in receipt:
        return portfolio.verify(receipt,*args)
    with patch.object(signature,'TAGS',TAGS):
        return signature.verify_receipt(receipt,*args)


def case(identity):
    with (patch.multiple(context,ARMS=ARMS,BUILDERS=MARKERS,control=control),
          patch.object(screening,'run',run), patch.object(compact.readout, 'FIT_RESETS', RETURNS)):
        row=PANEL.case(*identity)
    with patch.object(report,'ARMS',ARMS),patch.object(report.shared,'verify',audit):
        report.validate(PANEL,row,identity)
    floor=row['baseline']['value']
    width=row['ceiling']-floor
    results={}
    for arm,record in row['arms'].items():
        results[arm]=dict(gains={phase:(item['offered_value']-floor)/width for phase,item in record['scores'].items()},
            alarms=record['alarms'], raw_loss=bool(record['raw_losses']),
            attempts=[(item['start'],item['finish'],item['audit']['status'],item['fitted'].get('exchange_selected'))
                      for item in record['receipt']['attempts']])
    return dict(identity=identity,switch=row['switch'],early=row['early_clock'],results=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    cohort=product((design.MEMORY_FAMILY,),LAWS,DRAWS)
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_json(args.output,list(pool.map(case,cohort)))
