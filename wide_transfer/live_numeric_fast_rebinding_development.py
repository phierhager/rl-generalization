"""Compare live numerical reassignment and scope surveillance on disclosed tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import budget_clock_watch as clock
from wide_transfer import interventional_motion_external_panel as earlier
from wide_transfer import numeric_fast_rebinding_development as fast
from wide_transfer import numeric_feedback_candidate as numeric
from wide_transfer import numeric_feedback_watch_development as numerical_watch
from wide_transfer import observed_effect_external_panel as later
from wide_transfer import predictable_lease_watch as predictable
from wide_transfer import readout_signature_watch as signature
from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_study as report
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer import sequential_readout_entry as admission
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.numeric_feedback_intervention_development import Feedback
from wide_transfer.transport_learner import CheckedTrials

ARMS='cold_return','bank_return','bank_effects'
LAWS='stationary','actions','dynamics','objective','observation'
DRAWS=(1969150,1969151)
TAGS=frozenset({numeric.TAG})


def control(reference,horizon,rules,*,evidence=False):
    return numeric.restore(reference,rules,evidence=evidence)


def run(world,reference,seed,floor,score,arm,**kwargs):
    archived=()
    base=kwargs.pop('build')

    def remember(*values,**options):
        nonlocal archived
        released, receipt=admission.short_admission(*values,**options)
        if released:
            archived=released[0][2]
        return released,receipt

    def candidate(native,baseline,capability,deadline,identifier,minimum,payout):
        nonlocal archived
        start=native.spent
        if not archived or arm==ARMS[0] or start+2*fast.SHORT*(native.interface.horizon+1)>deadline:
            return base(native,baseline,capability,deadline,identifier,minimum,payout)
        source,archived=archived,()
        checked=CheckedTrials(EvidenceEpisodes(native,native.read_before_action))
        rules,proof=fast.screen(native,baseline,capability,identifier,checked,source,payout,minimum)
        spent=native.spent-start
        if rules or proof['rejected']:
            outcome=((0.,numeric.TAG,rules),) if rules else ()
            status='mode_mismatch' if proof['rejected'] else 'complete'
            return outcome,status,dict(start=start,global_charge=0,scope_charge=0,fit_charge=spent,
                                       bank=proof)
        options,status,fitted=base(native,baseline,capability,deadline,identifier,minimum,payout)
        return options,status,dict(fitted,start=start,fit_charge=fitted['fit_charge']+spent,bank=proof)

    with patch.object(lifecycle,'short_admission',remember):
        if arm==ARMS[-1]:
            with (patch.object(signature,'TAGS',TAGS), patch.object(signature,'support',numerical_watch.support),
                  patch.object(Feedback,'roles',property(lambda controller:controller),create=True)):
                return signature.run(world,reference,seed,floor,score,arm,build=candidate,**kwargs)
        return predictable.run(world,reference,seed,floor,score,arm,build=candidate,**kwargs)


def check(receipt,*args):
    if 'signature_entry' in receipt:
        with patch.object(signature,'TAGS',TAGS):
            return signature.verify_receipt(receipt,*args)
    return predictable.verify_receipt(receipt,*args)


def case(identity):
    label, law, draw=identity
    panel,family=(later,later.NUMERICAL_FAMILY) if label=='shutter' else (earlier,earlier.WELD)
    design=context.Evaluation('disclosed-live-fast-numeric',panel.FAMILIES,panel.regimes,panel.Episodes,
        panel.reference,panel.witness,panel.floor,panel.raw_return,panel.ceiling,nominations={family:'dynamics'})
    with (patch.multiple(context,ARMS=ARMS,BUILDERS=dict.fromkeys(ARMS,numeric.propose),control=control),
          patch.object(screening,'run',run)):
        row=design.case(family,law,draw)
    with patch.object(report,'ARMS',ARMS),patch.object(report.shared,'verify',check):
        report.validate(design,row,(family,law,draw))
    floor=row['baseline']['value']
    width=row['ceiling']-floor
    results={}
    for arm,ledger in row['arms'].items():
        receipt=ledger['receipt']
        results[arm]=dict(gains={key:(item['offered_value']-floor)/width for key,item in ledger['scores'].items()},
            alarms=ledger['alarms'],raw_loss=bool(ledger['raw_losses']),
            attempts=[(item['start'],item['finish'],item['audit']['status'],item['fitted'].get('bank'))
                      for item in receipt['attempts']])
    return dict(identity=(family,law,draw),switch=row['switch'],early_clock=row['early_clock'],results=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_json(args.output,list(pool.map(case,product(('shutter','weld'),LAWS,DRAWS))))
