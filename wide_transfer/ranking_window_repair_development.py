"""Test scoped and pooled source hypotheses on fresh disclosed ranking draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import compact_readout_development as compact
from wide_transfer import composable_effect_external_panel as ranking
from wide_transfer import pooled_source_window_development as pooled
from wide_transfer import source_scoped_readout_development as scoped

DRAWS=tuple(range(1969500,1969512))
METHODS={'separate_symbols':compact.shared_roles,'source_scoped':scoped.source_scoped_roles,
         'pooled_window':pooled.pooled_roles}


def case(identity):
    method,law,draw=identity
    roles=METHODS[method]
    with (patch.object(compact,'modern',ranking),patch.object(compact,'shared_roles',roles),
          patch.object(compact.readout,'FIT_RESETS',40)):
        row=compact.trial(('current',law,draw,True,'scoped'))
    return dict(row,method=method)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_json(args.output,list(pool.map(case,product(METHODS,compact.LAWS,DRAWS))))
