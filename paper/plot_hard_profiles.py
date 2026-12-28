"""Replot the deterministic hard-budget tables; run from any directory."""
from pathlib import Path
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from specialist_formula import specialist_bound
from hard_budget_profiles import specialist_affinity_bound

GEN=Path(__file__).resolve().parent/'gen'
def read(name):return list(csv.DictReader((GEN/name).open()))

def figures():
    plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,
                         'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,
                         'axes.spines.right':False})
    fig,ax=plt.subplots(1,2,figsize=(7.1,2.95),layout='constrained')
    color={'kl':'#777777','geo':'#996515','grid':'#287a9f','exact':'#182b4b','uni':'#79a8bd'}
    row=[r for r in read('hard_symmetric_frontiers.csv') if int(r['m'])==3 and float(r['rho'])==.05]
    t=np.array([int(r['T']) for r in row]);g=np.array([float(r['gain_lower']) for r in row])
    eta=np.linspace(0.00001,.99999,1000)
    kl=np.array([specialist_bound(3,e,.05,.15,.5) for e in eta])
    geo=np.array([specialist_affinity_bound(3,e,.05,.15,.5) for e in eta])
    for key,val,lab,ls in [('kl',kl,'Joint KL','--'),('geo',geo,'Geometric affinity',':')]:
        y=[max([0.]+list(eta[val<=b+1e-8])) for b in t]
        ax[0].step(t,y,where='post',color=color[key],ls=ls,lw=1.7,label=lab)
    ax[0].step(t,g,where='post',color=color['exact'],lw=2.2,label='Exact selective frontier')
    ax[0].scatter(t,g,s=11,color=color['exact'],zorder=3)
    ax[0].set(xlim=(0,16),ylim=(-.02,1.04),xlabel='Hard budget (probe uses)',ylabel='Oracle gain fraction',title='(a) Symmetric specialists')
    ax[0].legend(loc='lower right',frameon=False)
    r=[r for r in read('hard_fl_frontiers.csv') if float(r['rho'])==.05]
    x=np.array([int(z['budget']) for z in r])
    for key,c,lab,ls,lw in [('selective_uniform','uni','Uniform capped overlap','--',1.4),
                           ('selective_grid','grid','Weighted capped grid','-',1.8),
                           ('adaptive','exact','Exact adaptive','-',2.2)]:
        ax[1].step(x,[float(z[key]) for z in r],where='post',color=color[c],label=lab,ls=ls,lw=lw)
    rows=read('fl_bound_curve.csv')
    y=np.array([float(z['eta']) for z in rows]);b=np.array([float(z['joint']) for z in rows])
    ax[1].plot(b,y,color=color['kl'],ls='--',label='Joint KL (continuous)',lw=1.4)
    r=[z for z in read('hard_fl_thresholds.csv') if float(z['rho'])==.05]
    ax[1].scatter([int(z['geometric_integer']) for z in r],[float(z['eta']) for z in r],
                  marker='x',color=color['geo'],s=20,label='Geometric target bounds',zorder=4)
    ax[1].set(xlim=(0,27),ylim=(-.02,1.04),xlabel='Hard budget (environment steps)',title='(b) Controlled FrozenLake')
    ax[1].legend(loc='lower right',frameon=False)
    for a in ax:
        a.grid(axis='y',alpha=.2);a.set_yticks([0,.25,.5,.75,1])
    fig.savefig(GEN/'fig_hard_profiles.pdf')
    plt.close(fig)
if __name__=='__main__':figures()
