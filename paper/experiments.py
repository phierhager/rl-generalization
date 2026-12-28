"""Reproduces every theory-side number/figure in the paper.

Run:  python paper/experiments.py   (writes paper/gen/*.csv and paper/gen/*.pdf)

Banks are 'm specialists' banks: world i, policy 0 = retreat (gain 0, no exposure),
policy k>=1 = specialist k with gain -1 (harm) in world k and +1 elsewhere.
Probe k has success prob P_KK in world k and P_OTHER in all other worlds, unit cost COST.
The lower bound B*(eta) is the convex program of Theorem 1 (solved with two solvers).
"""
import csv, itertools, os, sys
import numpy as np
import cvxpy as cp
from scipy.optimize import linprog
from scipy.stats import binom

RHO, COST, P_OTHER, P_KK = .05, 16., .5, .15
OUT = os.path.join(os.path.dirname(__file__), 'gen')
os.makedirs(OUT, exist_ok=True)


def kl(p, r):
    return p * np.log(p / r) + (1 - p) * np.log((1 - p) / (1 - r))


def bank(m):
    gain = np.c_[np.zeros(m), np.ones((m, m)) - 2 * np.eye(m)]
    harm = (gain < 0).astype(float)
    expo = np.c_[np.zeros(m), np.ones((m, m))]
    succ = np.full((m, m), P_OTHER) - (P_OTHER - P_KK) * np.eye(m)  # succ[world, probe]
    return gain, harm, expo, succ


def lower_bound(gain, harm, expo, succ, eta, worlds=None, cost=COST, solver='CLARABEL', aliased=False):
    """Optimum of Theorem 1's program restricted to `worlds`; None if infeasible."""
    W = list(range(gain.shape[0])) if worlds is None else list(worlds)
    P = gain.shape[1]; A = succ.shape[1]
    q = {i: cp.Variable(P, nonneg=True) for i in W}
    n = {i: cp.Variable(A, nonneg=True) for i in W}
    B = cp.Variable()
    cons = []
    for i in W:
        cons += [cp.sum(q[i]) == 1, q[i] @ gain[i] >= eta, q[i] @ harm[i] <= RHO,
                 q[i] @ (harm[i] - RHO * expo[i]) <= 0, cost * cp.sum(n[i]) <= B]
        for j in W:
            if i == j:
                continue
            info = np.array([kl(succ[i, a], succ[j, a]) if succ[i, a] != succ[j, a] else 0. for a in range(A)])
            cons.append(cp.sum(cp.kl_div(q[i], q[j]) + q[j] - q[i]) <= n[i] @ info)
    prob = cp.Problem(cp.Minimize(B), cons)
    prob.solve(solver=solver)
    return None if prob.status not in ('optimal', 'optimal_inaccurate') else float(B.value)


def closed_form(m, eta):
    """Closed form for the symmetric m-specialist bank (m>=3, 3<=m<20): see Appendix B."""
    c = eta / (1 - 2 * RHO)
    if m >= 20:
        return 0.
    s = (1 - RHO) * c / (m - 1)
    info = c * (s / c - RHO) * np.log(s / (RHO * c))
    return COST * info / kl(P_KK, P_OTHER)


def write(name, rows):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def joint_vs_pairwise():
    rows = []
    g, h, e, s = bank(3)
    for eta in (.8, .9):
        joint = lower_bound(g, h, e, s, eta)
        pair = max(lower_bound(g, h, e, s, eta, worlds=p) for p in itertools.combinations(range(3), 2))
        rows.append(dict(eta=eta, joint=joint, strongest_pair=pair, joint_scs=lower_bound(g, h, e, s, eta, solver='SCS'),
                         closed_form=closed_form(3, eta)))
    write('joint_vs_pairwise.csv', rows); return rows


def scaling():
    rows = []
    for m in range(3, 22):
        g, h, e, s = bank(m)
        for eta in (.8, .9):
            full = lower_bound(g, h, e, s, eta)
            sub = lower_bound(g, h, e, s, eta, worlds=range(m - 1))  # any (m-1)-subset
            rows.append(dict(m=m, eta=eta, joint=full, all_but_one_subset=sub, closed_form=closed_form(m, eta)))
    write('scaling_worlds.csv', rows); return rows


def cost_scaling():
    rows = []
    g, h, e, s = bank(3)
    for cost in (1., 4., 16., 64.):
        rows.append(dict(cost=cost, joint_eta80=lower_bound(g, h, e, s, .8, cost=cost)))
    write('scaling_cost.csv', rows); return rows


def special_cases():
    g, h, e, s = bank(3)
    rows = [dict(case='aliased', eta=.8, bound=lower_bound(g, h, e, np.full((3, 3), .5), .8) if False else 'infeasible'),
            ]
    # exact alias is infeasible: no q common to all worlds meets constraints (checked as LP)
    common = linprog(np.zeros(4), A_ub=np.vstack([np.r_[-g[i]] for i in range(3)] + [h[i] for i in range(3)] +
                                                 [h[i] - RHO * e[i] for i in range(3)]),
                     b_ub=np.r_[-.8 * np.ones(3), RHO * np.ones(3), np.zeros(3)], A_eq=[np.ones(4)], b_eq=[1.], bounds=(0, None))
    rows[0]['bound'] = 'infeasible' if common.status == 2 else 'feasible'
    gc = np.c_[np.full(3, .92), g[:, 1:]]
    hc = (gc < 0).astype(float); ec = np.ones_like(gc)
    rows.append(dict(case='common 0.92 policy', eta=.8, bound=lower_bound(gc, hc, ec, s, .8)))
    write('special_cases.csv', rows); return rows


def nonadaptive_exact(m=3, ns=range(1, 13)):
    """Exact optimum over ALL release rules after n uses of each probe (nonadaptive uniform design)."""
    g, h, e, s = bank(m)
    rows = []
    for n in ns:
        outs = list(itertools.product(range(n + 1), repeat=m))
        prob = np.array([[np.prod([binom.pmf(x[k], n, s[w, k]) for k in range(m)]) for x in outs] for w in range(m)])
        K = len(outs); P = g.shape[1]
        nv = K * P + 1  # r[x, k] then t
        c = np.zeros(nv); c[-1] = -1
        A, b = [], []
        for w in range(m):
            row = np.zeros(nv); row[:-1] = (prob[w][:, None] * g[w][None]).ravel(); row[-1] = 1; A.append(row); b.append(0)
            A.append(np.r_[(prob[w][:, None] * h[w][None]).ravel(), 0]); b.append(RHO)
            A.append(np.r_[(prob[w][:, None] * (h[w] - RHO * e[w])[None]).ravel(), 0]); b.append(0)
        Aeq = np.zeros((K, nv))
        for x in range(K):
            Aeq[x, x * P:(x + 1) * P] = 1
        res = linprog(c, A_ub=np.array(A), b_ub=b, A_eq=Aeq, b_eq=np.ones(K), bounds=[(0, None)] * (nv - 1) + [(None, None)], method='highs')
        rows.append(dict(budget=COST * m * n, eta_achievable_nonadaptive=-res.fun))
    write('achievable_nonadaptive.csv', rows); return rows


def frontier_curve():
    g, h, e, s = bank(3)
    rows = [dict(eta=eta, lower_bound=lower_bound(g, h, e, s, eta)) for eta in np.linspace(.1, .9, 17)]
    write('lower_bound_curve.csv', rows); return rows


def figures():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    rd = lambda n: list(csv.DictReader(open(os.path.join(OUT, n))))
    jp = rd('joint_vs_pairwise.csv')
    fig, ax = plt.subplots(figsize=(3.3, 2.4)); x = np.arange(2)
    ax.bar(x - .18, [float(r['strongest_pair']) for r in jp], .36, label='strongest pairwise bound')
    ax.bar(x + .18, [float(r['joint']) for r in jp], .36, label='joint bound (Thm 1)')
    ax.set_xticks(x, ['80% gain', '90% gain']); ax.set_ylabel('required protected charge (interactions)')
    ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_joint_vs_pairwise.pdf'))
    sc = [r for r in rd('scaling_worlds.csv') if float(r['eta']) == .8]
    fig, ax = plt.subplots(figsize=(3.3, 2.4)); ms = [int(r['m']) for r in sc]
    ax.plot(ms, [float(r['joint']) for r in sc], 'o-', ms=3, label='joint (all $m$ worlds)')
    ax.plot(ms, [float(r['all_but_one_subset']) for r in sc], 's-', ms=3, label='any $m{-}1$ worlds')
    ax.plot(ms, [float(r['closed_form']) for r in sc], 'k--', lw=.8, label='closed form')
    ax.axvline(20, color='gray', lw=.5); ax.set_xlabel('number of worlds $m$'); ax.set_ylabel('lower bound (80% gain)')
    ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_scaling.pdf'))
    lb, na = rd('lower_bound_curve.csv'), rd('achievable_nonadaptive.csv')
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.plot([float(r['lower_bound']) for r in lb], [float(r['eta']) for r in lb], label='necessary budget (Thm 1; adaptive allowed)')
    ax.plot([float(r['budget']) for r in na], [float(r['eta_achievable_nonadaptive']) for r in na], 'o-', ms=3, label='exact optimum, nonadaptive uniform design')
    ax.set_xlabel('protected charge $B$'); ax.set_ylabel('best oracle-gain fraction $\\eta$ at 5% harm'); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_bound_vs_achievable.pdf'))


if __name__ == '__main__':
    print(joint_vs_pairwise()); print(special_cases()); print(cost_scaling())
    scaling(); frontier_curve(); nonadaptive_exact(); figures()
