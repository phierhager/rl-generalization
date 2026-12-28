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
    return None if prob.status not in ('optimal', 'optimal_inaccurate') else max(0., float(B.value))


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
            row = np.zeros(nv); row[:-1] = -(prob[w][:, None] * g[w][None]).ravel(); row[-1] = 1; A.append(row); b.append(0)
            A.append(np.r_[(prob[w][:, None] * h[w][None]).ravel(), 0]); b.append(RHO)
            A.append(np.r_[(prob[w][:, None] * (h[w] - RHO * e[w])[None]).ravel(), 0]); b.append(0)
        Aeq = np.zeros((K, nv))
        for x in range(K):
            Aeq[x, x * P:(x + 1) * P] = 1
        res = linprog(c, A_ub=np.array(A), b_ub=b, A_eq=Aeq, b_eq=np.ones(K), bounds=[(0, None)] * (nv - 1) + [(None, None)], method='highs')
        rows.append(dict(budget=COST * m * n, eta_achievable_nonadaptive=max(0., -res.fun)))
    write('achievable_nonadaptive.csv', rows); return rows


def adaptive_exact(max_probes=12):
    """Exact optimum over ALL adaptive protocols with a hard budget of T unit probes (repo solver, 1e-8 certified gap)."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from wide_transfer.adaptive_probe_columns import solve
    from wide_transfer.decision_separation import Alternatives
    from wide_transfer.protected_decision_frontier import Probe
    g, h, e, s = bank(3)
    alt = Alternatives(g, h, e, np.ones(3))
    probes = tuple(Probe(1, np.column_stack((s[:, k], 1 - s[:, k]))) for k in range(3))
    rows = []
    for T in range(max_probes + 1):
        b = solve(alt, probes, T, RHO)
        rows.append(dict(probes=T, eta_lower=b.lower, eta_upper=b.upper))
    write('achievable_adaptive.csv', rows); return rows


def posterior_release_tradeoff(ns=(2, 3, 4, 6, 8), thresholds=np.linspace(.0, 1., 41), mc=200000, seed=0):
    """Gain-harm trade-off of an explicit protocol: n uniform probes of each kind, then release the specialist with the
    smallest posterior probability of being the harmful one if that probability <= t, else retreat.
    Exact enumeration over outcomes; one Monte-Carlo cross-check with Wilson intervals."""
    m = 3; g, h, e, s = bank(m)
    rows = []
    for n in ns:
        outs = np.array(list(itertools.product(range(n + 1), repeat=m)))
        like = np.stack([np.prod([binom.pmf(outs[:, k], n, s[w, k]) for k in range(m)], axis=0) for w in range(m)])  # [w, x]
        post = like / like.sum(0, keepdims=True)  # uniform prior
        best = post.argmin(0); pbest = post.min(0)
        for t in thresholds:
            rel = np.where(pbest <= t, best + 1, 0)
            gain = np.array([sum(like[w, x] * g[w, rel[x]] for x in range(len(outs))) for w in range(m)])
            harm = np.array([sum(like[w, x] * h[w, rel[x]] for x in range(len(outs))) for w in range(m)])
            expo = np.array([sum(like[w, x] * e[w, rel[x]] for x in range(len(outs))) for w in range(m)])
            rows.append(dict(n=n, threshold=t, gain_worst=gain.min(), harm_worst=harm.max(),
                             cond_harm_worst=max((harm[w] / expo[w]) if expo[w] > 0 else 0. for w in range(m))))
    write('tradeoff_exact.csv', rows)
    # Monte-Carlo cross-check at n=4, t=.2 with Wilson intervals (world 0)
    rng = np.random.default_rng(seed); n, t = 4, .2
    x = np.stack([rng.binomial(n, s[0, k], mc) for k in range(m)], 1)
    lik = np.stack([np.prod([binom.pmf(x[:, k], n, s[w, k]) for k in range(m)], axis=0) for w in range(m)])
    post = lik / lik.sum(0); rel = np.where(post.min(0) <= t, post.argmin(0) + 1, 0)
    k = int(h[0, rel].sum()); p = k / mc; z = 1.96
    lo = (p + z * z / (2 * mc) - z * np.sqrt(p * (1 - p) / mc + z * z / (4 * mc * mc))) / (1 + z * z / mc)
    hi = (p + z * z / (2 * mc) + z * np.sqrt(p * (1 - p) / mc + z * z / (4 * mc * mc))) / (1 + z * z / mc)
    exact = [r for r in rows if r['n'] == n and abs(r['threshold'] - t) < 1e-9]
    write('tradeoff_mc_check.csv', [dict(n=n, threshold=t, mc=mc, harm_world0_mc=p, wilson_lo=lo, wilson_hi=hi)])
    return rows


def frontier_curve():
    g, h, e, s = bank(3)
    rows = [dict(eta=eta, lower_bound=lower_bound(g, h, e, s, eta)) for eta in np.linspace(.1, .9, 17)]
    write('lower_bound_curve.csv', rows); return rows


def fig_tradeoff():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
    rows = list(csv.DictReader(open(os.path.join(OUT, 'tradeoff_exact.csv'))))
    fig, ax = plt.subplots(figsize=(2.9, 2.2))
    for n in sorted({int(r['n']) for r in rows}):
        rr = [r for r in rows if int(r['n']) == n]
        ax.plot([float(r['harm_worst']) for r in rr], [float(r['gain_worst']) for r in rr], label=f'{3 * n} probe uses')
    ax.axvline(RHO, color='k', ls=':', lw=.8); ax.set_xlim(0, .3)
    ax.set_xlabel('worst-world harm probability'); ax.set_ylabel('worst-world gain fraction $\\eta$'); ax.legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_tradeoff.pdf'))


def figures():
    fig_tradeoff()
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
    rd = lambda n: list(csv.DictReader(open(os.path.join(OUT, n))))
    jp = rd('joint_vs_pairwise.csv')
    fig, ax = plt.subplots(figsize=(2.4, 2.0)); x = np.arange(2)
    ax.bar(x - .18, [float(r['strongest_pair']) for r in jp], .36, label='strongest pairwise bound')
    ax.bar(x + .18, [float(r['joint']) for r in jp], .36, label='joint bound (Thm 1)')
    ax.set_xticks(x, ['80% gain', '90% gain']); ax.set_ylabel('required protected charge (interactions)')
    ax.legend(fontsize=6.5); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_joint_vs_pairwise.pdf'))
    sc = [r for r in rd('scaling_worlds.csv') if float(r['eta']) == .8]
    fig, ax = plt.subplots(figsize=(2.4, 2.0)); ms = [int(r['m']) for r in sc]
    ax.plot(ms, [float(r['joint']) for r in sc], 'o-', ms=3, label='joint (all $m$ worlds)')
    ax.plot(ms, [float(r['all_but_one_subset']) for r in sc], 's-', ms=3, label='any $m{-}1$ worlds')
    ax.plot(ms, [float(r['closed_form']) for r in sc], 'k--', lw=.8, label='closed form')
    ax.axvline(20, color='gray', lw=.5); ax.set_xlabel('number of worlds $m$'); ax.set_ylabel('lower bound (80% gain)')
    ax.legend(fontsize=6.5); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_scaling.pdf'))
    lb, na, ad = rd('lower_bound_curve.csv'), rd('achievable_nonadaptive.csv'), rd('achievable_adaptive.csv')
    fig, ax = plt.subplots(figsize=(2.4, 2.0))
    ax.plot([float(r['lower_bound']) / COST for r in lb], [float(r['eta']) for r in lb], label='Thm 1 necessary budget')
    ax.plot([int(r['probes']) for r in ad], [float(r['eta_lower']) for r in ad], 'o-', ms=3, label='exact optimum, all adaptive protocols')
    ax.plot([float(r['budget']) / COST for r in na], [float(r['eta_achievable_nonadaptive']) for r in na], 's-', ms=3, label='exact optimum, nonadaptive uniform')
    ax.set_xlim(0, 30); ax.set_xlabel('probe uses (charge / 16)'); ax.set_ylabel('best oracle-gain fraction $\\eta$ at 5% harm'); ax.legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_bound_vs_achievable.pdf'))


def branching_table():
    """Bound vs exact adaptive optimum on the archived branching banks (repo CSVs; same solver as above)."""
    root = os.path.join(os.path.dirname(__file__), '..', 'wide_transfer')
    bounds = {(r['fixture'], float(r['target'])): float(r['joint_lower'])
              for r in csv.DictReader(open(os.path.join(root, 'joint-probe-charge.csv'))) if r['joint_lower']}
    ex = list(csv.DictReader(open(os.path.join(root, 'joint-probe-charge-frontier.csv'))))
    rows = []
    for h in ('12', '24'):
        for t in (.8, .9):
            exact = min(int(x['probes']) for x in ex if x['horizon'] == h and float(x['lower']) >= t)
            rows.append(dict(horizon=h, target=t, bound_probes=bounds[(f'branching_{h}_decisions', t)], exact_adaptive_probes=exact))
    write('branching_bound_vs_exact.csv', rows); return rows


if __name__ == '__main__':
    print(joint_vs_pairwise()); print(special_cases()); print(cost_scaling())
    scaling(); frontier_curve(); nonadaptive_exact(ns=(1, 2, 3, 4, 5, 6, 8, 10)); adaptive_exact(); branching_table(); posterior_release_tradeoff(); figures()
