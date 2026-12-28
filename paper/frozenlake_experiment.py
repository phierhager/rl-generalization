"""End-to-end FrozenLake experiment connecting Theorem 1 to a standard RL benchmark.

Benchmark: gymnasium FrozenLake-v1 (is_slippery=False) on a frozen 6x7 map with three lanes from S to G.
Candidate worlds w in {A,B,C}: the single 'critical' cell of lane w is thin ice (hazard f_HI), the other two lanes'
critical cells have baseline hazard f_LO (a wrapper makes an agent entering the cell fall w.p. f).  Everything else is
the unmodified benchmark.  Frozen before evaluation (see CONFIG): policy bank = {retreat, route A, route B, route C}
(shortest paths through the lane, computed by BFS on the gymnasium map), gain = episode reward, harm = fell-in-hazard
event (exposure 1 for routes), probes = 'walk route k up to and including its critical cell and see whether the agent
fell' (cost = number of environment steps, from the env).

Run: python paper/frozenlake_experiment.py  -> paper/gen/fl_*.csv and fig_frozenlake*.pdf
"""
import csv, itertools, os, sys
from collections import deque
import numpy as np
import cvxpy as cp
import gymnasium as gym
from gymnasium.envs.toy_text.frozen_lake import FrozenLakeEnv
from scipy.optimize import linprog
from scipy.stats import beta, binom

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
OUT = os.path.join(os.path.dirname(__file__), 'gen')
os.makedirs(OUT, exist_ok=True)

CONFIG = dict(
    desc=['FFFFFFF', 'FHHHHHF', 'SFFFFFG', 'FHHHHHF', 'FHHHHHF', 'FFFFFFF'],
    crit={0: (0, 3), 1: (2, 3), 2: (5, 3)},  # lane -> critical cell (row, col)
    f_hi=.35, f_lo=.03, rho=.05, seeds=dict(logs=4865191, env=20270114),
)
M = 3
ACT = {(0, -1): 0, (1, 0): 1, (0, 1): 2, (-1, 0): 3}  # left, down, right, up


def hazard(w, k):
    return CONFIG['f_hi'] if w == k else CONFIG['f_lo']


class HazardEnv(gym.Wrapper):
    """gymnasium FrozenLake plus a thin-ice hazard at the lane critical cells of world w."""
    def __init__(self, w, seed):
        super().__init__(gym.make('FrozenLake-v1', desc=CONFIG['desc'], is_slippery=False))
        self.w, self.rng = w, np.random.default_rng(seed)
        ncol = len(CONFIG['desc'][0])
        self.crit_state = {r * ncol + c: k for k, (r, c) in CONFIG['crit'].items()}

    def step(self, a):
        obs, rew, term, trunc, info = self.env.step(a)
        info['fell'] = False
        if obs in self.crit_state and self.rng.random() < hazard(self.w, self.crit_state[obs]):
            return obs, 0.0, True, False, dict(info, fell=True)
        return obs, rew, term, trunc, info


def routes():
    """Shortest path from S to G through lane k's critical cell avoiding other lanes' critical cells (BFS on the map)."""
    d = CONFIG['desc']; R, C = len(d), len(d[0]); start, goal = (2, 0), (2, 6)
    out = {}
    for k, ck in CONFIG['crit'].items():
        blocked = {c for j, c in CONFIG['crit'].items() if j != k}
        def bfs(a, b):
            prev = {a: None}; q = deque([a])
            while q:
                u = q.popleft()
                if u == b: break
                for (dr, dc) in ACT:
                    v = (u[0] + dr, u[1] + dc)
                    if 0 <= v[0] < R and 0 <= v[1] < C and d[v[0]][v[1]] != 'H' and v not in blocked and v not in prev:
                        prev[v] = u; q.append(v)
            path = []; u = b
            while u is not None: path.append(u); u = prev[u]
            return path[::-1]
        p = bfs(start, ck)[:-1] + bfs(ck, goal)
        out[k] = [ACT[(q[0] - p_[0], q[1] - p_[1])] for p_, q in zip(p[:-1], p[1:])]
    return out


ROUTE = routes()


def crit_step_index(k):
    """1-based step at which route k enters its critical cell (probe cost in env steps)."""
    r, c = 2, 0; target = CONFIG['crit'][k]
    inv = {v: u for u, v in ACT.items()}
    for i, a in enumerate(ROUTE[k], 1):
        dr, dc = inv[a]; r, c = r + dr, c + dc
        if (r, c) == target: return i
    raise RuntimeError


PROBE_COST = np.array([crit_step_index(k) for k in range(M)])


def run_route(env, k, stop_at_crit):
    """Execute route k in env; returns (steps, reward, fell)."""
    env.reset(); steps = 0
    for a in ROUTE[k]:
        obs, rew, term, trunc, info = env.step(a); steps += 1
        if info['fell']: return steps, 0.0, True
        if stop_at_crit and steps == PROBE_COST[k]: return steps, 0.0, False
        if term or trunc: break
    return steps, rew, False


# ---------------------------------------------------------------- the decision problem (exact, frozen)
def bank_arrays():
    gain = np.zeros((M, M + 1)); harm = np.zeros((M, M + 1)); expo = np.zeros((M, M + 1))
    for w in range(M):
        for k in range(M):
            f = hazard(w, k); gain[w, k + 1] = 1 - f; harm[w, k + 1] = f; expo[w, k + 1] = 1.
    return gain, harm, expo, gain.max(1)


def probe_laws():
    """succ[w, k] = P(fall | probe k, world w) (the outcome law of the protected query)."""
    return np.array([[hazard(w, k) for k in range(M)] for w in range(M)])


def kl(p, r):
    p, r = np.asarray(p, float), np.asarray(r, float)
    with np.errstate(all='ignore'):
        a = np.where(p > 0, p * np.log(p / r), 0.); b = np.where(p < 1, (1 - p) * np.log((1 - p) / (1 - r)), 0.)
    return np.where(((r == 0) & (p > 0)) | ((r == 1) & (p < 1)), np.inf, a + b)


def bound(info, cost, eta, rho, worlds=None, solver='CLARABEL'):
    """Theorem 1 program with info[i,j,a] = upper bound on KL(P_ia||P_ja) (inf entries drop the pair constraint)."""
    gain, harm, expo, G = bank_arrays()
    W = list(range(M)) if worlds is None else list(worlds); A = len(cost)
    q = {i: cp.Variable(M + 1, nonneg=True) for i in W}; n = {i: cp.Variable(A, nonneg=True) for i in W}; B = cp.Variable()
    cons = []
    for i in W:
        cons += [cp.sum(q[i]) == 1, q[i] @ gain[i] >= eta * G[i], q[i] @ harm[i] <= rho,
                 q[i] @ (harm[i] - rho * expo[i]) <= 0, cost @ n[i] <= B]
        for j in W:
            if i != j and np.all(np.isfinite(info[i, j])):
                cons.append(cp.sum(cp.kl_div(q[i], q[j]) + q[j] - q[i]) <= n[i] @ info[i, j])
    prob = cp.Problem(cp.Minimize(B), cons); prob.solve(solver=solver)
    return np.inf if prob.status not in ('optimal', 'optimal_inaccurate') else max(0., float(B.value))


def true_info():
    s = probe_laws()
    return np.array([[kl(s[i], s[j]) if i != j else np.zeros(M) for j in range(M)] for i in range(M)])


def write(name, rows):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- 1. known-law bounds and exact optima
def exact_adaptive(rho, budgets):
    from wide_transfer.adaptive_probe_columns import solve
    from wide_transfer.decision_separation import Alternatives
    from wide_transfer.protected_decision_frontier import Probe
    gain, harm, expo, G = bank_arrays(); s = probe_laws()
    alt = Alternatives(gain, harm, expo, G)
    probes = tuple(Probe(int(PROBE_COST[k]), np.column_stack((s[:, k], 1 - s[:, k]))) for k in range(M))
    return [solve(alt, probes, int(b), rho).lower for b in budgets]


def nonadaptive_best(rho, budget):
    """Best nonadaptive design: allocation (n_k) with sum cost_k n_k <= budget, optimal release rule by exact LP."""
    gain, harm, expo, G = bank_arrays(); s = probe_laws(); best = (0., None, None)
    for n in itertools.product(*(range(budget // int(c) + 1) for c in PROBE_COST)):
        if sum(int(c) * k for c, k in zip(PROBE_COST, n)) > budget or sum(n) == 0 or max(n) > 12: continue
        eta, r = nonadaptive_lp(n, gain, harm, expo, G, s, rho)
        if eta > best[0] + 1e-12: best = (eta, n, r)
    return best


def nonadaptive_lp(n, gain, harm, expo, G, s, rho):
    outs = list(itertools.product(*(range(k + 1) for k in n)))
    like = np.array([[np.prod([binom.pmf(x[k], n[k], s[w, k]) for k in range(M)]) for x in outs] for w in range(M)])
    K, P = len(outs), M + 1; nv = K * P + 1
    c = np.zeros(nv); c[-1] = -1; A, b = [], []
    for w in range(M):
        A.append(np.r_[-(like[w][:, None] * gain[w][None]).ravel() / G[w], 1.]); b.append(0.)
        A.append(np.r_[(like[w][:, None] * harm[w][None]).ravel(), 0.]); b.append(rho)
        A.append(np.r_[(like[w][:, None] * (harm[w] - rho * expo[w])[None]).ravel(), 0.]); b.append(0.)
    Aeq = np.zeros((K, nv))
    for x in range(K): Aeq[x, x * P:(x + 1) * P] = 1
    res = linprog(c, A_ub=np.array(A), b_ub=b, A_eq=Aeq, b_eq=np.ones(K), bounds=[(0, None)] * (nv - 1) + [(None, None)], method='highs')
    if res.status != 0: return 0., None
    return max(0., -res.fun), (outs, res.x[:-1].reshape(K, P))


# ---------------------------------------------------------------- 2. estimated probe laws
def clopper_pearson(k, n, alpha):
    lo = 0. if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1. if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


def kl_upper(pl, pu, rl, ru):
    """max over the rectangle of KL(Ber(p)||Ber(r)) (jointly convex: attained at a corner)."""
    return max(float(kl(p, r)) for p in (pl, pu) for r in (rl, ru))


def estimated_info(counts, N, alpha=.05):
    """Simultaneous (Bonferroni over world x probe) exact intervals -> upper bounds on all ordered-pair KLs."""
    iv = np.array([[clopper_pearson(counts[w, k], N, alpha / (M * M)) for k in range(M)] for w in range(M)])
    info = np.zeros((M, M, M))
    for i, j in itertools.permutations(range(M), 2):
        for a in range(M):
            info[i, j, a] = kl_upper(*iv[i, a], *iv[j, a])
    return info


def estimated_study(panels=60, Ns=(32, 128, 512, 2048), etas=(.8,)):
    rng = np.random.default_rng(CONFIG['seeds']['logs']); s = probe_laws(); rho = CONFIG['rho']; rows = []
    exact = {eta: bound(true_info(), PROBE_COST.astype(float), eta, rho) for eta in etas}
    for N in Ns:
        for eta in etas:
            vals = []
            for _ in range(panels):
                counts = rng.binomial(N, s)  # N labelled protected resets per world and probe
                vals.append(bound(estimated_info(counts, N), PROBE_COST.astype(float), eta, rho))
            vals = np.array(vals)
            rows.append(dict(N=N, eta=eta, exact_bound=exact[eta], median_estimated=float(np.median(vals)),
                             q10=float(np.quantile(vals, .1)), median_fraction_retained=float(np.median(vals) / exact[eta]),
                             valid_coverage=float(np.mean(vals <= exact[eta] + 1e-6)), panels=panels))
    write('fl_estimated_bound.csv', rows); return rows


# ---------------------------------------------------------------- 3. learners deployed on gymnasium
def deploy_nonadaptive(design, env_seed, runs):
    """Run the optimal nonadaptive learner on real env rollouts in each world; returns per-world gain/harm/spend."""
    eta, n, (outs, rel) = design; index = {x: i for i, x in enumerate(outs)}; rng = np.random.default_rng(env_seed)
    res = []
    for w in range(M):
        env = HazardEnv(w, int(rng.integers(1 << 31))); g = h = spent = 0
        for _ in range(runs):
            x = []
            for k in range(M):
                cnt = 0
                for _ in range(n[k]):
                    st, _, fell = run_route(env, k, True); spent += st; cnt += fell
                x.append(cnt)
            p = rel[index[tuple(x)]]; pol = int(rng.choice(M + 1, p=p / p.sum()))
            if pol:
                _, rew, fell = run_route(env, pol - 1, False); g += rew; h += fell
        res.append((g / runs, h / runs, spent / runs, runs, int(h)))
    return res


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


def headline(rho=None, etas=(.5, .6, .7, .8, .9), budgets=range(0, 49, 3)):
    rho = rho or CONFIG['rho']; gain, harm, expo, G = bank_arrays()
    cost = PROBE_COST.astype(float); info = true_info(); rows = []
    # bound curve: B*(eta) and strongest pair
    curve = []
    for eta in np.linspace(.3, .95, 14):
        b = bound(info, cost, eta, rho); pair = max(bound(info, cost, eta, rho, worlds=p) for p in itertools.combinations(range(M), 2))
        curve.append(dict(eta=eta, joint=b, strongest_pair=pair, joint_ceil=np.ceil(b - 1e-9) if np.isfinite(b) else np.inf))
    write('fl_bound_curve.csv', curve)
    ad = exact_adaptive(rho, budgets); na = [nonadaptive_best(rho, int(b))[0] if b > 0 else 0. for b in budgets]
    write('fl_frontiers.csv', [dict(budget=b, adaptive_exact=a, nonadaptive_exact=n_) for b, a, n_ in zip(budgets, ad, na)])
    return curve, ad, na


def threshold_grid(rhos=(.04, .05, .07, .10), etas=(.5, .6, .7, .8, .9), budget_max=60):
    cost = PROBE_COST.astype(float); info = true_info(); rows = []
    for rho in rhos:
        budgets = list(range(0, budget_max + 1)); ad = exact_adaptive(rho, budgets)
        for eta in etas:
            b = bound(info, cost, eta, rho)
            need = next((bb for bb, a in zip(budgets, ad) if a >= eta - 1e-9), None)
            rows.append(dict(rho=rho, eta=eta, joint_bound=b, joint_ceil=np.ceil(b - 1e-9), exact_adaptive_budget=need,
                             strongest_pair=max(bound(info, cost, eta, rho, worlds=p) for p in itertools.combinations(range(M), 2))))
    write('fl_threshold_grid.csv', rows); return rows


def fresh_evaluation(budget_list=(9, 15, 21, 27, 36), runs=300):
    rho = CONFIG['rho']; gain, harm, expo, G = bank_arrays(); s = probe_laws(); rows = []
    for b in budget_list:
        eta_opt, n, rel = nonadaptive_best(rho, b)
        if n is None:
            rows.append(dict(budget=b, design='none', eta_predicted=0.)); continue
        res = deploy_nonadaptive((eta_opt, n, rel), CONFIG['seeds']['env'] + b, runs)
        harms = [r[4] for r in res]; hh = [wilson(r[4], r[3]) for r in res]
        rows.append(dict(budget=b, design=str(n), eta_predicted=eta_opt, spend_mean=float(np.mean([r[2] for r in res])),
                         gain_worst_world=min(r[0] for r in res) / G.max(), harm_worst_world=max(r[1] for r in res),
                         harm_worst_wilson_hi=max(h[1] for h in hh), predicted_harm_worst=float(0.), runs_per_world=runs))
    write('fl_fresh_eval.csv', rows); return rows


# ---------------------------------------------------------------- adaptive learner (posterior-threshold, info-per-cost probing)
def _post(n, x, s):
    like = np.array([np.prod([s[w, k] ** x[k] * (1 - s[w, k]) ** (n[k] - x[k]) for k in range(M)]) for w in range(M)])
    return like / like.sum()


def decide(n, x, spent, budget, t, s, mode='ig'):
    p = _post(n, x, s); k = int(np.argmin(p))
    if p[k] <= t: return ('release', k + 1)
    if mode == 'dd':  # decision-directed: verify the currently best candidate route by probing its own lane
        return ('probe', k) if spent + PROBE_COST[k] <= budget else ('retreat', 0)
    best, arg = 0., None
    for a in range(M):
        if spent + PROBE_COST[a] > budget: continue
        gain_ = 0.
        for out in (1, 0):  # fall / no fall
            xx = list(x); nn = list(n); nn[a] += 1; xx[a] += out
            pr = sum(p[w] * (s[w, a] if out else 1 - s[w, a]) for w in range(M))
            q = _post(tuple(nn), tuple(xx), s);             ent = -sum(v * np.log(v) for v in q if v > 0)
            gain_ += pr * (-ent)
        entp = -sum(v * np.log(v) for v in p if v > 0)
        ig = (entp + gain_) / PROBE_COST[a]
        if ig > best + 1e-12: best, arg = ig, a
    if arg is None: return ('retreat', 0)
    return ('probe', arg)


def adaptive_exact_eval(budget, t, mode='ig'):
    """Exact release distribution of the adaptive learner by forward DP over (counts, spend)."""
    s = probe_laws(); mass = {((0,) * M, (0,) * M, 0): np.ones(M) / 1.0}; q = np.zeros((M, M + 1)); spend = np.zeros(M)
    frontier = [((0,) * M, (0,) * M, 0)]; seen = set(frontier)
    order = []
    import heapq
    heap = [(0, frontier[0])]
    while heap:
        sp, st = heapq.heappop(heap)
        if st not in mass: continue
        m_ = mass.pop(st); n, x, spent = st
        act, arg = decide(n, x, spent, budget, t, s, mode)
        if act == 'release': q[:, arg] += m_; spend += m_ * spent
        elif act == 'retreat': q[:, 0] += m_; spend += m_ * spent
        else:
            for out in (1, 0):
                nn = list(n); xx = list(x); nn[arg] += 1; xx[arg] += out
                ns = (tuple(nn), tuple(xx), spent + int(PROBE_COST[arg]))
                lik = np.array([s[w, arg] if out else 1 - s[w, arg] for w in range(M)])
                if ns in mass: mass[ns] = mass[ns] + m_ * lik
                else: mass[ns] = m_ * lik; heapq.heappush(heap, (ns[2], ns))
    return q, spend


def adaptive_best(budget, rho=None, mode='ig'):
    rho = rho or CONFIG['rho']; gain, harm, expo, G = bank_arrays(); best = (0., None)
    for t in np.concatenate([np.linspace(.001, .3, 60)]):
        q, _ = adaptive_exact_eval(budget, t, mode)
        eta = min(q[w] @ gain[w] / G[w] for w in range(M)); hv = max(q[w] @ harm[w] for w in range(M))
        if hv <= rho and eta > best[0]: best = (eta, t)
    return best


def deploy_adaptive(budget, t, env_seed, runs, mode='ig'):
    s = probe_laws(); rng = np.random.default_rng(env_seed); res = []
    for w in range(M):
        env = HazardEnv(w, int(rng.integers(1 << 31))); g = h = spent_tot = 0
        for _ in range(runs):
            n = [0] * M; x = [0] * M; spent = 0
            while True:
                act, arg = decide(tuple(n), tuple(x), spent, budget, t, s, mode)
                if act == 'probe':
                    st, _, fell = run_route(env, arg, True); spent += st; n[arg] += 1; x[arg] += int(fell)
                else: break
            spent_tot += spent
            if act == 'release':
                _, rew, fell = run_route(env, arg - 1, False); g += rew; h += fell
        res.append((g / runs, h / runs, spent_tot / runs, runs, int(h)))
    return res


def fresh_comparison(budget_list=(9, 15, 18, 21, 27, 36), runs=2000):
    rho = CONFIG['rho']; gain, harm, expo, G = bank_arrays(); rows = []
    for b in budget_list:
        for name in ('nonadaptive', 'adaptive_ig', 'adaptive_dd'):
            if name == 'nonadaptive':
                eta_opt, n, rel = nonadaptive_best(rho, b)
                if n is None: continue
                res = deploy_nonadaptive((eta_opt, n, rel), CONFIG['seeds']['env'] + b, runs); design = str(n)
            else:
                mode = name.split('_')[1]; eta_opt, t = adaptive_best(b, rho, mode)
                if t is None: continue
                res = deploy_adaptive(b, t, CONFIG['seeds']['env'] + 1000 + b, runs, mode); design = f'posterior threshold {t:.3f}'
            hh = [wilson(r[4], r[3]) for r in res]
            rows.append(dict(budget=b, learner=name, design=design, eta_predicted_exact=eta_opt,
                             gain_worst_fresh=min(r[0] for r in res) / G.max(), harm_worst_fresh=max(r[1] for r in res),
                             harm_wilson_hi=max(v[1] for v in hh), harm_wilson_lo=max(v[0] for v in hh),
                             mean_spend=float(np.mean([r[2] for r in res])), runs_per_world=runs,
                             exceeds_rho=bool(max(r[1] for r in res) > rho)))
    write('fl_fresh_comparison.csv', rows); return rows


def figures():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    rd = lambda n: list(csv.DictReader(open(os.path.join(OUT, n))))
    cur, fr = rd('fl_bound_curve.csv'), rd('fl_frontiers.csv')
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot([float(r['joint']) for r in cur], [float(r['eta']) for r in cur], 'k-', label='joint bound (Thm 1)')
    ax.plot([float(r['strongest_pair']) for r in cur], [float(r['eta']) for r in cur], 'k:', label='strongest pairwise bound')
    ax.step([float(r['budget']) for r in fr], [float(r['adaptive_exact']) for r in fr], 'o-', ms=3, label='exact adaptive optimum')
    ax.step([float(r['budget']) for r in fr], [float(r['nonadaptive_exact']) for r in fr], 's--', ms=3, label='best nonadaptive design')
    try:
        fe = rd('fl_fresh_comparison.csv')
        for nm, mk, col in (('nonadaptive', 'x', 'g'), ('adaptive_ig', '+', 'm'), ('adaptive_dd', '^', 'r')):
            rr = [r for r in fe if r['learner'] == nm]
            ax.plot([float(r['budget']) for r in rr], [float(r['gain_worst_fresh']) for r in rr], mk, color=col, ms=3.5, label=f'{nm} learner (env rollouts)')
    except FileNotFoundError: pass
    ax.set_xlabel('protected-evidence budget (environment steps)'); ax.set_ylabel('worst-world oracle-gain fraction $\\eta$ (harm ≤ 5%)')
    ax.legend(fontsize=5.5); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_frozenlake.pdf'))
    est = rd('fl_estimated_bound.csv'); fig, ax = plt.subplots(figsize=(3.2, 2.3))
    ax.semilogx([int(r['N']) for r in est], [float(r['median_fraction_retained']) for r in est], 'o-')
    ax.axhline(1, color='gray', lw=.5); ax.set_xlabel('labelled resets per world and probe $N$'); ax.set_ylabel('median estimated / known-law bound')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_frozenlake_estimated.pdf'))


if __name__ == '__main__':
    print('routes', {k: len(v) for k, v in ROUTE.items()}, 'probe costs', PROBE_COST)
    gain, harm, expo, G = bank_arrays(); print(gain.round(3), G)
    cost = PROBE_COST.astype(float); info = true_info(); rho = CONFIG['rho']
    print('bound .8', bound(info, cost, .8, rho))
    headline(); estimated_study(); threshold_grid(); fresh_comparison(); figures()
