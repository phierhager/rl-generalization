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
    if prob.status == 'infeasible':
        return np.inf
    if prob.status not in ('optimal', 'optimal_inaccurate') or B.value is None:
        raise RuntimeError(f'joint bound solver failed: {prob.status}')
    return max(0., float(B.value))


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
    """Best deterministic allocation and its optimal release rule (not a lottery over allocations)."""
    gain, harm, expo, G = bank_arrays(); s = probe_laws(); best = (0., None, None)
    for n in itertools.product(*(range(budget // int(c) + 1) for c in PROBE_COST)):
        if not 0 <= budget - int(PROBE_COST @ n) < min(PROBE_COST) or sum(n) == 0: continue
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
                             valid_coverage=float(np.mean(vals <= exact[eta] + 1e-6)), panels=panels,
                             calibration_steps_per_world=int(N * PROBE_COST.sum()), calibration_steps_total=int(M * N * PROBE_COST.sum())))
    write('fl_estimated_bound.csv', rows); return rows


# ---------------------------------------------------------------- 3. learners deployed on gymnasium
def deploy_nonadaptive(design, env_seed, runs):
    """Run the optimal nonadaptive learner on real env rollouts in each world; returns per-world gain/harm/spend."""
    eta, n, (outs, rel) = design; index = {x: i for i, x in enumerate(outs)}; rng = np.random.default_rng(env_seed)
    res = []
    for w in range(M):
        env = HazardEnv(w, int(rng.integers(1 << 31))); g = h = e = spent = 0
        for _ in range(runs):
            x = []
            for k in range(M):
                cnt = 0
                for _ in range(n[k]):
                    st, _, fell = run_route(env, k, True); spent += st; cnt += fell
                x.append(cnt)
            p = rel[index[tuple(x)]]; pol = int(rng.choice(M + 1, p=p / p.sum()))
            if pol:
                _, rew, fell = run_route(env, pol - 1, False); g += rew; h += fell; e += 1
        res.append((g / runs, h / runs, spent / runs, runs, int(h), int(e)))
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
        hc = max(q[w] @ (harm[w] - rho * expo[w]) for w in range(M))
        # both harm constraints of the theorem: unconditional q.h <= rho AND conditional q.(h - rho e) <= 0
        if hv <= rho + 1e-12 and hc <= 1e-12 and eta > best[0]: best = (eta, t)
    return best


# ---------------------------------------------------------------- exact adaptive optimum: export and execute
def exact_adaptive_policy(budget, rho=None, tolerance=1e-8):
    """Re-run the certified column-generation solver but keep every deterministic decision rule and the optimal
    mixture weights, so that the optimal protocol can be executed in the environment.  Each rule is either
    ('fixed', policy) or ('tree', action) with action[state] < P meaning 'release policy action[state]' and
    action[state] = P + k meaning 'run probe k'.  Returns (eta, weights, rules, histories, release_by_rule)."""
    from scipy.special import logsumexp  # noqa: F401  (imported for parity with the solver module)
    from wide_transfer.adaptive_probe_columns import ProtectedHistories
    from wide_transfer.decision_separation import Alternatives
    from wide_transfer.protected_decision_frontier import Probe
    rho = rho or CONFIG['rho']; gain, harm, expo, G = bank_arrays(); s = probe_laws()
    alt = Alternatives(gain, harm, expo, G)
    probes = tuple(Probe(int(PROBE_COST[k]), np.column_stack((s[:, k], 1 - s[:, k]))) for k in range(M))
    worlds, P = gain.shape
    rows, limits = alt.constraints(rho, conditional=True); law = np.arange(len(rows)) % worlds
    target = np.r_[np.zeros(len(rows) - worlds), alt.oracle_gain]
    blocked = alt.excluded_releases(rho, conditional=True).any(axis=0)
    H = ProtectedHistories(probes, worlds, int(budget))
    rules, releases, columns = [], [], []
    for pol in np.flatnonzero(~blocked):
        r = np.zeros((worlds, P)); r[:, pol] = 1.; rules.append(('fixed', int(pol))); releases.append(r)
        columns.append(rows[:, pol])
    upper = 1.
    for _ in range(250):
        res = linprog(np.r_[np.zeros(len(columns)), -1.], A_ub=np.column_stack((*columns, target)), b_ub=limits,
                      A_eq=[np.r_[np.ones(len(columns)), 0.]], b_eq=[1.], bounds=(0., 1.), method='highs',
                      options={'dual_feasibility_tolerance': 1e-9, 'primal_feasibility_tolerance': 1e-9})
        if not res.success:
            raise RuntimeError(f'exported-policy LP failed: {res.message}')
        lower = float(res.x[-1])
        if upper - lower <= tolerance: break
        dual = np.maximum(-res.ineqlin.marginals, 0.); by_world = np.zeros((worlds, P))
        np.add.at(by_world, law, -rows * dual[:, None])
        value, release, action = _best_rule_with_actions(H, by_world, blocked)
        if dual @ target > 0.: upper = min(upper, float((dual @ limits + value) / (dual @ target)))
        rules.append(('tree', action)); releases.append(release); columns.append(np.sum(rows * release[law], axis=1))
    else:
        raise RuntimeError('exported-policy solver did not close the duality gap')
    wts = np.maximum(res.x[:-1], 0.); wts /= wts.sum()
    if len(wts) != len(releases):
        raise RuntimeError('policy export has inconsistent rule and weight counts')
    q = exact_policy_release(wts, releases)
    if (not np.allclose(q.sum(axis=1), 1., atol=1e-8, rtol=0.)
            or np.any(np.sum(q * harm, axis=1) > rho + 1e-8)
            or np.any(np.sum(q * (harm - rho * expo), axis=1) > 1e-8)
            or np.any(np.sum(q * gain, axis=1) < lower * G - 1e-8)):
        raise RuntimeError('exported protocol does not reproduce the certified constraints')
    return lower, wts, rules, H, releases


def _best_rule_with_actions(H, reward, blocked):
    """Identical to ProtectedHistories.best_rule but also returns the per-state action array."""
    P = reward.shape[1]; terminal = H.density @ reward; terminal[:, blocked] = -np.inf
    value = np.zeros(len(terminal)); action = np.zeros(len(terminal), dtype=int)
    for states in reversed(H.states):
        query = []
        for span in H.spans:
            child = H.children[states, span]
            est = (value[child] * H.predictive[states, span]).sum(axis=1)
            query.append(np.where(child[:, 0] < 0, -np.inf, est))
        opts = np.column_stack((terminal[states], *query)); value[states] = opts.max(1); action[states] = opts.argmax(1)
    reach = np.zeros(len(action)); reach[0] = 1.; release = np.zeros_like(reward)
    for states in H.states:
        done = states[action[states] < P]
        np.add.at(release.T, action[done], reach[done, None] * H.density[done])
        for k, span in enumerate(H.spans):
            ch = states[action[states] == P + k]
            np.add.at(reach, H.children[ch, span].ravel(), (reach[ch, None] * H.predictive[ch, span]).ravel())
    return float(value[0]), release, action


def exact_policy_release(wts, releases):
    """Exact per-world release distribution of the exported mixture (checked against the constraints)."""
    return sum(w * r for w, r in zip(wts, releases)) / sum(wts)


def deploy_exact_adaptive(budget, env_seed, runs, design_rho=None, design=None):
    eta, wts, rules, H, releases = design if design is not None else exact_adaptive_policy(budget, design_rho)
    rng = np.random.default_rng(env_seed); res = []
    P = M + 1
    for w in range(M):
        env = HazardEnv(w, int(rng.integers(1 << 31))); g = h = e = spent_tot = 0
        for _ in range(runs):
            kind, rule = rules[int(rng.choice(len(wts), p=wts))]  # world-independent randomisation (A3)
            if kind == 'fixed': pol = rule; spent = 0
            else:
                st, spent = 0, 0
                while rule[st] >= P:
                    k = int(rule[st] - P); steps, _, fell = run_route(env, k, True); spent += steps
                    st = int(H.children[st, H.spans[k].start + (0 if fell else 1)])  # column 0 = fall, 1 = no fall
                    if st < 0 or spent > budget:
                        raise RuntimeError('exported policy exceeded its hard budget')
                pol = int(rule[st])
            spent_tot += spent
            if pol:
                _, rew, fell = run_route(env, pol - 1, False); g += rew; h += fell; e += 1
        res.append((g / runs, h / runs, spent_tot / runs, runs, int(h), int(e)))
    return eta, res


def deploy_adaptive(budget, t, env_seed, runs, mode='ig'):
    s = probe_laws(); rng = np.random.default_rng(env_seed); res = []
    for w in range(M):
        env = HazardEnv(w, int(rng.integers(1 << 31))); g = h = e = spent_tot = 0
        for _ in range(runs):
            n = [0] * M; x = [0] * M; spent = 0
            while True:
                act, arg = decide(tuple(n), tuple(x), spent, budget, t, s, mode)
                if act == 'probe':
                    st, _, fell = run_route(env, arg, True); spent += st; n[arg] += 1; x[arg] += int(fell)
                else: break
            spent_tot += spent
            if act == 'release':
                _, rew, fell = run_route(env, arg - 1, False); g += rew; h += fell; e += 1
        res.append((g / runs, h / runs, spent_tot / runs, runs, int(h), int(e)))
    return res


def exact_release_metrics(q):
    gain, harm, expo, G = bank_arrays(); rho = CONFIG['rho']
    eta = min(q[w] @ gain[w] / G[w] for w in range(M))
    unc = max(q[w] @ harm[w] for w in range(M))
    cond = max((q[w] @ harm[w]) / max(q[w] @ expo[w], 1e-15) for w in range(M))
    return eta, unc, cond


def fresh_comparison(budget_list=(9, 15, 18, 21, 27, 36), runs=2000):
    """Every learner: exact predicted worst-world gain / unconditional harm / conditional harm, then fresh rollouts
    (2,000 episodes per world, seeds disjoint from design) with exposure counts and Wilson intervals."""
    rho = CONFIG['rho']; gain, harm, expo, G = bank_arrays(); rows = []
    for b in budget_list:
        for name in ('exact_adaptive', 'nonadaptive', 'adaptive_ig', 'adaptive_dd'):
            seed = CONFIG['seeds']['env'] + {'exact_adaptive': 3000, 'nonadaptive': 0, 'adaptive_ig': 1000, 'adaptive_dd': 2000}[name] + b
            if name == 'exact_adaptive':
                eta_opt, wts, rules, H, rel = exact_adaptive_policy(b)
                q = exact_policy_release(wts, rel); _, res = deploy_exact_adaptive(b, seed, runs)
                design = f'mixture of {int((wts > 1e-9).sum())} decision rules'
            elif name == 'nonadaptive':
                eta_opt, n, rel = nonadaptive_best(rho, b)
                if n is None: continue
                outs, R = rel; s_ = probe_laws()
                like = np.array([[np.prod([binom.pmf(x[k], n[k], s_[w, k]) for k in range(M)]) for x in outs] for w in range(M)])
                q = like @ (R / R.sum(1, keepdims=True)); res = deploy_nonadaptive((eta_opt, n, rel), seed, runs); design = str(n)
            else:
                mode = name.split('_')[1]; eta_opt, t = adaptive_best(b, rho, mode)
                if t is None:
                    rows.append(dict(budget=b, learner=name, design='no threshold satisfies both harm constraints',
                                     eta_exact=0., harm_exact=0., cond_harm_exact=0.)); continue
                q, _ = adaptive_exact_eval(b, t, mode); res = deploy_adaptive(b, t, seed, runs, mode)
                design = f'posterior threshold {t:.3f}'
            e_eta, e_unc, e_cond = exact_release_metrics(q)
            hh = [wilson(r[4], r[3]) for r in res]; ch = [wilson(r[4], r[5]) if r[5] else (0., 1.) for r in res]
            rows.append(dict(budget=b, learner=name, design=design, eta_exact=e_eta, harm_exact=e_unc, cond_harm_exact=e_cond,
                             gain_worst_fresh=min(r[0] for r in res) / G.max(), harm_worst_fresh=max(r[1] for r in res),
                             harm_wilson_lo=max(v[0] for v in hh), harm_wilson_hi=max(v[1] for v in hh),
                             cond_harm_worst_fresh=max(r[4] / r[5] if r[5] else 0. for r in res),
                             cond_harm_wilson_lo=max(v[0] for v in ch), cond_harm_wilson_hi=max(v[1] for v in ch),
                             min_exposures=min(r[5] for r in res), mean_spend=float(np.mean([r[2] for r in res])),
                             runs_per_world=runs, fresh_exceeds_rho=bool(max(r[1] for r in res) > rho or
                                                                       max(r[4] / r[5] if r[5] else 0. for r in res) > rho)))
    keys = list(max(rows, key=len)); write('fl_fresh_comparison.csv', [{k: r.get(k, '') for k in keys} for r in rows]); return rows


def figures():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
    rd = lambda n: list(csv.DictReader(open(os.path.join(OUT, n))))
    cur, fr = rd('fl_bound_curve.csv'), rd('fl_frontiers.csv')
    fig, ax = plt.subplots(figsize=(3.3, 3.3))
    ax.plot([float(r['joint']) for r in cur], [float(r['eta']) for r in cur], 'k-', lw=1.5, label='Joint bound')
    ax.plot([float(r['joint_ceil']) for r in cur], [float(r['eta']) for r in cur], color='0.5', lw=1, ls='-.', label='Integer ceiling')
    ax.plot([float(r['strongest_pair']) for r in cur], [float(r['eta']) for r in cur], 'k:', label='Pairwise bound')
    ax.step([float(r['budget']) for r in fr], [float(r['adaptive_exact']) for r in fr], '-', where='post', color='C0', label='Adaptive optimum')
    ax.step([float(r['budget']) for r in fr], [float(r['nonadaptive_exact']) for r in fr], '--', where='post', color='C2', label='Fixed allocation')
    try:
        mix = rd('fl_randomized_fixed.csv')
        ax.step([float(r['budget']) for r in mix], [float(r['randomized_fixed']) for r in mix], '--', where='post', color='C1', label='Schedule lottery')
    except FileNotFoundError: pass
    try:
        fe = [r for r in rd('fl_fresh_comparison.csv') if r.get('gain_worst_fresh')]
        for nm, mk, col, lab in (('exact_adaptive', 'o', 'C0', 'Adaptive rollouts'), ('nonadaptive', 's', 'C2', 'Allocation rollouts'),
                                 ('adaptive_ig', '+', 'C4', 'Info-gain rollouts'), ('adaptive_dd', 'x', 'C3', 'Decision-directed rollouts')):
            rr = [r for r in fe if r['learner'] == nm]
            if rr: ax.plot([float(r['budget']) for r in rr], [float(r['gain_worst_fresh']) for r in rr], mk, color=col, ms=4, mfc='none', label=lab)
    except FileNotFoundError: pass
    ax.set_xlim(0, 40); ax.set_ylim(0, 1.02)
    ax.set_xlabel('protected-evidence budget (env. steps)'); ax.set_ylabel('worst-world gain fraction $\\eta$')
    ax.legend(loc='upper center', bbox_to_anchor=(.45, -.2), ncol=2, frameon=False, fontsize=7.3); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_frozenlake.pdf'))
    est = rd('fl_estimated_bound.csv'); fig, ax = plt.subplots(figsize=(3.2, 2.1))
    ax.semilogx([int(r['N']) for r in est], [float(r['median_fraction_retained']) for r in est], 'o-', label='median')
    ax.semilogx([int(r['N']) for r in est], [float(r['q10']) / float(r['exact_bound']) for r in est], 's--', ms=3, label='10% quantile')
    ax.axhline(1, color='gray', lw=.5); ax.set_ylim(0, 1.05); ax.legend()
    ax.set_xlabel('calibration resets per world and probe $N$'); ax.set_ylabel('estimated / known-law bound')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_frozenlake_estimated.pdf'))


if __name__ == '__main__':
    print('routes', {k: len(v) for k, v in ROUTE.items()}, 'probe costs', PROBE_COST)
    gain, harm, expo, G = bank_arrays(); print(gain.round(3), G)
    cost = PROBE_COST.astype(float); info = true_info(); rho = CONFIG['rho']
    print('bound .8', bound(info, cost, .8, rho))
    if '--fresh-only' not in sys.argv: headline(); estimated_study(); threshold_grid()
    fresh_comparison(); figures()
