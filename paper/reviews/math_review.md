# Adversarial mathematical review (Sections 3–4 of main.tex; Appendices A, B, D)

Scope: Lemma 1, Thm 1, Prop 1, Thm 2(a)(b)(c), Thm 3(i)–(iv). Scratch code: `/tmp/mr/chk.py`, `/tmp/mr/chk2.py` (direct, un-symmetrised cvxpy/Clarabel program with full q_w, n_wa, all ordered-pair KL constraints; paper files untouched).

**Bottom line.** The core mathematics is correct. I found no fatal error. Lemma 1, Thm 1 and Thm 3(iii) (closed form) are right, and the Step-4 monotonicity is true, though its proof has a gap. There are real problems with theorem *statements* and with overclaiming prose: Prop 1 is false as stated for disjoint-support probes, Thm 3 lacks `p∈(0,1)`, the "sharp threshold" language is wrong for η>1−2ρ, and "quantitatively sharp" is not supported.

## Numerical checks performed
| Check | Result |
|---|---|
| Direct convex program vs closed form, ρ=.05, p1=.15, p0=.5, κ=16, m=3..19, η∈{.3,.8,.9} | max rel. err 4.6e-5 (m=19, η=.3, where the value is 0.003; Clarabel warns "inaccurate" on some instances). m=3: 50.3176 / 56.6073 (η=.8/.9), matching the paper. **Closed form confirmed.** |
| F(θ)=ψ(θ)/(1−2θ) decreasing | Checked on a 2000-point grid for every m=3..59 over all θ∈(0,1/m): strictly decreasing every time, so also for ρ≥1/6 |
| My re-derivation of ψ' | ψ' = −(m/(m−1))L − (1−mθ)/((m−1)θ(1−θ)) with L=ln((1−θ)/((m−1)θ)). Hence −ψ'/ψ = m/(1−mθ) + 1/(θ(1−θ)L), **exactly the paper's formula** (finite-difference check, 0 mismatches for m=3..59) |
| α=KL(.15‖.5)=0.27044, β=KL(.5‖.15)=0.33667 | (m−1)α ≥ β holds for m=3 (0.541 ≥ 0.337) and hence for all m≥3 |
| ρ∈[1/6,1/3), m<1/ρ: (ρ,m)=(.2,3),(.2,4),(.3,3),(.17,5) | closed form matches the direct program to <1e-6, so Thm 3(iii) is true there, but the printed proof does not cover it (issue 5) |
| Condition 2α≥β violated (p1=.01, p0=.4, m=3, η=.5, ρ=.05) | direct 14.48 < closed form 18.53, so the closed form is then only an upper bound. The stated side-condition is genuinely needed. It is fine for m≥4 (9.5347 = 9.5347) |
| m≥1/ρ but η>1−2/m (ρ=.05) | m=20: η=.9→0, η=.95→1.12; m=25: η=.92→0, η=.95→0.449, η=.99→4.56; **B*>0**. See issue 4 |
| m<1/ρ, η>1−2ρ (m=3, ρ=.05) | η=.92→64.7, η=.95→81.3 (formula (iii) does not cover this range) |
| m−1 subset of worlds (m=5, η=.9) | B*=0 ✓ |

## Issues

### 1. MAJOR — Proposition 1 ("B*=0 iff η ≤ η*(W,ρ)") is false without finite KL / common support
- Location: main.tex Prop. 1 (l.134–136); proof in app. A (l.16); contradicted by app. D "Disjoint supports" (l.53).
- Problem: the proof says "B*=0 ⇒ every n_ia=0". That presumes the infimum is attained. If some probe has P_ia ⊥ P_ja, then κ_a=∞ and any n_ia=ε>0 satisfies (1) for every q, at cost c_aε→0. So inf B = 0 for every feasible η, even η>η*(W,ρ). Appendix D concedes B*=0 there. The "if" direction is fine. With finite KLs, the feasible set is compact and lsc, so the infimum is attained and the proof is right.
- Consequences: Theorem 2(a)'s "in between costs at least B*" and the whole "free iff common policy" slogan (l.141) need the same hypothesis. The "Assumptions" paragraph (l.152) mentions full support only informally, outside the theorem statements.
- Fix: add "(A6) all KL(P_ia‖P_ja)<∞ (mutual absolute continuity)" to Assumption 1 and to Prop 1/Thm 3, or define B* as an attained minimum and state the result for finite KLs. Better still, for disjoint supports prove a non-trivial bound: the probability of ever using a must be bounded below by a function of the TV gap between q_i and q_j.

### 2. MAJOR — Theorem 3 hypotheses omit p0,p1∈(0,1) (finite α, β)
- Location: Thm 3 statement (l.144); app. B first line.
- Problem: only "p1≠p0" is assumed. If p1∈{0,1} or p0∈{0,1}, α or β is +∞ and Step 3 / the (m−1)α≥β condition are meaningless. (iii) is also invalid when p1=0 and p0>0 (β=∞, though α finite; probe j then identifies world j, a disjoint-support-type effect). (ii) relies on Prop 1, so issue 1 applies.
- Fix: assume p0,p1∈(0,1).

### 3. MAJOR (overclaim) — "positive and *quantitatively sharp*" (intro l.55) and "sharp threshold" (l.101, l.152, l.203)
- (a) The bound is not quantitatively sharp: the paper's own RQ3 shows exact adaptive optima 2.3–2.6× the bound on the 3-world bank (8 vs 3.14 raw; 9 vs 3.54 raw; the "factor about two" is relative to the *ceiled* bound 4, and the abstract-level wording "within a factor of about two" is generous). Only the *threshold m=1/ρ* and the *closed form of the relaxation* are exact. Say "exact" for the relaxation, not "sharp".
- (b) "Threshold is tight / sharp threshold m=1/ρ" holds only for η ≤ 1−2ρ. For m ≥ 1/ρ, a common release exists only up to η*(W,ρ)=1−2/m. For η>1−2/m, B*>0 (numerics above: m=20,η=.95 → 1.12; m=25,η=.99 → 4.56). Line 152 says "beyond it a uniform mixture is reliable and evidence is not needed", which is false for η>1−2/m. The threshold for *positivity at a fixed η* is m<2/(1−η) when η>1−2ρ. Thm 3(ii) with "every η∈(0,1]" and (iii)/(iv) with "η≤1−2ρ" are consistent, but the prose is not.
- (c) "no bound over fewer worlds is informative" (l.55) is literally true for bounds that use only the worlds in S (restricted problem has B=0 by (i)), but only for proper subsets in this family. Rephrase: "in this family, every proper subcollection of worlds has B*=0, so any bound derived from fewer worlds is vacuous".
- Fix: replace with "closed form for the relaxation, threshold sharp for η≤1−2ρ", and add the exact range for (iv).

### 4. MINOR — Thm 3(iv) is stated loosely
"for m ≥ 1/ρ … B*=0" holds only for η ≤ 1−2/m (and the paper's closed form stops at η≤1−2ρ). Fix: "B*(η)=0 for all η≤1−2/m; for η>1−2/m, B*>0".

### 5. MINOR (proof gap) — Thm 3 Step 4 proves monotonicity only for ρ<1/6
- Location: app. B l.31, "≥ m ≥ 3 > 2/(1−2θ) for θ<1/6 … (need ρ<1/6)".
- Problem: the theorem allows any 3≤m<1/ρ, which includes ρ∈[1/6,1/3) with m=3,4,5. The proof does not cover these. The theorem is nonetheless true there (numerics).
- Fix: use −ψ'/ψ ≥ m/(1−mθ) directly. Then −ψ'/ψ > 2/(1−2θ) ⇔ m(1−2θ) > 2(1−mθ) ⇔ m>2, for all θ<1/m. No restriction on ρ needed, so F'<0 on (0,1/m). Add a remark that c≤1 requires η≤1−2θ, which is why η≤1−2ρ is assumed.

### 6. MINOR — Lemma 1 wording / constants
- l.8: "max_a κ_a + 2/e" must be the max over *used* a (those with n_ia>0). Otherwise the `0·∞` convention is ambiguous. The bound E_P|log dP/dQ| ≤ KL + 2/e is correct (|x|=x+2x⁻; E_P[(log dQ/dP)⁺] ≤ E_P[dQ/dP]/e ≤ 1/e). The Fubini/Wald argument is correct: {τ≥t}∈F_{t−1}, A_t is F_{t−1}-measurable, and E_iτ ≤ B/c_min<∞ for **every** world, which A4 supplies. Mention that E_jτ<∞ is also used, so that the density Λ of the stopped history is a proper RN derivative under j.
- The Lemma should state "P_i^{(H_τ,U)} ≪ P_j^{(H_τ,U)}" explicitly (it follows from P_ia≪P_ja on used a).
- A1 (a common initial evidence law) is used but A1+A3 should state that "the same *kernel* for Z_0" means no query is made before Z_0 that depends on w.

### 7. MINOR — Theorem 2(c) proof constants and statement
- Hoeffding is two-sided: P(|p̂−p|≥δ/2) ≤ 2e^{−nδ²/2}. The proof writes "M e^{−nδ²/2}"; either M counts both sides or the constant should read 2M. Harmless.
- The consistent-class definition uses "within δ/2" (closed) and the failure event is "deviation ≥ δ/2"; consistent but write it explicitly.
- The conditional-harm argument is correct: P(C released) ≥ 1−ε_n multiplies a *negative* bracket, wrong-class mass ≤ ε_n contributes ≤ε_n, retreat contributes 0, and ē = e_min·η'G_w/Γ is justified because g_0=0 gives q_C^⊤g_w ≤ Γ(1−q_C(0)). Uniform in w since W is finite. I could not break the achievability proof.
- The statement is a sufficient condition that is not tight at ρ: η_∞(·) can be discontinuous in ρ (conditional constraint is bilinear). Example: one policy with g=1, h=ρ, e=1 gives η_∞(ρ)=1 but sup_{ρ'<ρ}η_∞(ρ')=0, yet every η<1 is achievable at ρ because misidentification can only trigger retreat. So "Three regimes" is not exhaustive: the gap (sup_{ρ'<ρ}η_∞(ρ'), η_∞(ρ)] is left open. Say so, or tighten.
- (b) "no budget suffices" is correct (aliased classes force q_i=q_j) but is really about an infinite budget under A1–A4; fine.

### 8. MINOR — Theorem 1 statement
- "Hence B ≥ B*" uses `B` for both the true max expected charge and the hard budget. Fine under A4, but say the bound is on max_w Σ_a c_a n_wa (expected, not worst-case) charge. A hard-budget protocol is a special case, so the comparison with exact adaptive optima in RQ3 is legitimate.
- The program should be stated with the convention 0·∞=0 and "finite KL" (issue 1).
- Intro l.58 cites Prop. 1 for "no common release has positive gain"; the correct reference is Thm 3(ii).

### 9. MINOR (reproducibility/consistency, not mathematical)
- `experiments.py` `closed_form()` hard-codes `m>=20 → 0` and returns the (iii) formula for any η, including η>1−2ρ where it is invalid (see numerics: η=.92, m=3 gives 64.7, not the formula's value). It also silently returns a wrong *over*-estimate if 2α<β and m=3.
- "two independent conic solvers" (Clarabel/SCS) solve the same cvxpy model, so this validates the solver, not the modelling or the symmetry reduction. My un-symmetrised check (all q_w, n_wa) is a better validation. Mention it for m=3..19, since app. D lists only one solver for m≥4.
- The `special_cases` "aliased" row is hard-coded as the string 'infeasible' (derived from an LP, not the program).

## Line-by-line verdicts

**Lemma 1.** Correct. Minor wording (issue 6).

**Theorem 1.** Correct as stated (with the 0·∞ convention). Data processing through a world-independent kernel is valid, and the program is convex. It needs A1–A4 plus common-support only to make the RHS finite; the inequality itself holds without it.

**Proposition 1.** *Not correct as stated.* The "iff" fails without finite KL (issue 1). The aliasing sentence is correct. It becomes correct once finite KL is assumed.

**Theorem 2.**
- (a) correct;
- (b) correct;
- (c) correct (constants slightly off, issue 7); it is a one-sided sufficient condition, not exhaustive.
- "Regimes" as a trichotomy is overstated (open gap at ρ).

**Theorem 3.**
- (i) correct.
- (ii) correct given finite KL (issues 1, 2). The proof (Σ ≤ mρΣ) is right.
- (iii) closed form **correct** (verified to 5e-5 relative for m=3..19, and also for ρ≥1/6); symmetrisation (Step 1), Step 2, the dual certificate (Step 3) and Step 4's ψ(θ), ψ'/ψ are all right. The proof of monotonicity is incomplete for ρ≥1/6 (issue 5), and the hypotheses need p∈(0,1) (issue 2); the condition 2α≥β is correctly stated and necessary (numerically violated ⇒ closed form is only an upper bound).
- (iv) true, but stated incompletely (issue 4).

**Main-text overclaims to fix:** "quantitatively sharp" (l.55); "sharp threshold" (l.101, l.203); "threshold is tight … evidence is not needed" (l.152) for η>1−2/m; "no bound over fewer worlds is informative" (l.55); "within a factor of about two" (RQ3; ratios to the raw bound are ≈2.5–2.6, 1.6–2.5 in Table 1 only after rounding up).
