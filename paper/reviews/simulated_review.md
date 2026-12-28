# Simulated review: "Decision-Specific Identifiability and the Evidence Needed for Reliable Policy Release"

Panel: Reviewer 1 (theory), Reviewer 2 (RL/empirical), and the Area Chair meta-review.
Basis: main.tex, appendix.tex, experiments.py, gen/*.csv and gen/*.pdf, and the compiled main.pdf (8 pages). I did not re-run the code.

## Summary
The paper studies how much "protected evidence" (cost-weighted expected probe counts) a learner needs before it can release a non-retreat policy.

- **Setup.** There is a finite set of candidate worlds and a finite policy bank. A release is (η,ρ)-reliable if it gets an η-fraction of the oracle gain and keeps harm and conditional harm at most ρ in every world.
- **Theorem 1.** Wald's identity plus data processing give KL(q_i‖q_j) ≤ Σ_a n_ia·KL(P_ia‖P_ja) for all world pairs. Minimizing B subject to this and the reliability constraints is a convex program, which lower-bounds the budget.
- **Theorem 2 (regimes).** Evidence is free, impossible, or costly depending on whether a common good policy exists and whether worlds are aliased.
- **Theorem 3 (separation).** A "specialist" family has every proper subset of worlds sharing a safe policy, so pairwise bounds are 0. It has a closed-form bound that is positive for m < 1/ρ.
- **Experiments.**
  - A deterministic synthetic fixture (m=3, ρ=.05, B*=50.3/56.6).
  - Exact adaptive and nonadaptive optima, which sit about 2× above the bound.
  - Archived branching banks, with ratios of 1.6–2.5.
  - Summaries of controlled offline-RL "registered" studies, including admitted negative results.

## Strengths
- The paper is unusually honest. It lists non-claims, negative or inconclusive results, and a post-hoc planner.
- The core idea is clean. Reliability must hold jointly across all worlds, so pairwise analysis can say "no evidence needed" when evidence is needed. Figure 1 conveys this well.
- Theorem 1's proof route is standard and plausibly correct. The assumptions (A1–A4) are stated, and the paper says when each fails (world-dependent release kernels, state-carrying queries).
- The closed form in Theorem 3 matches two conic solvers (about 1e-8 relative difference) and the scaling data to <1e-4.
- The exact adaptive and nonadaptive optima are a useful way to quantify the relaxation gap.

## Weaknesses
1. **The theory is mostly a repackaging of existing tools.** The method is the standard Wald / change-of-measure / data-processing argument used for bandit and testing lower bounds (Lai–Robbins, Kaufmann et al. 2016, Garivier et al.), with a convex program on top. The authors disclaim a new proof technique, which is fair. What remains is a modelling contribution, and that is thin.
2. **The key object is a relaxation with a gap of about 2× on the paper's own fixtures.** Table 1 shows ratios of 1.6–2.5. The bound only requires pairwise KL constraints on the release laws; it does not require the q's to be implementable. No upper bound matches it. Thm 2(c) is purely qualitative ("finite B exists"). So "how much evidence is needed" is really "a number that is no more than about 2.5× too small on toy cases". There is no evidence on how the gap behaves as m, the bank size, or the horizon grows. The branching gap already grows from 2.0 to 2.5 with horizon at 80%.
3. **Probe laws are assumed known, common-support and independent.** The bound is a function of exact P_wa. A learner cannot know these, and if it did, the world would be nearly identified. The paper admits this in Discussion ("requires an additional upper bound on divergences"), but that is the whole practical problem. As written, the result is a statement about a Bayesian-style design problem with a fully specified world model, not about learning.
4. **The headline numbers (50.3 / 56.6 "interaction units") come from a hand-built synthetic fixture.** The parameters ρ=.05, p1=.15, p0=.5, κ=16 are chosen by the authors. The numbers carry no external meaning and are not comparable across settings. Calling the bank-of-specialists construction a "concrete counterexample" is fair, but it is a worst-case construction designed so that pairwise bounds are 0. Nothing shows that real world classes look like it.
5. **The offline-RL experiments (RQ4) are only loosely tied to the theorem.**
   - They concern identification, aliasing, and a post-hoc planner. They never compute Theorem 1's bound on those instances, or test whether any learner's evidence consumption approaches it.
   - Several results are cited to a "repository", "registered workflows" and "supplementary material" that a reader cannot inspect in the PDF. Examples are the 825 / 8,301 episodes, 25.66%, 0/1024, and 16/16 harmful.
   - The authors concede the planner is post-hoc and that the earlier confirmatory study missed both prespecified criteria. On Minari Inverted Pendulum, a trivial disagreement baseline beats the paper's method (Brier 0.1415 vs 0.1503).
   - The "16/16 harmful outside the model class" result is a statement about misspecification, not support for the theorem.
6. **The central claim is partly tautological as tested.** "The bound is positive when every subset shares a good policy" is proved, then confirmed on the fixture designed for that purpose. Figure 2(a) and Figure 2(b) are verifications of algebra, not experiments. The tradeoff figure (Fig. 3) shows that more probes help for a specific heuristic protocol.
7. **Overclaiming and loose language.**
   - "Decision-specific identifiability" in the title and the line "generalization is possible exactly when the evidence identifies the consequences" are stronger than what Theorem 2 gives. (c) is only qualitative and requires separability and an exposure floor.
   - "Quantitatively sharp" in the contribution sentence conflicts with "relaxation, not tight". The bound is exact only for the Theorem 3 family and only up to the relaxation gap elsewhere.
   - "No bound over fewer worlds is informative" is true only for pairwise and sub-collection bounds of this form.
8. **The guarantee is on expected harm, not high-probability harm.** A deployer typically needs per-deployment or w.h.p. harm control. The paper says "a separate argument is needed". The ρ-inflation remark is sketched only.
9. **Missing related work.**
   - Xiao et al. 2021, "On the Optimality of Batch Policy Optimization Algorithms". This is the closest instance-dependent offline-RL minimax / optimality work, and it is not discussed.
   - Buckman et al. 2020, "The Importance of Pessimism in Fixed-Dataset Policy Optimization". It is relevant to "retreat when uncertain" and to the failure outside the model class.
   - Thomas et al. 2019 (Science), "Preventing undesirable behavior of intelligent machines". It is relevant to the "No Solution Found" / Seldonian framing. Thomas et al. 2015 is cited, but the Science paper is the direct precedent for a safe, certified release of policy.
   - Also thin: Kaufmann–Cappé–Garivier 2016 (change-of-measure lower bounds with expected counts, which is essentially Thm 1), Garivier–Ménard–Stoltz, and Kallus–Zhou on confounding. These should be positioned explicitly, since Thm 1 is the same inequality they use.
10. **Anonymity and reproducibility.**
   - The text points to "the repository", "wide_transfer/adaptive_probe_columns.py", "OFFLINE_DEPLOYMENT_TAIL_DEVELOPMENT.md" and "registered reports". The appendix names repository paths, and the main text refers to "the underlying research program (hundreds of families...)". These identify a multi-paper project and may break double-blind rules if the repo is public. The links need to go to an anonymized artifact.
   - The AI Disclosure is long and says AI was used "substantially for ... mathematical drafting". Fine if the venue allows it, but it increases the burden on proof verification, and the claim "all theorems re-derived by the authors" cannot be checked.
11. **Formatting against ICML 2027 rules** (to be checked against the final style file).
   - The body is 8 pages, which is at the limit. The impact statement and the AI disclosure must be unnumbered and must not push the body past the limit. The logs show two overfull hboxes.
   - Figure 1 uses TikZ with very small text (\scriptsize at scale .62). Figures 2 and 3 are at .32\textwidth and will be unreadable in print.
   - The theorem numbering (Definition shares the Theorem counter) and the duplicated labels (fig:joint and fig:tight on one figure) are untidy.
   - The text is very dense. The paper needs the proof sketch in the body to be shorter and the intuition longer.

## Questions for authors
1. Can you give an upper bound within a constant factor on the Theorem 3 family, or at least show how the gap scales in m?
2. What is B* when the P_wa are only estimated, say with a confidence set on KL? Is there an analogue of Theorem 1 with that robustness?
3. Is there any instance from a standard benchmark, such as D4RL, Minari, or a real A/B system, where the bound is actually computed and compared to a learner's data use?
4. Is the relaxation tightened if the q_i are constrained to come from an actual adaptive tree (a convex hull of implementable q's)? How big is the gap if only the budget is relaxed?
5. How does the result change with high-probability harm control?

## Final-gate questions
1. **Novelty: what can I learn that I couldn't learn elsewhere?**
   - One new thing: pairwise world comparisons can give 0 while a joint program gives a positive budget, with a closed form for m specialists and a sharp m=1/ρ threshold.
   - The three-regime taxonomy is mostly implied by known aliasing and identifiability arguments.
   - The inequality itself is known from bandit lower-bound literature. The paper does not show that the joint coupling over reliable release distributions has been missed elsewhere. Novelty is modest.
2. **Correctness: why trust the math?**
   - The Wald + data-processing proof is standard, and the solver cross-checks are good evidence for the closed form.
   - The main risks are the technical conditions: the E[τ] integrability, the A3 requirement that the release kernel is world-independent, and the validity condition 2·KL(p1‖p0) ≥ KL(p0‖p1) in Thm 3(iii).
   - The proofs in the appendix were drafted with AI assistance. I could not verify them line by line, and a referee would want the dual certificate checked.
   - I would trust Theorem 1 and the numerics. I would trust the "sharpness" claims less.
3. **Significance for the broader ML community?**
   - Low to moderate. It is a conceptual message ("check the joint set, not pairs") on a toy, finite, known-law model. There is no algorithm, no estimated bound, and no benchmark. It may interest the safe offline RL and statistics subcommunities but it is not a result most ICML attendees would change practice over.
4. **Do experiments support the central claim?**
   - The theoretical claim, that joint > pairwise and that the bound is positive and scales as stated, is supported. This is by construction and by numerical verification of algebra.
   - The broader claim, that this governs real offline policy release, is not supported. The offline-RL results are controlled, post-hoc, include failed pre-registered criteria, and are not linked to B*.
5. **Under exactly what circumstances does the result cease to hold?**
   - The bound fails if the release or stopping rule depends on w (A3), if the initial evidence differs across worlds (A1, unless a KL(L_i‖L_j) term is added), or if resets are not independent (A2), for example with state-carrying queries.
   - It fails if the true world is outside 𝒲.
   - It fails if probe laws are not known and common-support. With disjoint support, the bound is vacuous because one query identifies the world.
   - It is only an expected-harm statement, not high-probability.
   - It is positive only if no common good policy exists (m·ρ < 1 in the family). For m ≥ 1/ρ it is 0.
   - It is not a sample-complexity result. It may be off by a factor of 2 or more, and nothing is known beyond the tested sizes.

## Scores
| Criterion | Score (1–4) |
|---|---|
| Soundness | 3 |
| Novelty | 2 |
| Significance | 2 |
| Clarity | 2 (dense, hard to follow, jargon-heavy) |

- **Overall (ICML, 1–6): R1 = 3 (weak reject), R2 = 2 (reject), AC = 3.**
- **Confidence:** 3/5 for the theory reviewer (I did not re-derive the appendix). 4/5 for the empirical reviewer.

## Meta-review (AC)
The paper is careful and honest, and Theorem 1 with the specialist separation is a correct, mildly interesting observation. The contribution is narrow, relying on a standard change-of-measure argument. It uses known laws and an untight relaxation, and its evidence is a synthetic fixture. The empirical section is loosely coupled to the theory. The recommendation is **weak reject**.

To raise it to borderline or accept, the authors would need:
- a matching upper bound or gap analysis;
- a version with estimated probe laws;
- at least one real instance where B* is computed and compared with a learner;
- repositioning against Kaufmann et al., Xiao et al., Buckman et al. and Thomas et al.;
- a clean anonymized artifact;
- a toned-down title and abstract.
