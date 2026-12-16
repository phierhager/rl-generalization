# Adjust a randomized policy contrast using its common public prefix

The two fitted pair models can agree on every command up to the first decisive event and give different terminal outcomes afterward. They share that public prefix by construction. Use complete protected resets, randomize the candidate assignment independently with probability one half, and obtain a frozen outcome forecast for each candidate from the public prefix before the first potentially different action. The forecasts use the previously fitted pair models. The assessment supplies the actual return for the one assigned policy, including its subsequent effects.

With assignment $A=1$ for joint fitting and $A=0$ for additive fitting, outcome $Y$ and forecasts $m_1(H),m_0(H)$ on the shared prefix $H$, estimate the return difference using

$$
m_1(H)-m_0(H) + 2A\bigl(Y-m_1(H)\bigr)-2(1-A)\bigl(Y-m_0(H)\bigr).
$$

Randomization and the common prefix give the correct mean effect even if both forecasts are wrong. The comparison baseline replaces each context forecast with the same constant prefit mean. This preserves the randomized adjustment for imbalanced assignments while isolating any gain from context-specific predictions. Poor forecasts can increase variance. Treat this calculation as an estimate for choosing which complete policy deserves further evidence; apply the existing independent full-policy checks for release.

Use engineering draw 2287599, with an additional preflight at 2287598 to exercise a successful spectrometry fit. Use fresh disclosed draws 2287600–2287611 in graph cut and spectrometry under stationary, dynamics and objective laws. Fit both models in stationary protected logs. At comparison sizes 8, 16, 32 and 48 use matched randomized outcomes and independently score both policies with 128 protected resets each in the current law. At 16 comparisons require a 15% reduction in aggregate squared error for the reference contrast, and no more than a five-point increase in worst directional sign-error rate across families. Count sign errors only when the independent contrast has magnitude at least five oracle points. Report score variance by law and whether the difference transfers across dynamics changes. [Implementation](wide_transfer/randomized_prefix_comparison.py)
