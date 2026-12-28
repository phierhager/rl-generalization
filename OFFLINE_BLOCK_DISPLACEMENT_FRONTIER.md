# Allocate protected reviews to measure larger policy changes

When a policy recombines several deviations, ordinary independent variation across blocks rarely produces the largest proposed change. Test how assigning the number of changed blocks directly affects the largest change that can be certified. Use exact payoff tables from four disclosed irreversible families, with six decisional blocks per episode. Supply the proposal and reference from a three-program bank so the comparison isolates evidence acquisition. The reference uses one pooled program, and the proposal chooses the best bank program for each public context. [Controlled implementation](wide_transfer/block_displacement_frontier_development.py)

For a review of size \(k\), draw a uniform subset of \(k\) out of six blocks and apply the proposal on that subset. The paired review shares the same context and grade realizations with the reference. Its gain is the sum of the changed-block payoff contrasts, minus a penalty in episodes with an injected joint fault. Four fixed environments have no such fault, have faults only at full displacement, have faults at five or six changes, or have fault probabilities close to 5%. The allocation observes its own fault and gain, with independent protected context and grade draws. Charge both complete rollouts, or 304 interactions per review pair. [Earlier tests of payoff interactions](OFFLINE_TERMINAL_PROGRAM_FACTORIZATION.md)

Compare independent half-probability block switches, equal review counts for sizes one through six, and targeting the largest unresolved size. A release needs positive simultaneous lower gain and a harm upper bound of at most 5%. Evaluate both bounds at common prespecified per-size sample counts with a union allocation over sizes and looks. This covers adaptive review selection in the fixed test law. At every evaluation budget, take the largest size with such a certificate. No monotonicity assumption connects sizes. The true frontier uses the available gain and harm for each mixture of exactly \(k\) substitutions.

| Payoff and fault law at 512 available review pairs | True maximum changed blocks | Largest-first exact frontier, of 192 | Mean largest-first pairs charged |
| --- | ---: | ---: | ---: |
| Additive with zero faults | 6 | 192 | 237.7 |
| Faults only at full displacement | 5 | 191 | 304.9 |
| Faults at five or six changes | 4 | 147 | 408.2 |
| Fault probabilities within the limit | 6 | 0 | 512.0 |

Neither comparison released a policy by 512 pairs. At 2,048 pairs, independent half-probability switches still averaged only 31.9 full-displacement observations. In the additive law, the largest-first rule selected all six changes on every draw and the two comparisons selected averages of 3.91 and 5.00. In the near-bound law, largest-first abstained on 186 draws at 2,048 pairs, while the independent and balanced allocations selected averages of 2.57 and 1.46 changes. Directed reviews save evidence when the desired decision is readily certifiable or falsifiable. Recruiting evidence for smaller improvements helps when the largest candidate remains close to the limit. No released size exceeded the true 5% harm probability in these simulated comparisons. The oracle covers the fixed program bank, and the evidence cost assumes matched protected rollouts. All 11,520 records reproduced byte for byte on draws 2310270–2310293. [Complete records](wide_transfer/block-displacement-frontier-development.csv)

## Keep a smaller policy change under review

On fresh draws 2310310–2310333, use every fourth review on the unresolved size nearest the midpoint between the certified size and the highest unresolved size. The other reviews target the largest unresolved size. Leave the confidence bounds unchanged. Evaluate one additional stress law in which three and four changes incur a 22% fault probability while five and six changes remain within 5%. This disables any assumption that risk increases with the number of changes. [Acquisition rule](wide_transfer/hedged_block_displacement_development.py)

In the near-bound law at 1,024 pairs, the reserved reviews released a positive policy in 95 of 192 cases, versus three for largest-first, 89 for independent switches, and zero for balanced counts. Mean gain was 10.19 points with reserved reviews and 0.47 with largest-first. Five reserved-review releases reached the true highest size. On the additive law both targeted rules reached the exact frontier in every case by 512 pairs, with mean costs of 310.7 and 239.3 pairs respectively. In the nonmonotone law at 2,048 pairs, reserved reviews released 90 policies with 7.40 points of mean gain. Largest-first released 64 with 7.68 points of mean gain. No released size violated the true harm bound or had nonpositive expected gain in these simulations. All 19,200 records reproduced exactly. [Fresh allocation comparison](wide_transfer/hedged-block-displacement-development.csv)

## The cost of certifying a policy near the harm limit

Even with independent direct fault measurements from a single policy, distinguishing 4% risk from a 5% threshold requires substantial data. Data processing applied to the binary release decision gives

\[
n\,D_{\mathrm{Bern}}(0.04\|0.05) \ge D_{\mathrm{Bern}}(0.80\|0.05)
\]

for 80% true release with at most 5% false release at the harm boundary. The lower bound is 1,693 samples. The exact nonrandomized binomial test needs 2,698. At the per-look risk tail used above, that test needs 8,557 samples, and its power at 1,024 is 1.22%. These calculations concern direct measurements of one unchanged policy and only its harm gate. Smaller changes can be certified earlier when they have wider harm margins. Additional structure can improve the sample budget if it gives independently checkable information about the relevant fault. [Risk-gate implementation](wide_transfer/block_displacement_frontier_development.py)
