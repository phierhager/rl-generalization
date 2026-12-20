# Estimate lower bounds on decision time from protected probe logs

The joint query-charge method uses the ability of each protected query to distinguish competing laws. This development comparison measures how many recorded outcomes are needed before the time bound retains its ability to rule out tight deadlines. Use the same supplied candidate gains, harms and exposures as the earlier exact calculations. Treat only the probe probabilities as unknown. [Supplied-law comparison](OFFLINE_JOINT_PROBE_CHARGE.md)

For every law and query take simultaneous two-sided exact binomial intervals, sharing 5% error over the endpoints in one log panel. A Bernoulli divergence is jointly convex in the two probabilities. Its maximum on the rectangle of allowed probabilities is attained at a corner. Substitute the maximum divergence divided by the query's charge into the joint information inequalities. This enlarges the set of allowable release distributions and gives an optimistic lower bound on required charge on the common confidence event. When any query has an unbounded divergence for an ordered pair, that pair imposes no charge constraint. The calculation uses common full support only when every interval excludes zero and one.

Use 64 fresh logged panels per sample count in the previously disclosed one-candidate, different-failures, exact-alias and two branching cases. Each panel has independently assigned Bernoulli outcomes from 16, 64, 256 or 1,024 protected resets per law and query. Use fixed seed 4865191, and score 80% and 90% oracle gain with both 5% harm constraints. Compare the interval result with the earlier exact-probability relaxation and with the same calculation using half-count-smoothed sample frequencies. At 256 resets, check whether the median calibrated lower bound retains at least half the exact-probability bound in each of the four distinguishable cases at both targets. Also report the share of logged panels that rule out the stated deadline. Use the largest integer deadline strictly below the exact information bound in the distinguishable cases and 64 interactions under exact aliasing. [Reproduction](wide_transfer/logged_probe_charge_development.py)

The assay supplies labeled protected trials for each declared law. In an unlabelled deployment problem, evidence about which alternative laws remain compatible and which outcomes those laws allow must come from the application's evidence sources. The measured cost is for the declared protected query interface and candidate bank.

## Results

At 256 logged resets per law and query, the interval rule retained at least half the supplied-law lower bound at both gain targets in one of the four distinguishable cases. The predeclared four-case target failed. At 1,024 resets it cleared half in two cases. In branching, the fitted frequencies gave a higher lower-bound estimate than the supplied-probability calculation on 60.94%–71.88% of the 256-reset panels. The comparison measures bias against the same information relaxation with known probabilities. [Complete results](wide_transfer/logged-probe-charge-development.csv)

| Disclosed case | Median fraction retained at 256 resets, 80% / 90% | Median fraction retained at 1,024 resets, 80% / 90% |
| --- | ---: | ---: |
| One candidate | 41.77% / 41.77% | 62.58% / 62.58% |
| Different failures | 53.09% / 53.09% | 71.40% / 71.40% |
| Branching, 12 decisions | 24.62% / 24.74% | 45.35% / 45.43% |
| Branching, 24 decisions | 24.57% / 24.71% | 45.34% / 46.04% |

Under exact aliasing, the median calibrated lower bound at 256 resets was 135.17 interactions for 80% gain and 152.06 for 90%. All 64 log panels ruled out a 64-interaction deadline at both targets. At 64 resets per law and query, no panel ruled it out. The lower bounds grow with evidence that the protected observations are nearly indistinguishable. The exact population calculation separately establishes the impossibility under the supplied alias law.

Some 16-reset branching cases stalled during the numerical refinement. The solver retains its strongest dual lower bound within the fixed iteration cap. Every recorded bound with simultaneous interval coverage stayed below the supplied-probability calculation up to the numerical check tolerance, and the earlier analytic table reproduced byte for byte. [Calibrated bound implementation](wide_transfer/joint_probe_charge.py)
