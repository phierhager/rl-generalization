# Serialized histories can make repeat evidence vanish

In the native tile test, the reading includes the ordered spawn and move history for the current board. The opening has 960 ordered two-spawn histories and 480 distinct boards. The native arrivals place a 2 or a 4 with probabilities 0.9 and 0.1, with location uniform over open cells. Three independent boards begin in each protected source episode. [Held-out tile experiment](WIDE_TRANSFER_LIVE_REPLICATED_SCOPE_TRANSFER_EXTERNAL_RESULTS.md)

For an opening history with one-board probability \(p\), its probability of appearing in a logged episode is \(q=1-(1-p)^3\). If the expansion needs at least two separate episodes in each fold of \(m\) episodes, the probability the opening qualifies is

\[
\left[1-(1-q)^m-mq(1-q)^{m-1}\right]^2.
\]

Summing these probabilities over the native opening distribution yields 0.141 recurring initial readings in expectation with 48 source episodes. Recording the canonical opening board gives 0.835 under the same recurrence rule. At 96 source episodes the corresponding expectations are 1.723 and 7.591. These counts measure the recurrence requirement before the original vocabulary cap is applied.

For later moves, stringing together fixed spawn outcomes multiplies an upper bound on the probability of an exact history even when the agent chooses the moves adaptively. At the second opportunity the largest one-board history probability is at most \((0.9^2/(16\cdot15))(0.9/14)\). Subsequent spawns further reduce the bound. If \(q_w\) is the episode incidence of a given history \(w\) at an opportunity, then \(\sum_w q_w\le3\) and the chance of two appearances in a fold is at most \(\binom{m}{2}q_w^2\). Combining the folds bounds the expected recurring count by \(3\binom{m}{2}^2\max_w q_w^3\). With 48 source episodes, fewer than 0.000064 later exact histories recur in expectation over all five later opportunities. [Exact initial counts and later bounds](wide_transfer/native-tile-reading-recurrence.csv) · [Reproduction](wide_transfer/native_tile_reading_recurrence.py)

The verified live experiment ran 14,336 wider fits in native tile control and added zero readings. Exact history recurrence was scarce even though training episodes returned positive gain. The calculation identifies a coverage mechanism distinct from a weak terminal-return fit. Grouping decision-equivalent histories can raise recurrence. Using those groups for live decisions requires evidence that they preserve the relevant payoffs and safety consequences. [Verified live fits and safety](WIDE_TRANSFER_LIVE_REPLICATED_SCOPE_TRANSFER_EXTERNAL_RESULTS.md)
