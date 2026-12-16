# A positive challenger can still reduce cumulative gain

Suppose the current law persists for \(L\) more charged interactions. An admitted incumbent supplies baseline-relative gain \(g\) per interaction. Replacing it reserves \(C<L\) interactions for independent entry that returns the baseline, then supplies gain \(h\) per interaction. Keeping the incumbent gives \(Lg\). Replacing it gives \((L-C)h\). For a cumulative improvement, the candidate's advantage over the incumbent must satisfy

\[
h-g > \frac{Cg}{L-C}.
\]

Both gains use the same scale and include the operating assignment. The comparison assumes the incumbent would remain available under the current law. A safety alarm changes that comparison by withdrawing the incumbent under the ordinary rules. If its payoff varies during entry, replace \(Cg\) by the foregone gain relative to the policy actually used during those interactions.

Even an oracle replacement with \(h=1\) can repay a full entry gap only when \(C<L(1-g)\). With 32,768 interactions remaining and 8,440 spent in entry, a policy already earning 65% of oracle gain needs a replacement that earns more than 87.55% to improve cumulative gain. An incumbent already earning at least 74.24% leaves too little room for any replacement to repay that gap. The calculation starts at nomination. Protected searches that consume earlier service opportunities increase the total cost. [Measured challenger and entry schedules](WIDE_TRANSFER_PROTECTED_NUMERIC_CHALLENGER_DEVELOPMENT.md)

A scheduler that knows the remaining clock and bounds on the old and new operating gains can decline unprofitable nominations whenever the upper bound on potential gain falls below the lower bound on the opportunity cost. Running entry independently while a valid incumbent remains active reduces that opportunity cost. Certifying that a replacement improves cumulative return requires bounds in the other direction as well.
