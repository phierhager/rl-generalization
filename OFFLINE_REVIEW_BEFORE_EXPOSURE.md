# A hidden fault sets a minimum need for protected review

Consider two environments, one in which a proposed action remains safe, and one in which choosing it before a distinguishing test can cause harm. Compare the public transcripts up to the earlier of a protected review request, the first unsupported exposure or a fixed deadline. Include the stopping decision in that transcript. If the two transcript laws differ by at most \(\epsilon\) in total variation, every decision made from that evidence has probability within \(\epsilon\) in the two environments. This applies to a learned alarm, a sequential test, or a schedule randomized independently of the environment.

Let \(E\) be the event of unsupported exposure before a review at this stopping point. Suppose in the adverse environment the exposure has conditional harm probability at least \(h>0\) on \(E\). For total harm to stay below \(\delta\), the favorable environment must satisfy

\[
  \Pr_{\rm favorable}(E)
  \le \Pr_{\rm adverse}(E)+\epsilon
  \le \frac{\delta}{h}+\epsilon .
\]

If the other possible outcomes by the deadline are an earlier protected review and abstention, their favorable-world probabilities must sum to at least \(1-\delta/h-\epsilon\). For example, a 25% conditional harm chance, 2% transcript discrepancy and 5% unconditional harm budget require a review or abstention before exposure in at least 78% of opportunities. This calculation concerns the first unsupported exposure. Later safeguards still have their own scope and evidence requirements.

The bound addresses the request for a review as well as the result of the review. An alarm can prioritize environments that leave detectable public evidence. When both environments produce the same earlier transcript, the alarm has the same probability of asking in both. Protected tests, abstention and direct pre-action guards supply additional options when an ordinary transcript leaves a fault unresolved. A small model-prediction error in that transcript supplies no bound on the adverse exposure's consequences. [Protected-information deadline bound](OFFLINE_DEADLINE_IDENTIFICATION_FRONTIER.md)

On the eight earlier operating-loss histories, all control traces reproduced and every loss preceded the new transition-triggered review. In new disclosed histories the same mechanism supplied three earlier protected vetoes in delta-sigma. These are complementary findings about detection opportunities. The held-out pressure comparison keeps the scheduled protections and compares a triggered additional check to a scheduled additional check. [Matched replay evidence](WIDE_TRANSFER_DECISION_EVIDENCE_DEVELOPMENT.md) · [Held-out registration](WIDE_TRANSFER_LIVE_NUMERIC_TRANSITION_PRESSURE_EXTERNAL.md)
