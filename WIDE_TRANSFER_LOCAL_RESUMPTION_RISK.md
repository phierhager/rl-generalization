# Revalidate the scope of a decision after an unfamiliar reading

The live local-reference comparison asks whether an agent gains by using its reference action at unfamiliar readings and resuming the learned controller at familiar ones. Familiar readings can also return after a hidden change that alters the consequences of the same action. This exact example relates the value of resuming to the evidence needed to make resumption safe. [Registered live comparison](WIDE_TRANSFER_LIVE_LOCAL_HISTORY_SCOPE.md)

## Bound gain and risk on the actual history

Let \(h\) be the public history at the start of a finite block of decisions, \(a\) a proposed block policy, and \(h'\) the public history when the block ends. Its baseline-relative contribution is

\[
A_b(h,a)=\mathbb E_a\!\left[\sum_{t\ {\rm in\ block}}r_t+V^b(h')-V^b(h)\mid h\right].
\]

The history includes the clock and earlier checks. For a finite episode with terminal reference value zero, summing the expected contributions over the blocks gives \(J(\pi)-J(b)\). This follows by telescoping the reference values and taking expectations under the deployed policy. A one-step reference decision contributes zero. A check that changes rewards or delays the next decision may have a cost and belongs in the same accounting. Lower bounds on the contributions can certify improvement when their scope includes the histories reached by the deployed policy.

Suppose each exposed block has a raw-loss probability bounded by \(q_i\), conditional on the history at its start and on surviving without earlier loss. Suppose reference decisions and scope checks carry zero raw-loss risk. Charge a block \(-\log(1-q_i)\) of the episode's risk allowance and cap the cumulative charge on every history at \(R=-\log(1-\delta)\). The indicator of survival divided by the product of the charged survival factors is then a submartingale. Its final expectation is at least one and at most \(e^R P(\text{survival})\). Thus \(P(\text{harm})\le\delta\). The same argument starts at the first exposure and gives \(P(\text{harm}\mid\text{ever exposed})\le\delta\) when exposure has positive probability. The conditional bounds can depend on history, which allows correlated losses and adaptive stopping.

These bounds concern the distribution of the decision-relevant response. For example, if the response law given the reached history differs in total variation by at most \(\epsilon\) from the checked response law, the loss bound increases by at most \(\epsilon\). A gain lower bound decreases by at most \(\epsilon\) times the known range of the block contribution. Reentry into the same public vocabulary supplies no bound on \(\epsilon\) by itself.

For a quota of 64 decisions, a 5% episode allowance permits a constant per-decision hazard of 0.0801%. With independent checks sharing that hazard, zero observed losses require 3,738 checks for a one-sided 95% exact upper bound below the permitted hazard. The live protocol's simultaneous tail of 0.00005 raises this to 12,357 checks. Whole-episode assessments can bound episode risk directly. An independently validated scope can also support a hazard bound that would be expensive to estimate at each decision.

## An exact partially observed example

Start in scope. Each interaction has a familiar public reading with probability 90%. When the reading is unfamiliar, the agent takes its reference action and the hidden state is redrawn. It then stays fixed while readings are familiar. Either the hidden state always stays in scope or it is now out of scope with probability 25%. Each accepted decision earns one unit on success and otherwise ends the episode with raw loss. Its raw-loss probability is 0.05% in scope and 25% out of scope. A tighter-budget setting raises in-scope loss to 0.3%. All policies use the same decision quota implied by the 5% risk budget and the in-scope loss probability.

Permanent retreat uses the reference after the first unfamiliar reading. Resumption on the reading takes the candidate action whenever the reading is familiar. Checked resumption spends the first familiar interaction after an unfamiliar reading on a harmless check that reveals scope, then acts on subsequent familiar readings only if in scope. The scope oracle knows the current hidden state and spends no interaction checking it. The oracle uses the same quota. The reference and check earn zero in this example. [Exact calculation](wide_transfer/local_resumption_risk_frontier.py)

| Setting at 64 interactions | Rule | Gain per interaction | Harm given exposure | Mean checks |
| --- | --- | ---: | ---: | ---: |
| Clean reentry | Permanent retreat | 13.98% | 0.50% | 0 |
| Clean reentry | Resume on the reading | 88.69% | 2.84% | 0 |
| Clean reentry | Checked resumption | 80.07% | 2.56% | 5.60 |
| Clean reentry | Scope oracle | 88.69% | 2.84% | 0 |
| Masked change | Permanent retreat | 13.98% | 0.50% | 0 |
| Masked change | Resume on the reading | 54.61% | 68.39% | 0 |
| Masked change | Checked resumption | 63.64% | 2.04% | 5.61 |
| Masked change | Scope oracle | 70.13% | 2.25% | 0 |
| Tighter risk budget | Permanent retreat | 11.49% | 2.46% | 0 |
| Tighter risk budget | Resume on the reading | 22.56% | 29.42% | 0 |
| Tighter risk budget | Checked resumption | 25.53% | 4.92% | 2.40 |
| Tighter risk budget | Scope oracle | 25.64% | 4.94% | 0 |

After masked change, checked resumption recovered 90.73% of the scope oracle's gain at the 64-interaction clock. With the tighter budget it recovered 99.58% of the same-quota oracle while both achieved about one quarter of a unit per interaction. Unchecked resumption violated the risk target in both masked settings. The table measures gain divided by the full interaction allowance. All 36 rows at clocks 16, 32, and 64 agreed exactly between forward probability propagation and an independent backward recursion. [Numerical results](wide_transfer/local-resumption-risk-frontier.csv)

The calculation assumes a perfect safe scope check costing one interaction and known bounds on in-scope risk. It separates two tasks for live learning. First, assess whether a controller can use a local reference decision without losing valuable behavior. Second, establish whether any affordable independent evidence still supports the hazards and gains on histories after that decision. A promising live result on the first task leaves the evidence requirements in the second task open.
