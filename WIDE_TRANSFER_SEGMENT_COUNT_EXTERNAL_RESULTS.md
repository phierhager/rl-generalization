# Held-out results for counted public decisions

Two of twenty ordinary conditions cleared joint 80% oracle gain and 5% harm at both late clocks. Both were in coherent interference. No condition cleared joint 90%, and none of the four nominations cleared joint 80% at the early clock. Four of thirteen registered gates passed. [Registered protocol](WIDE_TRANSFER_SEGMENT_COUNT_EXTERNAL.md) · [Verified verdict](wide_transfer/public-segment-count-external-panel-verdict.json)

## Where counted decisions transferred

| Interference law | Early gain | Final gain | Simultaneous final gain lower bound | Fresh count recertifications |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 94.28% | 94.28% | 89.65% | 0 |
| Dynamics | 94.09% | 94.09% | 89.46% | 0 |
| Objective | 65.00% | 83.96% | 77.60% | 368 |
| Observation | 51.38% | 83.65% | 77.21% | 369 |
| Commands | 49.90% | 83.63% | 77.17% | 369 |

All 512 draws in each ordinary interference law initially earned a count certificate. Both ordinary harm bounds were 1.92% in all five laws, with zero observed losses. The preceding cue learner reached 52.22% in the stationary law and 51.08% under the dynamics edit. For the nominated objective change, early gain was 19.26% for the cue learner, zero for cold count fitting, 34.80% with archived counts and 65.00% with shorter admission and renewal. The primary arm cleared the early lift gate and raised cumulative gain by at least 20.36 simultaneous oracle points over the cue learner. Archive lift and cumulative recovery needed two nominated families. Interference supplied the only qualifying nomination for those improvements. [Paired cells](wide_transfer/public-segment-count-external-cells.csv)

The renewal schedule cost 3.84 cumulative points in stationary interference compared with full entry and archive reuse. Its simultaneous lower difference was −6.48 points, which missed the five-point preservation threshold. Shorter admission accelerated the three interference repairs, and the final preservation gate also missed its simultaneous allowance. [Paired preservation tests](wide_transfer/public-segment-count-external-cells.csv)

## Safety and limits of transfer

The primary arm recorded five operational raw loss draws, all in adverse interference. The aliased law had one loss among 494 exposed draws and the misdirected law had four among 508. Conditional harm upper bounds were 2.50% and 3.62%. Renewal reduced final active policies from 149 to 33 in the aliased law and from 271 to 86 in the misdirected law compared with archive reuse alone. The corresponding upper bounds of 11.68% and 23.97% missed the 5% adverse-decline criterion and left the discrimination gate unmet. The preceding cue learner had zero and six final active policies in those same adverse laws. [Adverse exposure and release counts](wide_transfer/public-segment-count-external-cells.csv)

Restitution momentum exchange had no count certificates and reached at most 1.77% final gain in the ordinary laws. Zero observed losses among 18–28 exposed ordinary draws left conditional harm upper bounds of 29.79%–42.32%. This sparse exposure failed the overall harm gate. Packet resequencing and arithmetic carry had zero releases across ordinary and adverse laws. In packet resequencing, all 7,168 primary fitting attempts returned a cue proposal that failed gain admission. Arithmetic carry had 6,656 such attempts and 512 proposals rejected by pressure checks. The public witnesses had 99.04%–99.30% headroom across the twenty ordinary laws. [Verified cells](wide_transfer/public-segment-count-external-cells.csv) · [Independent witness table](wide_transfer/public-segment-count-external-headroom.csv)

An exact calculation isolates a memory constraint in arithmetic carry. Give a controller the true law, both current operands and the digit index, while requiring it to forget earlier digits at each commitment. Each decision is equivalent to predicting the incoming carry from the two current operands. Dynamic programming enumerates all sixteen such maps at each digit and retains the undominated pairs of success probabilities for the two possible carries. Even this controller completes at most $(3/4)^{11}$ of twelve-digit sums, or 4.22%, in both the stationary and revised carry dynamics. The public witness solves the task by retaining one carry bit across digits. [Exact memory bound](wide_transfer/streamed_carry_memory_bound.py) · [Task witness](wide_transfer/public_segment_count_external_tasks.py)

Early lift, refusal, scope and stationary alarm passed. No paid loss or scope failure was recorded. Both unprotected controls refused with zero spend on every draw. [Registered gates](wide_transfer/public-segment-count-external-panel-verdict.json)

## Reproduction and portfolio evidence

All 182 hosted jobs succeeded. All 180 scientific source archives, 15,360 paired draws and all three report files matched independent verification. Thirty engineering histories and 60 scientific histories matched exact local replays. The hosted report archive has SHA-256 `669ba00e941923f68476b48e9c9aecb6f8d20e10c0b03112a39676c6e7fb69f5`. The first-assessment ledger contains 975 ordinary conditions in 195 families and 65 studies. Of those, 211 cleared joint 80% and 77 cleared joint 90% at both late clocks. [Workflow](https://github.com/phierhager/rl-generalization/actions/runs/49258307674) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49258307674/artifacts/16736833661) · [Verified sources](wide_transfer/public-segment-count-external-signed-sources.csv) · [Exact replays](wide_transfer/public-segment-count-external-independent-replays.csv) · [Ledger](wide_transfer/protected-research-ledger.json)
