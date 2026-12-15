# Locate productive decisions from public events

The previously tested preview learner looked for productive commands at a fixed age after reset. The hosted Mancala engineering draw supplied a variable opening and that learner left the boundary unresolved. This disclosed comparison randomizes when the productive decisions open in the earlier Banqi and network investment tasks. It preserves their outcomes and uses fresh draws with separate observations and command remappings. [Earlier boundary check](WIDE_TRANSFER_PREVIEW_REPLAY_DEVELOPMENT.md) · [Sealed Mancala qualification](WIDE_TRANSFER_PUBLIC_HISTORY_REUSE_EXTERNAL.md)

The event learner considers the first occurrence of a public symbol and the first departure from a run of at least five repeated readings. On both folds of the source histories, the selected event needs repeated active and reference assignments. Active commands must usually change the following observation while the reference usually leaves it steady. The learner then compares one active pulse with a reference command at the proposed event, on 12 independently reset trials per assignment. A held-out scorer checks the proposed boundary on 32 reference histories per draw. The scorer receives the underlying opening time, and the learner receives the public trajectory. [Reproduction](wide_transfer/event_boundary_development.py)

In the first cohort, draws 2221600–2221607, the event learner identified the variable opening in six of 24 Banqi and nine of 24 investment draws. Every boundary it identified was correct on all 32 new histories in that draw. The fixed clock identified zero variable openings. The uniform survey made a reference assignment on about one quarter of steps, sometimes leaving too little reference evidence for a proposal. The next cohort prespecified a one-half reference assignment probability and divided active assignments uniformly among the remaining commands. It kept the number of survey resets and the independent checks. [Initial results](wide_transfer/event-boundary-development.csv)

| Opening schedule and task | Fixed-clock detections | Uniform event detections | Balanced event detections |
| --- | ---: | ---: | ---: |
| Fixed Banqi | 24/24 | 15/24 | 24/24 |
| Fixed investment | 24/24 | 9/24 | 24/24 |
| Variable Banqi | 0/24 | 12/24 | 24/24 |
| Variable investment | 0/24 | 9/24 | 24/24 |

The second cohort used fresh draws 2221700–2221707 under stationary, recoded observation and remapped action laws. It located all 3,072 held-out openings with the balanced event survey. That survey charged 8,712 interactions per Banqi draw and 9,000 per investment draw. Each family supplied a different event predicate. Banqi opened after departing its repeated waiting symbol. The investment task displayed a distinctive commitment symbol. This experiment measures boundary identification. The charged interactions count toward the budget of any later continuation fit. All paired rows reproduced independently. [Balanced survey records](wide_transfer/balanced-event-boundary-development.csv)

## Reuse a continuation when idle time varies

On fresh draws 2221900–2221907, both arms use the checked event to start random protected actions. They share the remaining fitting budget. The first arm keys a continuation by the complete multiset of observations before the event. The second omits the most frequent intervening observation from the reference histories. Both keep the opening and final prefix readings, check the exact public continuation after the event, and use independent pressure and gain admission. The transformation pools histories with different counts of the inferred waiting symbol. [Paired workflow implementation](wide_transfer/event_preview_replay_development.py)

| Variable opening | Gain using all preview readings | Gain omitting repeated waits | Approvals after omitting waits |
| --- | ---: | ---: | ---: |
| Banqi stationary | 0.00% | 28.90% | 8/8 |
| Banqi observation edit | 0.00% | 28.90% | 8/8 |
| Banqi action edit | 0.00% | 31.16% | 8/8 |
| Investment stationary | 0.00% | 45.27% | 8/8 |
| Investment observation edit | 0.00% | 45.27% | 8/8 |
| Investment action edit | 0.00% | 44.55% | 8/8 |

The two arms had equal gains and approvals in all 48 fixed-opening pairs. The variable openings left the full-multiset learner with more distinct fitted keys and no certified gain. In the disclosed variants, the omitted waits leave the productive transitions unchanged. Fresh whole-policy evidence verified the resulting gain, with zero assessed raw losses. All 192 records reproduced independently. The rate of gain under the new key is below the 80% target. [Checked continuation outcomes](wide_transfer/event-preview-replay-development.csv)

## Nominate the action as well as the event

The earlier detector pooled active commands and used the lowest-numbered active command for its independent pulse. On disclosed variable-opening Banqi and network investment, we masked one command so that it behaved like waiting. Which command was masked was hidden from both learners. The command-specific arm used the same balanced randomized histories and compared each command with waiting in both folds. It then ran the same independent pulse and reference checks. Test stationary and observation recoding with fresh draws 2229100–2229107 and 24 separate reference assessments per nomination. [Prototype](wide_transfer/action_specific_event_development.py) · [First masked-command comparison](wide_transfer/action-specific-event-development.csv)

The first command-specific comparison recovered 40 of 64 masked openings, versus two for the original detector, and found 22 of 32 intact openings versus 32. Some intervention histories include events that were reached by an earlier changed action. Restricting nominations to events seen in at least ten of twelve passive reference histories tests whether that requirement preserves first-decision power. On the fresh cohort 2229200–2229207, compare all three methods on the same draws.

| Openings | Pooled events and lowest-numbered active command | Command-specific evidence | Command-specific evidence on reference histories |
| --- | ---: | ---: | ---: |
| Intact | 30/32 | 18/32 | 30/32 |
| One inactive command | 0/64 | 34/64 | 58/64 |

Every approved nomination from the reference-history method matched the exact opening on all 24 held-out histories. In the masked conditions it spent a mean of 8,578 interactions, versus 6,836 for the original detector and 8,765 for command-specific discovery without the restriction. The additional evidence improved the identification of a usable first decision. The comparison does not establish terminal gain or external transfer. All 576 records from both cohorts and the matched ablation reproduced independently. [Matched action-specific ablation](wide_transfer/action-specific-event-matched-development.csv) · [Reference-history comparison](wide_transfer/reference-context-event-development.csv)
