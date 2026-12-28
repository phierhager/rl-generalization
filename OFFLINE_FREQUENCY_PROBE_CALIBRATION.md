# An informative odd probe gap can reverse the recommended decision

In the registered frequency-switching simulator, the hidden phase advances one or seven positions around a cycle of sixteen. Both modes have identical sign marginals. Reports taken only on even ticks leave the modes observationally identical, including under symmetric phase slips, independent censoring and adaptive selection among those even ticks. With uniform latent mode, any such report history permits at most 50% expected label accuracy. [External registration](WIDE_TRANSFER_LIVE_SERIAL_READOUT_TRANSFER_EXTERNAL.md) · [Simulator law](wide_transfer/live_serial_readout_transfer_external_tasks.py)

For an even tick $t$, seven times $t$ is congruent to minus $t$ modulo sixteen. Couple fast and slow initial phases by reflection $x \mapsto 7-x$, and couple their slip increments with opposite signs. The fast phase then equals the reflection of the slow phase at every even tick. Reflection preserves the two sign bins. Couple censoring identically, so any decision based on earlier received reports chooses the same subsequent even ticks in both modes.

| Report gap | Slow-mode sign agreement | Fast-mode sign agreement | Implication of agreement |
| ---: | ---: | ---: | --- |
| 1 | 87.50% | 12.50% | Favors slow |
| 2 | 75.00% | 75.00% | Equal likelihood |
| 3 | 62.50% | 37.50% | Favors slow |
| 5 | 37.50% | 62.50% | Favors fast |
| 7 | 12.52% | 87.48% | Favors fast |

The lag table integrates the registered phase slips. Pooling all odd gaps as interchangeable evidence can assign the wrong sign to a decision. In the earlier binary Markov simulator, agreement retains the same direction at every odd gap. This gives a concrete test of when a learned serial direction should transfer across timing changes. [Exact lag calculations](wide_transfer/frequency-probe-lag-agreement.csv) · [Earlier binary timing result](OFFLINE_CENSORED_CORRELATION_PROBE_INFORMATION.md)

## Value of choosing the probe time

An exact signal-decoding calculation fixes the deadline and suppresses slips, while retaining independent censoring and the same hidden phase hypotheses. With four attempted probes, deadline fifteen and 8% censoring, adaptive probe timing yields 98.89% expected decision accuracy versus 95.84% for consecutive probes. With eight attempts and 45% censoring, accuracy is 95.27% versus 89.35%. The recursion chooses between advancing without a probe and partitioning the current hypotheses with a probe. It carries all hypotheses forward if a report is censored. The calculation characterizes probe information under the specified channel, with live learning and admission evaluated independently. [Exact schedules](wide_transfer/frequency-probe-schedules.csv) · [Reproduction code](wide_transfer/frequency_probe_schedule_information.py)
