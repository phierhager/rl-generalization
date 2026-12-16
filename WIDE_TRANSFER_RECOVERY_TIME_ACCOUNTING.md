# How much fitting time can the early recovery target afford?

The registered preemptive mailbox study attained 91.65% final gain after its observation edit and zero early gain. Its monitored arm paid a median independent entry-audit charge of 6,708 interactions on successful repairs. Retaining that audit and the recorded repair start leaves very little time for fitting. [Registered outcome](WIDE_TRANSFER_OBSERVED_DYNAMICS_EXTERNAL_RESULTS.md)

For each matched draw, retain the gain of its recorded final policy only if a successful post-edit repair produced it. Move the recorded repair's finish to its original start plus a fixed fitting allowance and its actual entry-audit charge. Count its final gain at the original early checkpoint only if this computed finish arrives in time. Keep draws without a final active repair at zero. The calculation reuses final gains and recorded audit charges. It measures the available time under those recorded decisions. Outcomes and harms from an earlier live release are unmeasured. [Reproducible accounting](wide_transfer/recovery_time_accounting.py)

| Fixed fitting episodes before the recorded audit | Interactions | Projected early gain | Gain lower bound using the registered formula |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 91.65% | 86.40% |
| 6 | 774 | 91.10% | 85.73% |
| 12 | 1,548 | 85.22% | 78.65% |
| 16 | 2,064 | 79.88% | 72.43% |
| 24 | 3,096 | 69.57% | 60.95% |
| 36 | 4,644 | 50.98% | 41.69% |

The monitored arm's projected point gain can reach 80% with at most 15 fitting episodes. Its lower bound reaches 80% with at most ten. The inherited scout alone uses 24 episodes. Saving the subsequent goal-fitting episodes while keeping the scout, alarm and entry schedule would leave the early target unmet. The archive-only and cold arms project maximum point gains of 66.64% and 34.79%, respectively, even with fitting treated as immediate. Faster reuse needs the right evidence before or soon after the alarm along with benefit and exposure checks. [All four arms and 49 fitting allowances](wide_transfer/recovery-time-accounting-dec14.csv)
