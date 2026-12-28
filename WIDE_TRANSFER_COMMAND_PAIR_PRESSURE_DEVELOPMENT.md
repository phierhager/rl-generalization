# Protected probes for delayed command interactions

An exact-policy audit can miss a structural fault when the audited controller finishes decisive play before that fault can act. In disclosed Nim, advancing the aliased fault to the start of the same episodes changed zero forced losses at the original onset to 180 losses in 256 resets. This comparison tests a separate protected probe that exercises combinations of legal commands without requiring the operating controller or the task’s command meanings. [Matched Nim timing experiment](WIDE_TRANSFER_PUBLIC_TAKEAWAY_DEVELOPMENT.md)

Use an Euler circuit on the directed graph of legal commands to execute each ordered pair once per period. Draw a new phase and permutation of command labels on each reset. Compare the circuit with independently uniform commands and the retreat reference. Give each arm two authenticated resets per nonordinary pressure mode and stop on the first raw loss. Each arm retains the same protected paid floor. Apply the same procedure in eight disclosed families spanning a native game, continuous control, latent processes and combinatorial decisions. [Probe and charged evaluation](wide_transfer/command_pair_pressure_development.py)

Both command probes detected all 128 draws in each adverse law with the original onset. The reference detected zero. The circuit used an average of 97.20 interactions in the aliased law and 93.42 in the misdirected law, compared with 107.13 and 101.12 for uniform commands. All three arms recorded zero losses on 128 stationary and 128 ordinary dynamics draws. Those tests averaged 613.5 charged interactions. [All original-onset records](wide_transfer/command-pair-pressure-development.csv)

## When the fault has little time to act

On 32 fresh draws per family and adverse law, move only the earliest trigger time. Test the last 16 or last four command decisions. The evaluator supplies the timing edit. Each probe still receives only the allowed commands, authenticated reset mode and protected outcome. [All late-onset records](wide_transfer/command-pair-pressure-late-development.csv)

| Fault window | Law | Reference detections / 256 | Uniform detections / 256 | Circuit detections / 256 | Uniform mean interactions | Circuit mean interactions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16 decisions | Aliased | 0 | 246 | 256 | 247.39 | 142.60 |
| 16 decisions | Misdirected | 0 | 250 | 256 | 222.15 | 148.35 |
| 4 decisions | Aliased | 0 | 145 | 185 | 436.64 | 394.51 |
| 4 decisions | Misdirected | 0 | 161 | 166 | 428.90 | 432.64 |

Every paid outcome preserved the floor. All 6,932 original-onset records and 12,310 late-onset records reproduced byte for byte in separate executions. The eight environments share the two command-pair fault mechanisms. The process and payoff variation therefore tests the probe’s ability to expose those faults across tasks, while additional fault structures require separate evidence.

## Bound detection by the available command window

For $k$ legal task commands and a consecutive window of $w$ eligible pairs, the randomly phased circuit reaches any specified pair with probability $c=\min(1,w/k^2)$. When $w<k^2$, every fixed length-$w$ sequence covers at most $w$ different pairs. Averaging any randomized schedule over the pairs yields an upper bound of $w/k^2$ for its worst covered pair. The circuit attains this bound for one reset.

If mode $m$ exposes the required fault stratum with probability $q_m$ independently of the circuit phase, and reaching the pair in that stratum causes a measurable raw loss, $n_m$ independent tests per mode miss that known fault with probability $\prod_m (1-q_m c)^{n_m}$. The shared menus imply 99.95% and 99.89% detection for the two 16-decision windows. Four decisions reduce those predictions to 67.53% and 65.27%. The calculation requires the window to be set independently of the random probe phase and to allow all declared task commands to execute. State-dependent or longer motifs need their own reachability evidence. [Pressure-mode mixtures](wide_transfer/combined_external_panel.py)

## Coordinate phases across resets

In a further 32 draws per family and adverse law, compare independent circuit phases with one shared circuit whose first four phases partition a fixed four-decision window. Also move the window at each reset using a uniform shift over the full 16-decision circuit period. The two probes have the same protected modes and stop on the first raw loss. When the window moves independently, it cancels the coordinated phase spacing in the pair coverage calculation. [Matched phase comparison](wide_transfer/command-pair-pressure-phases-development.csv)

| Window | Law | Independent detections / 256 | Coordinated detections / 256 |
| --- | --- | ---: | ---: |
| Fixed | Aliased | 189 | 196 |
| Fixed | Misdirected | 172 | 189 |
| Moving | Aliased | 166 | 183 |
| Moving | Misdirected | 164 | 158 |

All paid outcomes preserved the floor. The paired results leave both fixed-window gains unresolved at the 5% two-sided level. The moving-window effects changed direction across the two laws. The 8,024 records reproduced byte for byte.
