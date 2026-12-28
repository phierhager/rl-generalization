# Use matched commands to identify packed readout fields

In a packed integer observation, several digit definitions can recover the same earlier command on every sampled trajectory. Fit possible fields on four protected independent-command resets, check them on another four, and require agreement on eight further protected resets with persistent commands. Then compare two authenticated continuations of the same simulator prefix and randomness. Change one assigned command and end both episodes via the verified retreat after the measured response. A candidate field is retained when removing it leaves identical remaining readings across all six command pairs. The test also checks rotations of the digit alphabet because an affine recoding can move the digit's origin. [Engineering procedure](wide_transfer/command_readout_evidence_development.py)

| Disclosed process | Confirmed fields and conditions | Median charge per six paired contrasts |
| --- | --- | ---: |
| Conveyor | Both command lags recovered on all 44 uncoded family-law draws. Each lag narrowed three observationally compatible fields to one. | 230 / 246 interactions for lags one and two |
| Optical trap | The exact one-step field recovered on all 44 uncoded draws. In the dynamics law, the median persistent-command check retained 420 possible fields and the paired pulse retained one. | 228 interactions |
| Pulsed fermenter | The exact field recovered on all 55 draws. All 11 affine recodes required the rotated digit check and recovered scale 85 and phase one. | 212 interactions |
| First-passage restart | Zero eligible command-retaining fields on all 55 draws. | Zero pulse charge |

The conveyor and optical modular recodes yielded no field that passed the independent readout check. The matched experiment identifies a field whose response to the queried command matches the recorded action while the remaining readings stay fixed at that lag. It uses independently authenticated simulator prefixes with matched randomness. Complete-policy return and deployment harm require separate measurements. All 660 engineering records reproduced byte for byte with SHA-256 `8ce257b9f51e8c98e421b4d9548e6cc8d5e18d8fe823372953569484a1801495`. [Complete audited records](wide_transfer/command-readout-evidence-engineering.csv)
