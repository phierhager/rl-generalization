# Identify consequential readings by protected omissions

Randomizing over timing features reduced teacher-aligned variation in the disclosed interval task and lowered the fitted policy's gain. The useful direction may be lost because an episode contains many actions that move no terminal credit. Test whether a protected omission can locate readings where action changes matter before assigning the remaining fitting episodes. [Timing contrast result](WIDE_TRANSFER_TIMING_CONTRAST_PROBES_DEVELOPMENT.md)

From six shared uniform scouts, rank readings seen on at least five resets and occupying at most one eighth of the decision steps. Keep up to four, with recurrence first and fewer total visits breaking ties. If any are eligible, compare four complete resets of the ordinary repeated-assignment controller with four resets per candidate where the controller uses the reference command only at that reading. Use fresh episodes with the same protected scope. Keep a reading whose omission reduces mean normalized return by at least eight points when the ordinary check has positive gain of at least five points. Use the remaining protected resets for repeated assignments at the retained readings and the reference command elsewhere. Fit the same event-age return representation using those focused episodes and use the reference outside the evidenced readings. When no reading qualifies, finish the ordinary fit and keep the already collected protected return evidence.

Use engineering draw 2283499 and fresh draws 2283500–2283515 on the stationary and nominated laws of the four disclosed adaptive evidence families. The matched comparison uses the established repeated-assignment fit, 72 protected fitting resets, and 32 independent assessments. Require a ten-point mean gain lift in at least one interval or graph-cut condition with no more than a five-point loss in the other ordinary conditions. Measure which readings can be included, retained-label coverage of teacher deviations on independent protected exploratory resets, and the interactions spent before a consequential reading is discovered. The teacher data stay outside fitting and screening. [Implementation](wide_transfer/omission_localized_return_development.py)

## Results

| Disclosed condition | Ordinary fit gain | Omission-localized gain | Paired mean lift |
| --- | ---: | ---: | ---: |
| Graph cut, stationary | 29.56% | 42.17% | +12.62 points |
| Graph cut, action meanings | 32.69% | 42.66% | +9.96 points |
| Interval, stationary | 54.43% | 56.64% | +2.21 points |
| Interval, objective | 54.58% | 55.64% | +1.06 points |

The gain criterion passed in stationary graph cuts and the preservation criterion passed in the other seven conditions. Omission retained two readings on 12 of 16 stationary graph draws and 13 of 16 graph action-edit draws. Each of those conditions had 14 positive localization fits. The omission stage retained no reading on the inventory or queue controls. The two queue means stayed below 3%, and the inventory policies matched the ordinary fit on every draw. All assessments used 72 fitting resets per strategy with identical paid fit charge within each draw. [Paired records](wide_transfer/omission-localized-return-development.csv)

All 256 records reproduced byte for byte and all protected assessments completed, with SHA-256 `f9b9f81465ac83a3388dcdb0d068ad5eaae7e88aac138efcdf241c1157198825`. The retained graph decisions improved terminal learning while substantial oracle gain remained. The registered follow-up tests a return model fitted to balanced joint interventions at two detected events. [Prospective pair experiment](WIDE_TRANSFER_PAIRED_EVENT_RETURN_PROTOCOL.md)
