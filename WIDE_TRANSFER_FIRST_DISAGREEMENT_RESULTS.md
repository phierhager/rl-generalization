# First-disagreement scores reduced noise in comparisons with little policy headroom

At 16 protected resets, assigning zero contrast to episodes with no differing action reduced squared error by 48.60% across 192 ordinary comparisons. On the 22 material cases, its reduction was 9.85%. Both exceeded the same simple all-reset comparator on overall precision, while the added context ridge increased squared error by 9.52% on material cases. The disclosed test missed the material-effect, pooled-error, wrong-sign and chosen-gain gates for the contextual method. Only placement supplied eight material contrasts. Both inadequate-protection laws refused at zero spend. [Prespecified analysis](WIDE_TRANSFER_FIRST_DISAGREEMENT_DEVELOPMENT.md)

| Primary comparison score | Squared error, all | Squared error, material | Wrong signs, material | Chosen oracle gain, material |
| --- | ---: | ---: | ---: | ---: |
| All protected resets | 0.01308 | 0.02576 | 4 / 22 | 65.61% |
| Zero contribution on agreement | 0.00672 | 0.02323 | 4 / 22 | 65.61% |
| Zero on agreement and contextual adjustment | 0.00723 | 0.02822 | 5 / 22 | 64.35% |

The ordinary cohort had 50 histories without a differing command in the first 16 resets. Tempering supplied four material contrasts and cascade suppression supplied one. Stationary stack balance achieved 99.26% with the better of the two learned policies, yet their gains differed by less than five points on every draw. Neither archived policy earned measurable gain in any of the six observation-edit cells. The next test targets restoration of observation-dependent decisions before comparing the resulting candidates. [All estimates](wide_transfer/first-disagreement-development.csv) · [Observation binding protocol](WIDE_TRANSFER_CHECKED_OBSERVATION_BINDING_DEVELOPMENT.md)

All 864 rows, including the 24 zero-spend refusal histories at four budgets, reproduced byte for byte from commit `8f1187c01b037944f1d79ed5318f084e8f2452a3`. The output SHA-256 was `feabd8c91965263f8fdf3cb56a234dd08c4e43c937da0982f196a9fa95044140`. Mean costs were 9,976.5 charged interactions for the archived fit, 2,217 for the 16 comparisons, and 35,472 for independent assessment. The two boundary tests also reproduced the common prefix under both candidate actions and checked that previsible adjustment preserved the expected contrast. [Boundary tests](wide_transfer/tests/test_first_disagreement_comparison.py)
