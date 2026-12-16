# Policy-guided probes earned better fitting returns with little gain after refitting

The registered comparison passed four of six gates. It preserved gain in all other ordinary cells, matched fitting charges, recorded no protected raw assessment losses and refused all 144 unavailable-protection arm records at zero spend. Both nominated gain requirements failed. [Registered protocol](WIDE_TRANSFER_OBSERVATION_POLICY_GUIDED_EVIDENCE_DEVELOPMENT.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49776611259/artifacts/16985949596) · [Full verdict](wide_transfer/observation-policy-guided-evidence-development-verdict.json)

| Observation edit | Coordinated fits throughout | Shared checks, then coordinated continuation | Shared checks, then guided choice | Mean measured benefit in the final four fitting episodes | Guided choices |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parcel sorting | 45.78% | 39.91% | 39.91% | +5.93 oracle points | 4 / 12 |
| Record linkage | 18.00% | 17.33% | 17.39% | +1.94 oracle points | 6 / 12 |

The two comparison arms shared their first 12 fitting episodes and differed in the last four only when the guide passed. In parcel sorting, guiding the final four trials increased the mean above-reference count from 0.50 to 0.75 on each draw, with no improvement in the assessed refitted policy. In record linkage the resulting gain improvement was 0.06 oracle points. Against coordination throughout, final gain declined by 5.87 points in parcel and 0.61 in record linkage. [All matched records](wide_transfer/observation-policy-guided-evidence-development-arms.csv) · [Scored cells](wide_transfer/observation-policy-guided-evidence-development-cells.csv)

Across 240 ordinary histories, the comparison ran in 229 and allocated the last four probes to the guide in 117. Among those selected histories, guiding improved the mean payoff in the final four fitting episodes by 5.69 points. The independent gain improvement after refitting was 0.44 points. It improved in 59 cases, declined in 53 and stayed equal in five. The payoff screen measured how well a probe acted during collection. The fresh assessments measured whether its observations led to a better learned policy. [Matched histories](wide_transfer/observation-policy-guided-evidence-development-arms.csv)

## Reproduction

All 14 hosted jobs succeeded at `872be880a62e76245e64675570a40e722fd10afd`. We authenticated every source archive and rebuilt the three hosted report files exactly. Independent replay reproduced all 864 scientific records and 72 engineering records. The report ZIP SHA-256 was `7b2510860b1304fda41de5cda53ecda0b04b4de8b19484c84d2d869cc6bf85ba`. [Hosted workflow](https://github.com/phierhager/rl-generalization/actions/runs/49776611259) · [Signed sources](wide_transfer/observation-policy-guided-evidence-development-signed-sources.csv) · [Verification](wide_transfer/observation-policy-guided-evidence-development-verification.json)
