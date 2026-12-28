# Check whether public preview order prevents trajectory reuse

The disclosed native Banqi and network investment tasks produced near-oracle protected trajectories before the frozen portfolio learned a useful policy. This stage diagnostic supplies the exact opening time of the scored decisions. It tests how much gain becomes available once a policy can recognize when a recorded continuation is relevant. [External engineering histories](DELAYED_JOINT_REPLY_EXTERNAL_ENGINEERING.md) · [Context coverage calculation](CONTEXTUAL_REWARD_DISCOVERY.md)

Both arms share the same protected trajectories. The reference acts until the supplied boundary and uniformly chosen commands follow. The first arm indexes a successful continuation by its literal preview. The second keeps the first and final preview symbols and uses the multiset of intervening symbols. For each observed key, retain the continuation with the highest observed protected return. The fitted policy uses the reference on a new key or after any departure from the stored continuation's public observations. It faces the existing command-pair pressure precheck and fresh whole-policy entry. The known boundary comes from the task declaration. All keys, commands, and policy return evidence come from interactions. [Diagnostic implementation](wide_transfer/preview_replay_development.py)

Each arm fit on up to 20,000 interactions. The two fits received 163 source episodes per Banqi draw and 158 per investment draw. Draws 2221200–2221207 were fresh, with eight matched draws per family and law. Gains below include the 95% operating share.

| Task and law | Ordered gain | Multiset gain | Multiset approvals |
| --- | ---: | ---: | ---: |
| Native Banqi stationary | 49.57% | 49.57% | 8/8 |
| Native Banqi objective | 47.28% | 47.28% | 8/8 |
| Native Banqi observations | 49.57% | 49.57% | 8/8 |
| Native Banqi actions | 48.55% | 48.55% | 8/8 |
| Network investment stationary | 0.00% | 61.65% | 8/8 |
| Network investment objective | 0.00% | 58.92% | 8/8 |
| Network investment observations | 0.00% | 61.65% | 8/8 |
| Network investment actions | 0.00% | 59.67% | 8/8 |

In network investment, all 158 ordered previews on each draw were distinct. The multiset key grouped them into 58.88 contexts on average, and both arms had the same recorded payoff maxima. Collapsing the preview order was sufficient to turn those trajectories into deployable continuations under independent entry. Banqi's preview order supplied no additional aliasing, and the same best-trajectory lookup reached at most 49.57% mean gain. Both families remained below the 80% target. All 128 rows reproduced independently. The assessments recorded zero raw losses, with only eight draws per exposed cell. This test starts fresh within each law and supplies the decision boundary from the disclosed task. [Paired records](wide_transfer/preview-replay-development.csv)

## Discover the boundary from new interventions

A separate paired comparison uses fresh draws 2221300–2221307. First look for a recurring symbol across both folds of the randomized survey that never appears in the reference histories. In the four phases before its first recurrence, assign a single command and follow the reference at every other phase. Find the earliest checked phase where that assignment produces the marker at the next observation, and check the effect on six fresh resets. Inspect at least one earlier phase before using the boundary. The comparator receives the actual boundary and the same remaining fitting budget. Both fit the multiset replay policy with fresh protected data and independent admission. [Boundary detection and paired fit](wide_transfer/preview_boundary_development.py)

The learner identified the same boundary as the supplied comparator on all 64 draws, across both families and all four laws. Every learned-boundary policy passed entry and reproduced the comparator's outcome. It recovered 27.90%–30.05% in Banqi and 42.08%–44.70% in investment, with zero assessed raw losses. The boundary search used 9,438 interactions in Banqi and 9,750 in investment, leaving about half the budget to learn which continuations work. All 128 new rows independently reproduced. [Boundary and entry records](wide_transfer/preview-boundary-development.csv)

## Reuse the trajectories that located the boundary

On matched draws 2221400–2221407 in the same conditions, allow the replay learner to reuse the 36 trajectories already charged to the randomized phase of boundary discovery. Both arms independently check the same learned boundary, use the same fresh fitting interactions and submit their full policy to pressure and gain admission. The reused trajectories can nominate a continuation. Fresh admission tests the behavior that follows the reference before the learned boundary. [Probe reuse comparison](wide_transfer/preview_probe_reuse_development.py)

The reuse arm gained 8.06–9.97 oracle points in Banqi and 9.04–9.51 points in investment. Its mean offered gain ranged from 38.25%–41.75% and 50.26%–55.27% respectively. All 128 arm outcomes passed entry with zero assessed raw losses and reproduced independently. The reuse saved new interaction charges by drawing on earlier evidence. Each exposed cell still contains eight draws. [Paired probe reuse records](wide_transfer/preview-probe-reuse-development.csv)
